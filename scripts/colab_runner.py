"""Reproducible Google Colab Free-Tier (NVIDIA T4, sm_75) runner for AuroraLM.

Provides four fail-closed subcommands designed for ephemeral 2-6 hour Colab
sessions backed by Google Drive persistence and fast local NVMe scratch I/O:

    bootstrap   clone/fast-forward origin/staging and install editable package
                without clobbering Colab's preinstalled CUDA PyTorch wheel
    preflight   verify torch>=2.14.1,<3, CUDA sm_75+ (T4 -> float16 AMP),
                frozen tokenizer/calibration pins, and fast pytest checks
    stage-data  sync a prepared dataset from Google Drive to local Colab NVMe
                (/content/data/...), reusing verified files and checking Gate 2
    train       launch or seamlessly --resume latest an auroralm.train stage
                into a persistent Google Drive run directory across disconnects
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_URL = "https://github.com/oanewman26-dot/LLM_Development.git"
DEFAULT_BRANCH = "staging"
FROZEN_V4_STATEFUL_SHA256 = (
    "3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a"
)
FROZEN_TOKENIZER_FINGERPRINT = (
    "45cc10034fb48082d8c997c25a18a6d15f00f4b7335a231a1acdcf282030f14e"
)
FROZEN_ACTIVATION_CEILING = 0.6755945865328331
MINIMUM_TORCH_VERSION = (2, 14, 1)
MAXIMUM_TORCH_MAJOR = 3
MINIMUM_CUDA_CAPABILITY = (7, 5)

_UNCHECKPOINTED_STUB_FILES = frozenset({"run_config.json", "metrics.jsonl"})
_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?")


class ColabRunnerError(RuntimeError):
    """Raised when a Colab preflight, dataset, or resume invariant fails."""


def _emit(message: str, *, error: bool = False) -> None:
    stream = sys.stderr if error else sys.stdout
    stream.write(f"{message}\n")
    stream.flush()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_version_triple(version_text: str) -> tuple[int, int, int]:
    base = version_text.strip().split("+", 1)[0]
    match = _VERSION_PATTERN.match(base)
    if match is None:
        raise ColabRunnerError(f"Could not parse version string: {version_text!r}")
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3) or 0)
    return major, minor, patch


def verify_torch_and_gpu(
    *,
    require_t4: bool = False,
    allow_older_sm: bool = False,
) -> dict[str, Any]:
    import torch

    from auroralm.train import resolve_amp

    torch_version = torch.__version__
    parsed_version = parse_version_triple(torch_version)
    if (
        parsed_version < MINIMUM_TORCH_VERSION
        or parsed_version[0] >= MAXIMUM_TORCH_MAJOR
    ):
        raise ColabRunnerError(
            f"Unsupported torch version {torch_version!r}; requires >=2.14.1,<3."
        )

    if not torch.cuda.is_available():
        raise ColabRunnerError(
            "torch.cuda.is_available() is False. In Google Colab, select "
            "Runtime -> Change runtime type -> T4 GPU before running."
        )

    device_index = torch.cuda.current_device()
    device_name = str(torch.cuda.get_device_name(device_index))
    major, minor = torch.cuda.get_device_capability(device_index)
    capability = (int(major), int(minor))
    if not allow_older_sm and capability < MINIMUM_CUDA_CAPABILITY:
        raise ColabRunnerError(
            f"GPU {device_name!r} has Compute Capability {major}.{minor}, "
            f"below minimum {MINIMUM_CUDA_CAPABILITY[0]}.{MINIMUM_CUDA_CAPABILITY[1]}."
        )
    if require_t4 and capability != (7, 5) and "T4" not in device_name.upper():
        raise ColabRunnerError(
            f"--require-t4 expected Turing sm_75 / T4, found {device_name!r} "
            f"(sm_{major}{minor})."
        )

    props = torch.cuda.get_device_properties(device_index)
    vram_bytes = int(getattr(props, "total_memory", 0))
    resolved_amp = resolve_amp("auto", torch.device("cuda", device_index))
    if capability == (7, 5) and resolved_amp != "float16":
        raise ColabRunnerError(
            f"Expected float16 AMP on sm_75 T4, but resolve_amp returned {resolved_amp!r}."
        )

    return {
        "torch_version": torch_version,
        "cuda_version": torch.version.cuda,
        "device_name": device_name,
        "compute_capability": f"{major}.{minor}",
        "vram_gib": round(vram_bytes / float(1024**3), 2),
        "resolved_amp": resolved_amp,
        "grad_scaler_enabled": resolved_amp == "float16",
    }


def verify_repo_pins(repo_dir: Path) -> dict[str, Any]:
    from auroralm.config import ACTIVATION_CEILING
    from auroralm.tokenizer import AuroraTokenizer

    tokenizer_dir = repo_dir / "artifacts" / "aurora_bpe_8192_v1"
    calibration_path = repo_dir / "calibration" / "activation_calibration_v3.json"
    if not tokenizer_dir.is_dir():
        raise ColabRunnerError(f"Frozen tokenizer directory missing: {tokenizer_dir}")
    if not calibration_path.is_file():
        raise ColabRunnerError(
            f"Frozen calibration receipt missing: {calibration_path}"
        )

    tokenizer = AuroraTokenizer.load(tokenizer_dir)
    if tokenizer.fingerprint != FROZEN_TOKENIZER_FINGERPRINT:
        raise ColabRunnerError(
            f"Tokenizer fingerprint drifted: expected {FROZEN_TOKENIZER_FINGERPRINT}, "
            f"found {tokenizer.fingerprint}."
        )

    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    receipt_ceiling = calibration.get("activation_ceiling")
    if (
        ACTIVATION_CEILING != FROZEN_ACTIVATION_CEILING
        or receipt_ceiling != FROZEN_ACTIVATION_CEILING
    ):
        raise ColabRunnerError(
            "Activation ceiling drifted from frozen v3 calibration receipt."
        )

    return {
        "tokenizer_fingerprint": tokenizer.fingerprint,
        "activation_ceiling": ACTIVATION_CEILING,
        "calibration_manifest": str(calibration_path.relative_to(repo_dir)),
    }


def _default_run_cmd(cmd: Sequence[str], *, cwd: Path | None = None) -> int:
    return subprocess.call(list(cmd), cwd=cwd)


def bootstrap_repo(
    *,
    repo_dir: Path,
    repo_url: str = DEFAULT_REPO_URL,
    branch: str = DEFAULT_BRANCH,
    python_executable: str = sys.executable,
    run_cmd: Callable[..., int] = _default_run_cmd,
) -> None:
    repo_dir = Path(repo_dir)
    if not (repo_dir / ".git").exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        rc = run_cmd(
            ["git", "clone", "--branch", branch, repo_url, str(repo_dir)],
            cwd=None,
        )
        if rc != 0:
            raise ColabRunnerError(f"git clone failed with exit code {rc}.")
    else:
        for git_cmd in (
            ["git", "fetch", "origin", branch],
            ["git", "checkout", branch],
            ["git", "merge", "--ff-only", f"origin/{branch}"],
        ):
            rc = run_cmd(git_cmd, cwd=repo_dir)
            if rc != 0:
                raise ColabRunnerError(
                    f"Command {' '.join(git_cmd)} failed with exit code {rc}."
                )

    # Install lightweight runtime/test packages without replacing Colab's CUDA torch.
    dep_rc = run_cmd(
        [
            python_executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "tokenizers>=0.23.3,<1",
            "pytest>=9.2.0,<10",
        ],
        cwd=repo_dir,
    )
    if dep_rc != 0:
        raise ColabRunnerError(
            f"Dependency installation failed with exit code {dep_rc}."
        )

    editable_rc = run_cmd(
        [python_executable, "-m", "pip", "install", "-e", ".", "--no-deps"],
        cwd=repo_dir,
    )
    if editable_rc != 0:
        raise ColabRunnerError(
            f"Editable package installation failed with exit code {editable_rc}."
        )


def stage_dataset_to_scratch(
    *,
    drive_dataset_dir: Path,
    local_dataset_dir: Path,
    expected_stateful_sha256: str | None = FROZEN_V4_STATEFUL_SHA256,
    calibration_manifest_path: Path | None = None,
) -> dict[str, Any]:
    from auroralm.readiness_gate import evaluate_state_material_gate

    drive_dataset_dir = Path(drive_dataset_dir)
    local_dataset_dir = Path(local_dataset_dir)
    manifest_src = drive_dataset_dir / "manifest.json"
    if not manifest_src.is_file():
        raise ColabRunnerError(f"Drive dataset manifest not found: {manifest_src}")

    try:
        manifest = json.loads(manifest_src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ColabRunnerError(f"Invalid JSON in {manifest_src}") from exc
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping) or not outputs:
        raise ColabRunnerError(f"{manifest_src} has no valid outputs block.")

    if expected_stateful_sha256 is not None:
        stateful_desc = outputs.get("stateful_turns.jsonl")
        actual_stateful_sha = (
            stateful_desc.get("sha256") if isinstance(stateful_desc, Mapping) else None
        )
        if actual_stateful_sha != expected_stateful_sha256:
            raise ColabRunnerError(
                "stateful_turns.jsonl SHA-256 does not match frozen v4 pin: "
                f"expected {expected_stateful_sha256}, found {actual_stateful_sha!r}."
            )

    local_dataset_dir.mkdir(parents=True, exist_ok=True)
    copied_files: list[str] = []
    reused_files: list[str] = []

    for filename, descriptor in sorted(outputs.items()):
        if not isinstance(descriptor, Mapping):
            raise ColabRunnerError(f"Malformed output descriptor for {filename!r}.")
        expected_bytes = descriptor.get("bytes")
        expected_sha = descriptor.get("sha256")
        if not isinstance(expected_bytes, int) or not isinstance(expected_sha, str):
            raise ColabRunnerError(f"Incomplete size/hash descriptor for {filename!r}.")

        src_file = drive_dataset_dir / filename
        dst_file = local_dataset_dir / filename
        if not src_file.is_file():
            raise ColabRunnerError(f"Dataset file missing on Drive: {src_file}")

        if (
            dst_file.is_file()
            and dst_file.stat().st_size == expected_bytes
            and sha256_file(dst_file) == expected_sha
        ):
            reused_files.append(filename)
            continue

        tmp_dst = dst_file.with_name(f".{dst_file.name}.tmp")
        try:
            shutil.copy2(src_file, tmp_dst)
            actual_bytes = tmp_dst.stat().st_size
            actual_sha = sha256_file(tmp_dst)
            if actual_bytes != expected_bytes or actual_sha != expected_sha:
                raise ColabRunnerError(
                    f"Staged {filename} failed integrity verification: "
                    f"expected {expected_bytes}B/{expected_sha}, "
                    f"got {actual_bytes}B/{actual_sha}."
                )
            tmp_dst.replace(dst_file)
        finally:
            if tmp_dst.exists():
                tmp_dst.unlink()
        copied_files.append(filename)

    shutil.copy2(manifest_src, local_dataset_dir / "manifest.json")

    if expected_stateful_sha256 is not None:
        gate_2 = evaluate_state_material_gate(
            dataset_dir=local_dataset_dir,
            calibration_manifest_path=calibration_manifest_path,
        )
        if gate_2.get("status") != "PASS":
            raise ColabRunnerError(
                f"Staged dataset failed readiness Gate 2: {gate_2.get('reasons')}"
            )

    return {
        "local_dataset_dir": str(local_dataset_dir),
        "copied_files": copied_files,
        "reused_files": reused_files,
    }


def prepare_resumable_run_dir(
    run_dir: Path,
    *,
    target_max_steps: int,
) -> tuple[str, int]:
    """Inspect a persistent Drive run directory and prepare start/resume state.

    Returns ``(action, completed_steps)`` where ``action`` is one of:
    - ``"start"``: directory absent/empty (or cleaned uncheckpointed stub)
    - ``"resume"``: verified ``latest.json`` has ``completed_steps < target_max_steps``
    - ``"complete"``: verified ``latest.json`` already reached ``target_max_steps``
    """
    if target_max_steps < 1:
        raise ValueError("target_max_steps must be positive.")
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return "start", 0

    entries = list(run_dir.iterdir())
    if not entries:
        return "start", 0

    latest_path = run_dir / "latest.json"
    if not latest_path.is_file():
        checkpoint_files = [p.name for p in entries if p.suffix == ".pt"]
        if checkpoint_files:
            raise ColabRunnerError(
                f"{run_dir} contains checkpoint files {checkpoint_files} "
                "without latest.json; refusing automatic cleanup."
            )
        unexpected = [
            p.name
            for p in entries
            if p.name not in _UNCHECKPOINTED_STUB_FILES and not p.name.startswith(".")
        ]
        if unexpected:
            raise ColabRunnerError(
                f"{run_dir} has no latest.json and unexpected files {unexpected}."
            )
        for entry in entries:
            if entry.is_file():
                entry.unlink()
        return "start", 0

    try:
        latest = json.loads(latest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ColabRunnerError(f"Could not parse {latest_path}") from exc
    if not isinstance(latest, Mapping):
        raise ColabRunnerError(f"Expected JSON object in {latest_path}.")

    ckpt_name = latest.get("checkpoint")
    expected_sha = latest.get("sha256")
    completed_steps = latest.get("completed_steps")
    if (
        not isinstance(ckpt_name, str)
        or Path(ckpt_name).name != ckpt_name
        or not isinstance(expected_sha, str)
        or isinstance(completed_steps, bool)
        or not isinstance(completed_steps, int)
        or completed_steps < 0
    ):
        raise ColabRunnerError(f"Malformed pointer metadata in {latest_path}.")

    ckpt_path = run_dir / ckpt_name
    if not ckpt_path.is_file():
        raise ColabRunnerError(
            f"Checkpoint referenced by latest.json missing: {ckpt_path}"
        )
    if sha256_file(ckpt_path) != expected_sha:
        raise ColabRunnerError(
            f"Checkpoint SHA-256 mismatch for {ckpt_path}; Drive write may be incomplete."
        )

    if completed_steps >= target_max_steps:
        return "complete", completed_steps
    return "resume", completed_steps


def _strip_init_from_args(args: Sequence[str]) -> list[str]:
    """Remove --init-from flags when switching an interrupted phase to --resume."""
    filtered: list[str] = []
    skip_next = False
    for token in args:
        if skip_next:
            skip_next = False
            continue
        if token == "--init-from":
            skip_next = True
            continue
        if token.startswith("--init-from="):
            continue
        filtered.append(token)
    return filtered


def build_train_command(
    *,
    run_dir: Path,
    max_steps: int,
    extra_train_args: Sequence[str],
    python_executable: str = sys.executable,
) -> tuple[str, int, list[str]]:
    cleaned_extra = list(extra_train_args)
    if cleaned_extra and cleaned_extra[0] == "--":
        cleaned_extra = cleaned_extra[1:]
    for forbidden in ("--run-dir", "--max-steps", "--resume"):
        if forbidden in cleaned_extra:
            raise ColabRunnerError(
                f"Pass {forbidden} to colab_runner.py train directly rather than "
                "inside extra train arguments."
            )

    action, completed_steps = prepare_resumable_run_dir(
        run_dir,
        target_max_steps=max_steps,
    )
    if action == "complete":
        return action, completed_steps, []

    if action == "resume":
        cleaned_extra = _strip_init_from_args(cleaned_extra)

    cmd = [
        python_executable,
        "-m",
        "auroralm.train",
        "--run-dir",
        str(run_dir),
        "--max-steps",
        str(max_steps),
        *cleaned_extra,
    ]
    if action == "resume":
        cmd.extend(["--resume", "latest"])
    return action, completed_steps, cmd


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    boot = subparsers.add_parser(
        "bootstrap",
        help="Clone/update origin/staging and install editable package safely.",
    )
    boot.add_argument(
        "--repo-dir",
        type=Path,
        default=Path("/content/LLM_Development"),
    )
    boot.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    boot.add_argument("--branch", default=DEFAULT_BRANCH)

    pre = subparsers.add_parser(
        "preflight",
        help="Verify T4 GPU, float16 AMP resolution, frozen pins, and fast tests.",
    )
    pre.add_argument("--repo-dir", type=Path, default=PROJECT_ROOT)
    pre.add_argument("--require-t4", action="store_true")
    pre.add_argument("--allow-older-sm", action="store_true")
    pre.add_argument("--skip-pytest", action="store_true")

    stage = subparsers.add_parser(
        "stage-data",
        help="Copy verified dataset shards from Google Drive to local Colab NVMe.",
    )
    stage.add_argument("--drive-dataset-dir", type=Path, required=True)
    stage.add_argument(
        "--local-dataset-dir",
        type=Path,
        default=Path("/content/data/pilot_gpu_ablation_v4"),
    )
    stage.add_argument(
        "--expected-stateful-sha256",
        default=FROZEN_V4_STATEFUL_SHA256,
    )
    stage.add_argument(
        "--no-stateful-pin",
        action="store_true",
        help="Skip frozen v4 stateful_turns.jsonl SHA-256 and Gate 2 checks.",
    )

    trn = subparsers.add_parser(
        "train",
        help="Start or seamlessly resume an auroralm.train run on Google Drive.",
    )
    trn.add_argument("--run-dir", type=Path, required=True)
    trn.add_argument("--max-steps", type=int, required=True)
    trn.add_argument(
        "train_args",
        nargs=argparse.REMAINDER,
        help="Additional auroralm.train flags placed after '--'.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.subcommand == "bootstrap":
            bootstrap_repo(
                repo_dir=args.repo_dir,
                repo_url=args.repo_url,
                branch=args.branch,
            )
            _emit(f"Bootstrapped {args.repo_dir} on branch {args.branch}.")
            return 0

        if args.subcommand == "preflight":
            gpu_info = verify_torch_and_gpu(
                require_t4=args.require_t4,
                allow_older_sm=args.allow_older_sm,
            )
            pin_info = verify_repo_pins(args.repo_dir)
            if not args.skip_pytest:
                rc = _default_run_cmd(
                    [sys.executable, "-m", "pytest", "-q", "-m", "not slow"],
                    cwd=args.repo_dir,
                )
                if rc != 0:
                    raise ColabRunnerError(
                        f"Pre-flight pytest suite failed with exit code {rc}."
                    )
            _emit(
                json.dumps(
                    {"gpu": gpu_info, "pins": pin_info, "status": "PASS"},
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0

        if args.subcommand == "stage-data":
            expected_sha = (
                None if args.no_stateful_pin else args.expected_stateful_sha256
            )
            summary = stage_dataset_to_scratch(
                drive_dataset_dir=args.drive_dataset_dir,
                local_dataset_dir=args.local_dataset_dir,
                expected_stateful_sha256=expected_sha,
            )
            _emit(json.dumps(summary, indent=2, sort_keys=True))
            return 0

        if args.subcommand == "train":
            action, completed, cmd = build_train_command(
                run_dir=args.run_dir,
                max_steps=args.max_steps,
                extra_train_args=args.train_args,
            )
            if action == "complete":
                _emit(
                    f"Run {args.run_dir} already completed "
                    f"{completed}/{args.max_steps} steps; skipping."
                )
                return 0
            _emit(
                f"[{action.upper()} from step {completed}/{args.max_steps}] "
                + " ".join(cmd)
            )
            return _default_run_cmd(cmd)

        raise ColabRunnerError(f"Unknown subcommand {args.subcommand!r}")
    except (ColabRunnerError, OSError, ValueError) as exc:
        _emit(f"colab_runner error: {exc}", error=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
