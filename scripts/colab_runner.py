"""Reproducible Google Colab / Colab Pro runner for AuroraLM.

Targets verified Colab Pro Tesla T4 (16 GB VRAM, Turing sm_75, CUDA 13.0,
float16 + GradScaler) while seamlessly supporting Colab Pro L4 (sm_89) and
A100 (sm_80) bfloat16 runtimes backed by Google Drive persistence and fast
local NVMe scratch I/O:

    bootstrap   clone/fast-forward origin/staging and install editable package
                without clobbering Colab's preinstalled CUDA PyTorch wheel
    preflight   verify nvidia-smi, torch>=2.14.1,<3, CUDA sm_75+ AMP selection,
                /content/drive/MyDrive mount writability, frozen pins, and
                fast pytest checks
    stage-data      sync a prepared dataset from Google Drive to local Colab NVMe
                    (/content/data/...), reusing verified files and checking Gate 2
    hydrate-smollm  stream deterministic HuggingFaceTB/smollm-corpus Parquet
                    shards at pinned rev 3ba9d605774198c5868892d7a8deda78031a781f
                    and hydrate Software Heritage python-edu blobs onto Drive
    smoke-g0        validate staged dataset contracts and execute a 2-step train +
                    checkpoint + --resume latest smoke check before Stage G1
    train           launch or seamlessly --resume latest an auroralm.train stage
                    into a persistent Google Drive run directory across sessions
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import importlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_URL = "https://github.com/oanewman26-dot/AuroraLM.git"
DEFAULT_REPO_DIR = Path("/content/AuroraLM")
DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive")
DEFAULT_BRANCH = "staging"
FROZEN_V4_STATEFUL_SHA256 = (
    "3e596e5a5063519dd1b09e57bbe2d527920d74e3aac68c0daf75eb8d0815c34a"
)
FROZEN_TOKENIZER_FINGERPRINT = (
    "45cc10034fb48082d8c997c25a18a6d15f00f4b7335a231a1acdcf282030f14e"
)
FROZEN_ACTIVATION_CEILING = 0.6755945865328331
FROZEN_SMOLLM_REVISION = "3ba9d605774198c5868892d7a8deda78031a781f"
SMOLLM_HF_RESOLVE_BASE = (
    "https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus/resolve"
)
SWH_S3_CONTENT_BASE = "https://softwareheritage.s3.amazonaws.com/content"
SMOLLM_PARQUET_SHARD_COUNTS: dict[str, int] = {
    "fineweb-edu-dedup": 234,
    "cosmopedia-v2": 104,
    "python-edu": 2,
}
MINIMUM_TORCH_VERSION = (2, 14, 1)
MAXIMUM_TORCH_MAJOR = 3
MINIMUM_CUDA_CAPABILITY = (7, 5)
DEFAULT_CUBLAS_WORKSPACE_CONFIG = ":4096:8"

_UNCHECKPOINTED_STUB_FILES = frozenset({"run_config.json", "metrics.jsonl"})
_VERSION_PATTERN = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?")


class ColabRunnerError(RuntimeError):
    """Raised when a Colab preflight, Drive, dataset, or resume invariant fails."""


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


def query_nvidia_smi() -> dict[str, str] | None:
    """Return GPU name, driver version, and memory reported by nvidia-smi, if present."""
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return None
    try:
        completed = subprocess.run(
            [
                binary,
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first_line = next(
        (line.strip() for line in completed.stdout.splitlines() if line.strip()),
        "",
    )
    if not first_line:
        return None
    parts = [part.strip() for part in first_line.split(",")]
    if len(parts) < 3:
        return {"raw": first_line}
    return {
        "gpu_name": parts[0],
        "driver_version": parts[1],
        "memory_total": parts[2],
    }


def verify_drive_mount(drive_root: Path = DEFAULT_DRIVE_ROOT) -> dict[str, Any]:
    """Verify Google Drive is mounted and writable with atomic fsync durability."""
    drive_root = Path(drive_root)
    if not drive_root.is_dir():
        raise ColabRunnerError(
            f"Google Drive mount directory not found: {drive_root}. "
            "Run drive.mount('/content/drive') before starting."
        )
    probe_path = drive_root / f".auroralm_drive_probe_{os.getpid()}.tmp"
    try:
        with probe_path.open("wb") as handle:
            handle.write(b"auroralm-drive-ok\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise ColabRunnerError(
            f"Google Drive directory is not writable: {drive_root} ({exc})."
        ) from exc
    finally:
        if probe_path.exists():
            try:
                probe_path.unlink()
            except OSError:
                pass
    return {
        "drive_root": str(drive_root),
        "writable": True,
    }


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
            "Runtime -> Change runtime type -> T4 / L4 / A100 GPU before running."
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
    if capability < (8, 0) and resolved_amp != "float16":
        raise ColabRunnerError(
            f"Expected float16 AMP on sm_{major}{minor} ({device_name}), "
            f"but resolve_amp returned {resolved_amp!r}."
        )

    smi_info = query_nvidia_smi()
    result: dict[str, Any] = {
        "torch_version": torch_version,
        "cuda_version": torch.version.cuda,
        "device_name": device_name,
        "compute_capability": f"{major}.{minor}",
        "vram_gib": round(vram_bytes / float(1024**3), 2),
        "resolved_amp": resolved_amp,
        "grad_scaler_enabled": resolved_amp == "float16",
        "cublas_workspace_config": os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG",
            DEFAULT_CUBLAS_WORKSPACE_CONFIG,
        ),
    }
    if smi_info is not None:
        result["nvidia_smi"] = smi_info
    return result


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
    env = dict(os.environ)
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", DEFAULT_CUBLAS_WORKSPACE_CONFIG)
    return subprocess.call(list(cmd), cwd=cwd, env=env)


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


def _default_download_file(
    url: str,
    destination: Path,
    *,
    attempts: int = 6,
    timeout: int = 120,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f".{destination.name}.tmp")
    delay = 1.5
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "AuroraLM-colab-runner/1.0"},
        )
        try:
            with (
                urllib.request.urlopen(request, timeout=timeout) as response,
                tmp_path.open("wb") as handle,
            ):
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            tmp_path.replace(destination)
            return
        except urllib.error.HTTPError as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt == attempts:
                raise ColabRunnerError(f"HTTP {exc.code} downloading {url}") from exc
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt == attempts:
                raise ColabRunnerError(f"Failed downloading {url}: {exc}") from exc
        time.sleep(delay)
        delay = min(delay * 2.0, 15.0)


def _default_iter_parquet_rows(
    parquet_path: Path,
    columns: Sequence[str] | None = None,
) -> Iterator[dict[str, Any]]:
    try:
        pq_mod: Any = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:
        raise ColabRunnerError(
            "pyarrow is required to read SmolLM Parquet shards."
        ) from exc
    pq_file = pq_mod.ParquetFile(str(parquet_path))
    available = set(pq_file.schema_arrow.names)
    selected_cols = (
        [col for col in columns if col in available] if columns is not None else None
    )
    for batch in pq_file.iter_batches(batch_size=4096, columns=selected_cols):
        for row in batch.to_pylist():
            if isinstance(row, dict):
                yield row


def _default_fetch_swh_blob(
    blob_id: str,
    *,
    attempts: int = 4,
    timeout: int = 30,
) -> bytes | None:
    url = f"{SWH_S3_CONTENT_BASE}/{blob_id}"
    delay = 0.5
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "AuroraLM-colab-runner/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            if raw.startswith(b"\x1f\x8b"):
                return gzip.decompress(raw)
            return raw
        except urllib.error.HTTPError as exc:
            if exc.code in {403, 404}:
                return None
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt == attempts:
                return None
        except (OSError, TimeoutError, urllib.error.URLError, EOFError):
            if attempt == attempts:
                return None
        time.sleep(delay)
        delay = min(delay * 2.0, 4.0)
    return None


def _decode_source_bytes(raw: bytes, encoding_hint: Any) -> str:
    enc = (
        encoding_hint.strip()
        if isinstance(encoding_hint, str) and encoding_hint.strip()
        else "utf-8"
    )
    try:
        return raw.decode(enc, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def _verified_hydration_receipt(
    shard_path: Path,
    receipt_path: Path,
    *,
    config: str,
    revision_sha: str,
    seed: str,
    min_score: int | None,
    target_tokens: int,
) -> dict[str, Any] | None:
    if not shard_path.is_file() or not receipt_path.is_file():
        return None
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(receipt, dict):
        return None
    expected_bytes = receipt.get("bytes")
    expected_sha = receipt.get("sha256")
    actual_tokens = receipt.get("actual_tokens")
    if (
        receipt.get("config") != config
        or receipt.get("revision_sha") != revision_sha
        or receipt.get("seed") != seed
        or receipt.get("min_score") != min_score
        or not isinstance(actual_tokens, int)
        or actual_tokens < target_tokens
        or not isinstance(expected_bytes, int)
        or not isinstance(expected_sha, str)
    ):
        return None
    if shard_path.stat().st_size != expected_bytes:
        return None
    if sha256_file(shard_path) != expected_sha:
        return None
    return receipt


def _persist_hydrated_shard(
    *,
    scratch_jsonl: Path,
    output_jsonl: Path,
    receipt_path: Path,
    config: str,
    revision_sha: str,
    seed: str,
    min_score: int | None,
    target_tokens: int,
    actual_tokens: int,
    row_count: int,
) -> dict[str, Any]:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    byte_count = scratch_jsonl.stat().st_size
    digest = sha256_file(scratch_jsonl)
    tmp_out = output_jsonl.with_name(f".{output_jsonl.name}.tmp")
    try:
        shutil.copy2(scratch_jsonl, tmp_out)
        if tmp_out.stat().st_size != byte_count or sha256_file(tmp_out) != digest:
            raise ColabRunnerError(
                f"Drive sync verification failed for {output_jsonl.name}."
            )
        tmp_out.replace(output_jsonl)
    finally:
        if tmp_out.exists():
            tmp_out.unlink()
        if scratch_jsonl.exists():
            scratch_jsonl.unlink()

    receipt = {
        "actual_tokens": actual_tokens,
        "bytes": byte_count,
        "config": config,
        "file": output_jsonl.name,
        "min_score": min_score,
        "revision_sha": revision_sha,
        "row_count": row_count,
        "seed": seed,
        "sha256": digest,
        "status": "hydrated",
        "target_tokens": target_tokens,
    }
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return receipt


def _coerce_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed >= 1 else None


def hydrate_smollm_shards(
    *,
    output_dir: Path,
    scratch_dir: Path,
    tokenizer_dir: Path = PROJECT_ROOT / "artifacts" / "aurora_bpe_8192_v1",
    revision_sha: str = FROZEN_SMOLLM_REVISION,
    seed: str = "aurora-smollm-v2",
    fineweb_target_tokens: int = 200_000_000,
    fineweb_min_score: int = 3,
    cosmopedia_target_tokens: int = 60_000_000,
    python_edu_target_tokens: int = 30_000_000,
    python_edu_min_score: int = 4,
    swh_workers: int = 32,
    shard_counts: Mapping[str, int] = SMOLLM_PARQUET_SHARD_COUNTS,
    download_file_fn: Callable[[str, Path], None] = _default_download_file,
    iter_parquet_rows_fn: Callable[
        [Path, Sequence[str] | None], Iterator[dict[str, Any]]
    ] = _default_iter_parquet_rows,
    fetch_swh_blob_fn: Callable[[str], bytes | None] = _default_fetch_swh_blob,
) -> dict[str, Any]:
    """Stream deterministic SmolLM Parquet slices and hydrate python-edu blobs."""
    from auroralm.dataset import clean_code_text, clean_text
    from auroralm.tokenizer import AuroraTokenizer

    if swh_workers < 1:
        raise ValueError("swh_workers must be at least 1.")
    if (
        fineweb_target_tokens < 0
        or cosmopedia_target_tokens < 0
        or python_edu_target_tokens < 0
    ):
        raise ValueError("Target token budgets must be non-negative.")
    if (
        fineweb_target_tokens == 0
        and cosmopedia_target_tokens == 0
        and python_edu_target_tokens == 0
    ):
        raise ValueError("At least one positive target token budget is required.")

    output_dir = Path(output_dir)
    scratch_dir = Path(scratch_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}

    # 1. FineWeb-Edu-Dedup
    if fineweb_target_tokens > 0:
        fw_out = output_dir / "fineweb_edu_dedup.jsonl"
        fw_receipt_path = output_dir / "fineweb_edu_dedup.jsonl.receipt.json"
        existing = _verified_hydration_receipt(
            fw_out,
            fw_receipt_path,
            config="fineweb-edu-dedup",
            revision_sha=revision_sha,
            seed=seed,
            min_score=fineweb_min_score,
            target_tokens=fineweb_target_tokens,
        )
        if existing is not None:
            results["fineweb-edu-dedup"] = {**existing, "status": "reused"}
        else:
            total_shards = int(shard_counts["fineweb-edu-dedup"])
            indices = list(range(total_shards))
            random.Random(f"{seed}:parquet:fineweb-edu-dedup").shuffle(indices)
            fw_scratch = scratch_dir / "fineweb_edu_dedup.jsonl.building"
            tokens = 0
            rows_written = 0
            next_report = 25_000_000
            with fw_scratch.open("w", encoding="utf-8") as handle:
                for shard_idx in indices:
                    rel = (
                        f"fineweb-edu-dedup/"
                        f"train-{shard_idx:05d}-of-{total_shards:05d}.parquet"
                    )
                    url = f"{SMOLLM_HF_RESOLVE_BASE}/{revision_sha}/{rel}"
                    local_pq = scratch_dir / f"fw_{shard_idx:05d}.parquet"
                    _emit(f"[fineweb-edu-dedup] fetching {rel}...")
                    try:
                        download_file_fn(url, local_pq)
                        for row in iter_parquet_rows_fn(
                            local_pq,
                            ("id", "text", "metadata"),
                        ):
                            meta = row.get("metadata")
                            if not isinstance(meta, Mapping):
                                continue
                            if meta.get("language") not in (None, "en"):
                                continue
                            score_val = _coerce_positive_int(meta.get("int_score"))
                            if score_val is None or score_val < fineweb_min_score:
                                continue
                            tok_count = _coerce_positive_int(meta.get("token_count"))
                            if tok_count is None:
                                continue
                            raw_text = row.get("text")
                            if not isinstance(raw_text, str) or not clean_text(
                                raw_text
                            ):
                                continue
                            payload = {
                                "id": row.get("id"),
                                "metadata": {
                                    "int_score": score_val,
                                    "language": meta.get("language", "en"),
                                    "language_score": meta.get("language_score"),
                                    "token_count": tok_count,
                                },
                                "text": raw_text,
                            }
                            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                            tokens += tok_count
                            rows_written += 1
                            if tokens >= next_report:
                                _emit(
                                    f"[fineweb-edu-dedup] {tokens:,}/"
                                    f"{fineweb_target_tokens:,} tokens "
                                    f"({rows_written:,} docs)"
                                )
                                next_report += 25_000_000
                            if tokens >= fineweb_target_tokens:
                                break
                    finally:
                        if local_pq.exists():
                            local_pq.unlink()
                    if tokens >= fineweb_target_tokens:
                        break
            if tokens < fineweb_target_tokens:
                raise ColabRunnerError(
                    f"fineweb-edu-dedup exhausted shards at {tokens:,}/"
                    f"{fineweb_target_tokens:,} tokens."
                )
            results["fineweb-edu-dedup"] = _persist_hydrated_shard(
                scratch_jsonl=fw_scratch,
                output_jsonl=fw_out,
                receipt_path=fw_receipt_path,
                config="fineweb-edu-dedup",
                revision_sha=revision_sha,
                seed=seed,
                min_score=fineweb_min_score,
                target_tokens=fineweb_target_tokens,
                actual_tokens=tokens,
                row_count=rows_written,
            )

    # 2. Cosmopedia-v2
    if cosmopedia_target_tokens > 0:
        cp_out = output_dir / "cosmopedia_v2.jsonl"
        cp_receipt_path = output_dir / "cosmopedia_v2.jsonl.receipt.json"
        existing = _verified_hydration_receipt(
            cp_out,
            cp_receipt_path,
            config="cosmopedia-v2",
            revision_sha=revision_sha,
            seed=seed,
            min_score=None,
            target_tokens=cosmopedia_target_tokens,
        )
        if existing is not None:
            results["cosmopedia-v2"] = {**existing, "status": "reused"}
        else:
            total_shards = int(shard_counts["cosmopedia-v2"])
            indices = list(range(total_shards))
            random.Random(f"{seed}:parquet:cosmopedia-v2").shuffle(indices)
            cp_scratch = scratch_dir / "cosmopedia_v2.jsonl.building"
            tokens = 0
            rows_written = 0
            next_report = 15_000_000
            with cp_scratch.open("w", encoding="utf-8") as handle:
                for shard_idx in indices:
                    rel = (
                        f"cosmopedia-v2/"
                        f"train-{shard_idx:05d}-of-{total_shards:05d}.parquet"
                    )
                    url = f"{SMOLLM_HF_RESOLVE_BASE}/{revision_sha}/{rel}"
                    local_pq = scratch_dir / f"cp_{shard_idx:05d}.parquet"
                    _emit(f"[cosmopedia-v2] fetching {rel}...")
                    try:
                        download_file_fn(url, local_pq)
                        for row in iter_parquet_rows_fn(
                            local_pq,
                            (
                                "text",
                                "token_length",
                                "audience",
                                "format",
                                "seed_data",
                            ),
                        ):
                            tok_count = _coerce_positive_int(row.get("token_length"))
                            if tok_count is None:
                                continue
                            raw_text = row.get("text")
                            if not isinstance(raw_text, str) or not clean_text(
                                raw_text
                            ):
                                continue
                            payload = {
                                "audience": row.get("audience"),
                                "format": row.get("format"),
                                "seed_data": row.get("seed_data"),
                                "text": raw_text,
                                "token_length": tok_count,
                            }
                            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                            tokens += tok_count
                            rows_written += 1
                            if tokens >= next_report:
                                _emit(
                                    f"[cosmopedia-v2] {tokens:,}/"
                                    f"{cosmopedia_target_tokens:,} tokens "
                                    f"({rows_written:,} docs)"
                                )
                                next_report += 15_000_000
                            if tokens >= cosmopedia_target_tokens:
                                break
                    finally:
                        if local_pq.exists():
                            local_pq.unlink()
                    if tokens >= cosmopedia_target_tokens:
                        break
            if tokens < cosmopedia_target_tokens:
                raise ColabRunnerError(
                    f"cosmopedia-v2 exhausted shards at {tokens:,}/"
                    f"{cosmopedia_target_tokens:,} tokens."
                )
            results["cosmopedia-v2"] = _persist_hydrated_shard(
                scratch_jsonl=cp_scratch,
                output_jsonl=cp_out,
                receipt_path=cp_receipt_path,
                config="cosmopedia-v2",
                revision_sha=revision_sha,
                seed=seed,
                min_score=None,
                target_tokens=cosmopedia_target_tokens,
                actual_tokens=tokens,
                row_count=rows_written,
            )

    # 3. Python-Edu (hydrated from Software Heritage public S3)
    if python_edu_target_tokens > 0:
        py_out = output_dir / "python_edu_hydrated.jsonl"
        py_receipt_path = output_dir / "python_edu_hydrated.jsonl.receipt.json"
        existing = _verified_hydration_receipt(
            py_out,
            py_receipt_path,
            config="python-edu",
            revision_sha=revision_sha,
            seed=seed,
            min_score=python_edu_min_score,
            target_tokens=python_edu_target_tokens,
        )
        if existing is not None:
            results["python-edu"] = {**existing, "status": "reused"}
        else:
            tokenizer = AuroraTokenizer.load(Path(tokenizer_dir))
            total_shards = int(shard_counts["python-edu"])
            indices = list(range(total_shards))
            random.Random(f"{seed}:parquet:python-edu").shuffle(indices)
            py_scratch = scratch_dir / "python_edu_hydrated.jsonl.building"
            tokens = 0
            rows_written = 0
            skipped_blobs = 0
            next_report = 5_000_000

            def _hydrate_candidate(
                candidate: dict[str, Any],
            ) -> dict[str, Any] | None:
                inline_text = candidate.get("text")
                if isinstance(inline_text, str) and inline_text.strip():
                    cleaned = clean_code_text(inline_text)
                else:
                    raw_blob = fetch_swh_blob_fn(str(candidate["blob_id"]))
                    if raw_blob is None:
                        return None
                    decoded = _decode_source_bytes(
                        raw_blob,
                        candidate.get("src_encoding"),
                    )
                    cleaned = clean_code_text(decoded)
                if not cleaned:
                    return None
                tok_count = candidate.get("token_count")
                if not isinstance(tok_count, int) or tok_count < 1:
                    tok_count = len(tokenizer.encode(cleaned, add_special_tokens=False))
                if tok_count < 1:
                    return None
                return {
                    "blob_id": candidate["blob_id"],
                    "int_score": candidate["int_score"],
                    "repo_name": candidate.get("repo_name"),
                    "text": cleaned,
                    "token_count": tok_count,
                }

            with (
                py_scratch.open("w", encoding="utf-8") as handle,
                concurrent.futures.ThreadPoolExecutor(max_workers=swh_workers) as pool,
            ):
                for shard_idx in indices:
                    rel = (
                        f"python-edu/"
                        f"train-{shard_idx:05d}-of-{total_shards:05d}.parquet"
                    )
                    url = f"{SMOLLM_HF_RESOLVE_BASE}/{revision_sha}/{rel}"
                    local_pq = scratch_dir / f"py_{shard_idx:05d}.parquet"
                    _emit(f"[python-edu] fetching metadata {rel}...")
                    candidates: list[dict[str, Any]] = []
                    try:
                        download_file_fn(url, local_pq)
                        for row in iter_parquet_rows_fn(
                            local_pq,
                            (
                                "blob_id",
                                "repo_name",
                                "int_score",
                                "metadata",
                                "token_count",
                                "token_length",
                                "src_encoding",
                                "text",
                            ),
                        ):
                            meta = row.get("metadata")
                            meta_map = meta if isinstance(meta, Mapping) else {}
                            raw_score = row.get(
                                "int_score",
                                meta_map.get("int_score"),
                            )
                            score_val = _coerce_positive_int(raw_score)
                            if score_val is None or score_val < python_edu_min_score:
                                continue
                            blob_id = row.get("blob_id")
                            if not isinstance(blob_id, str) or not blob_id.strip():
                                continue
                            raw_tok = (
                                row.get("token_count")
                                if row.get("token_count") is not None
                                else row.get(
                                    "token_length",
                                    meta_map.get("token_count"),
                                )
                            )
                            candidates.append(
                                {
                                    "blob_id": blob_id.strip(),
                                    "int_score": score_val,
                                    "repo_name": row.get("repo_name"),
                                    "src_encoding": row.get("src_encoding"),
                                    "text": row.get("text"),
                                    "token_count": _coerce_positive_int(raw_tok),
                                }
                            )
                    finally:
                        if local_pq.exists():
                            local_pq.unlink()

                    random.Random(f"{seed}:rows:python-edu:{shard_idx}").shuffle(
                        candidates
                    )
                    _emit(
                        f"[python-edu] hydrating from {len(candidates):,} "
                        f"score>={python_edu_min_score} candidates "
                        f"(workers={swh_workers})..."
                    )
                    chunk_size = 512
                    for start in range(0, len(candidates), chunk_size):
                        chunk = candidates[start : start + chunk_size]
                        for hydrated in pool.map(_hydrate_candidate, chunk):
                            if hydrated is None:
                                skipped_blobs += 1
                                continue
                            handle.write(
                                json.dumps(hydrated, ensure_ascii=False) + "\n"
                            )
                            tokens += int(hydrated["token_count"])
                            rows_written += 1
                            if tokens >= next_report:
                                _emit(
                                    f"[python-edu] {tokens:,}/"
                                    f"{python_edu_target_tokens:,} tokens "
                                    f"({rows_written:,} files, "
                                    f"skipped={skipped_blobs:,})"
                                )
                                next_report += 5_000_000
                            if tokens >= python_edu_target_tokens:
                                break
                        if tokens >= python_edu_target_tokens:
                            break
                    if tokens >= python_edu_target_tokens:
                        break
            if tokens < python_edu_target_tokens:
                raise ColabRunnerError(
                    f"python-edu exhausted candidates at {tokens:,}/"
                    f"{python_edu_target_tokens:,} tokens."
                )
            persisted = _persist_hydrated_shard(
                scratch_jsonl=py_scratch,
                output_jsonl=py_out,
                receipt_path=py_receipt_path,
                config="python-edu",
                revision_sha=revision_sha,
                seed=seed,
                min_score=python_edu_min_score,
                target_tokens=python_edu_target_tokens,
                actual_tokens=tokens,
                row_count=rows_written,
            )
            results["python-edu"] = {
                **persisted,
                "skipped_blobs": skipped_blobs,
            }

    return {
        "output_dir": str(output_dir),
        "revision_sha": revision_sha,
        "seed": seed,
        "shards": results,
    }


def run_stage_g0_smoke(
    *,
    dataset_dir: Path,
    tokenizer_dir: Path,
    device_name: str = "auto",
    amp: str = "auto",
    expected_stateful_sha256: str | None = FROZEN_V4_STATEFUL_SHA256,
    calibration_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Validate Stage G0 dataset contracts and run a 2-step train + resume smoke test."""
    from auroralm.config import PILOT
    from auroralm.readiness_gate import evaluate_state_material_gate
    from auroralm.train import (
        TrainingSettings,
        resolve_amp,
        resolve_device,
        run_training,
    )

    dataset_dir = Path(dataset_dir)
    tokenizer_dir = Path(tokenizer_dir)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ColabRunnerError(f"Dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs = manifest.get("outputs")
    if not isinstance(outputs, Mapping):
        raise ColabRunnerError(f"Dataset manifest missing outputs: {manifest_path}")

    if expected_stateful_sha256 is not None:
        stateful_path = dataset_dir / "stateful_turns.jsonl"
        if not stateful_path.is_file():
            raise ColabRunnerError(
                f"Expected stateful_turns.jsonl in {dataset_dir} for v4 pin check."
            )
        actual_sha = sha256_file(stateful_path)
        if actual_sha != expected_stateful_sha256:
            raise ColabRunnerError(
                "Stage G0 stateful_turns.jsonl SHA-256 mismatch: "
                f"expected {expected_stateful_sha256}, found {actual_sha}."
            )
        gate_2 = evaluate_state_material_gate(
            dataset_dir=dataset_dir,
            calibration_manifest_path=calibration_manifest_path,
        )
        if gate_2.get("status") != "PASS":
            raise ColabRunnerError(
                f"Stage G0 dataset failed Gate 2: {gate_2.get('reasons')}"
            )

    device = resolve_device(device_name)
    resolved_amp = resolve_amp(amp, device)
    smoke_config = replace(
        PILOT,
        name="pilot_g0_smoke",
        context_length=64,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        intermediate_size=128,
    )
    settings = TrainingSettings(
        max_steps=2,
        batch_size=1,
        gradient_accumulation=1,
        max_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=1,
        weight_decay=0.01,
        gradient_clip=1.0,
        seed=20260728,
        amp=resolved_amp,
        deterministic=True,
        max_train_documents=32,
        max_validation_documents=16,
    )
    with tempfile.TemporaryDirectory(prefix="auroralm_g0_smoke_") as tmp:
        smoke_run_dir = Path(tmp) / "run"
        step1 = run_training(
            model_config=smoke_config,
            dataset_dir=dataset_dir,
            tokenizer_dir=tokenizer_dir,
            run_dir=smoke_run_dir,
            settings=settings,
            device=device,
            eval_every=1,
            eval_batches=1,
            checkpoint_every=1,
            progress_every=1,
            stop_after_step=1,
        )
        if step1.get("completed_steps") != 1:
            raise ColabRunnerError(
                "Stage G0 smoke run failed to stop cleanly at step 1."
            )
        step2 = run_training(
            model_config=smoke_config,
            dataset_dir=dataset_dir,
            tokenizer_dir=tokenizer_dir,
            run_dir=smoke_run_dir,
            settings=settings,
            device=device,
            eval_every=1,
            eval_batches=1,
            checkpoint_every=1,
            progress_every=1,
            resume="latest",
        )
        if step2.get("completed_steps") != 2:
            raise ColabRunnerError(
                "Stage G0 smoke run failed to resume cleanly to step 2."
            )

    return {
        "dataset_dir": str(dataset_dir),
        "device": str(device),
        "resolved_amp": resolved_amp,
        "resumed_steps_verified": 2,
        "status": "PASS",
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
    """Remove --init-from and --upcycle-dense-to-moe flags when switching to --resume."""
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
        if token == "--upcycle-dense-to-moe":
            continue
        filtered.append(token)
    return filtered


def _pin_resume_amp_from_run_config(
    run_dir: Path,
    args: Sequence[str],
) -> list[str]:
    """Preserve a run's recorded settings.amp across mid-run GPU switches (e.g. T4 -> L4)."""
    run_config_path = run_dir / "run_config.json"
    if not run_config_path.is_file():
        return list(args)
    try:
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return list(args)
    settings = run_config.get("settings") if isinstance(run_config, Mapping) else None
    locked_amp = settings.get("amp") if isinstance(settings, Mapping) else None
    if not isinstance(locked_amp, str) or locked_amp not in {
        "none",
        "float16",
        "bfloat16",
    }:
        return list(args)

    updated: list[str] = []
    replaced = False
    index = 0
    tokens = list(args)
    while index < len(tokens):
        token = tokens[index]
        if token == "--amp" and index + 1 < len(tokens):
            if tokens[index + 1] == "auto":
                updated.extend(["--amp", locked_amp])
            else:
                updated.extend([token, tokens[index + 1]])
            replaced = True
            index += 2
            continue
        if token.startswith("--amp="):
            value = token.split("=", 1)[1]
            updated.append(f"--amp={locked_amp}" if value == "auto" else token)
            replaced = True
            index += 1
            continue
        updated.append(token)
        index += 1

    if not replaced:
        updated.extend(["--amp", locked_amp])
    return updated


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
        cleaned_extra = _pin_resume_amp_from_run_config(run_dir, cleaned_extra)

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
        default=DEFAULT_REPO_DIR,
    )
    boot.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    boot.add_argument("--branch", default=DEFAULT_BRANCH)

    pre = subparsers.add_parser(
        "preflight",
        help="Verify GPU, AMP resolution, Google Drive mount, frozen pins, and fast tests.",
    )
    pre.add_argument("--repo-dir", type=Path, default=PROJECT_ROOT)
    pre.add_argument("--drive-root", type=Path, default=DEFAULT_DRIVE_ROOT)
    pre.add_argument("--skip-drive-check", action="store_true")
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

    hydrate = subparsers.add_parser(
        "hydrate-smollm",
        help=(
            "Stream deterministic HuggingFaceTB/smollm-corpus Parquet slices "
            "and hydrate Software Heritage python-edu blobs onto Google Drive."
        ),
    )
    hydrate.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_DRIVE_ROOT / "AuroraLM_data" / "shards",
    )
    hydrate.add_argument(
        "--scratch-dir",
        type=Path,
        default=Path("/content/smollm_scratch"),
    )
    hydrate.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "aurora_bpe_8192_v1",
    )
    hydrate.add_argument("--revision-sha", default=FROZEN_SMOLLM_REVISION)
    hydrate.add_argument("--seed", default="aurora-smollm-v2")
    hydrate.add_argument("--fineweb-target-tokens", type=int, default=200_000_000)
    hydrate.add_argument("--fineweb-min-score", type=int, default=3)
    hydrate.add_argument("--cosmopedia-target-tokens", type=int, default=60_000_000)
    hydrate.add_argument("--python-edu-target-tokens", type=int, default=30_000_000)
    hydrate.add_argument("--python-edu-min-score", type=int, default=4)
    hydrate.add_argument("--swh-workers", type=int, default=32)

    smoke = subparsers.add_parser(
        "smoke-g0",
        help="Validate Stage G0 dataset contracts and run a 2-step train/resume smoke test.",
    )
    smoke.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/content/data/pilot_gpu_ablation_v4"),
    )
    smoke.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "aurora_bpe_8192_v1",
    )
    smoke.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    smoke.add_argument(
        "--amp",
        choices=("auto", "none", "bfloat16", "float16"),
        default="auto",
    )
    smoke.add_argument(
        "--expected-stateful-sha256",
        default=FROZEN_V4_STATEFUL_SHA256,
    )
    smoke.add_argument(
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
            drive_info: dict[str, Any] = (
                {"checked": False}
                if args.skip_drive_check
                else verify_drive_mount(args.drive_root)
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
                    {
                        "drive": drive_info,
                        "gpu": gpu_info,
                        "pins": pin_info,
                        "status": "PASS",
                    },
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

        if args.subcommand == "hydrate-smollm":
            hydration = hydrate_smollm_shards(
                output_dir=args.output_dir,
                scratch_dir=args.scratch_dir,
                tokenizer_dir=args.tokenizer_dir,
                revision_sha=args.revision_sha,
                seed=args.seed,
                fineweb_target_tokens=args.fineweb_target_tokens,
                fineweb_min_score=args.fineweb_min_score,
                cosmopedia_target_tokens=args.cosmopedia_target_tokens,
                python_edu_target_tokens=args.python_edu_target_tokens,
                python_edu_min_score=args.python_edu_min_score,
                swh_workers=args.swh_workers,
            )
            _emit(json.dumps(hydration, indent=2, sort_keys=True))
            return 0

        if args.subcommand == "smoke-g0":
            expected_sha = (
                None if args.no_stateful_pin else args.expected_stateful_sha256
            )
            smoke_summary = run_stage_g0_smoke(
                dataset_dir=args.dataset_dir,
                tokenizer_dir=args.tokenizer_dir,
                device_name=args.device,
                amp=args.amp,
                expected_stateful_sha256=expected_sha,
            )
            _emit(json.dumps(smoke_summary, indent=2, sort_keys=True))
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
