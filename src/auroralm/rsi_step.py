"""
Atomic Recursive Self-Improvement (RSI) step runner for AuroraLM.

Chains three fail-closed stages into a single reproducible iteration:

1. Verify dataset manifest SHA-256 digests, tokenizer provenance, and the
   unmodified ``auroralm.readiness_gate`` two-gate readiness audit (plus the
   dense ablation receipt when ``state_prior_scale > 0.0``).
2. Train a candidate sparse MoE model into ``runs/rsi_<step_id>/`` and
   atomically materialise ``candidate.pt`` with verified SHA-256 integrity.
3. Record held-out ``val_log_ppl`` (``no_state``, ``correct_state``,
   ``shuffled_state``) and validation expert-routing telemetry into a
   privacy-safe ``rsi_receipt.json`` containing aggregates and digests only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from auroralm.config import MOE_PILOT, AuroraLMConfig
from auroralm.promotion import (
    DEFAULT_MIN_ENTROPY_RATIO,
    DEFAULT_PROMOTION_EPSILON,
    promote_if_qualified,
)
from auroralm.readiness_gate import run_readiness_audit
from auroralm.state_schema import SCHEMA_FINGERPRINT, SCHEMA_VERSION
from auroralm.train import (
    DEFAULT_DATASET_DIR,
    DEFAULT_STATE_MIX_RATIO,
    DEFAULT_TOKENIZER_DIR,
    LATEST_CHECKPOINT_FILENAME,
    MODEL_CONFIG_PRESETS,
    STATE_CONDITIONED_MIX_MODE,
    SUPPORTED_TRAINING_MODES,
    ContractError,
    TrainingSettings,
    load_training_contracts,
    resolve_amp,
    resolve_device,
    run_training,
    sha256_file,
    validate_model_config,
    validate_settings,
)

logger = logging.getLogger(__name__)

RSI_RECEIPT_FORMAT_VERSION = 1
DEFAULT_RUNS_ROOT = Path("runs")
CANDIDATE_CHECKPOINT_FILENAME = "candidate.pt"
RSI_RECEIPT_FILENAME = "rsi_receipt.json"
GENERATED_READINESS_REPORT_FILENAME = "readiness_report.json"

_STEP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_REPO_ROOT = Path(__file__).resolve().parents[2]


class RSIError(RuntimeError):
    """Raised when an RSI step fails validation, training, or receipt checks."""


def validate_step_id(step_id: str) -> str:
    if not isinstance(step_id, str) or not _STEP_ID_PATTERN.match(step_id):
        raise ValueError(
            "step_id must be 1..64 characters of [A-Za-z0-9._-] starting "
            "with an alphanumeric character."
        )
    return step_id


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_PATTERN.match(value))


def _is_finite_float(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(dict(value), indent=2, sort_keys=True) + "\n").encode("utf-8")


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_copy_file(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    digest = hashlib.sha256()
    try:
        with source.open("rb") as src, temporary.open("wb") as dst:
            for chunk in iter(lambda: src.read(1024 * 1024), b""):
                digest.update(chunk)
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return digest.hexdigest()


def resolve_git_commit(repo_root: Path = _REPO_ROOT) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = completed.stdout.strip()
    return commit if len(commit) == 40 else "unknown"


def _cli_path(path: Path) -> str:
    return path.as_posix()


def build_reproduce_command(
    *,
    step_id: str,
    runs_root: Path,
    dataset_dir: Path,
    tokenizer_dir: Path,
    model_preset: str,
    model_config: AuroraLMConfig,
    settings: TrainingSettings,
    eval_every: int,
    eval_batches: int,
    checkpoint_every: int,
    device_arg: str,
    readiness_report_path: Path | None,
    dense_ablation_receipt_path: Path | None,
    init_from: Path | None,
) -> str:
    parts: list[str] = [
        "python",
        "-m",
        "auroralm.rsi_step",
        "--step-id",
        step_id,
        "--runs-root",
        _cli_path(runs_root),
        "--dataset-dir",
        _cli_path(dataset_dir),
        "--tokenizer-dir",
        _cli_path(tokenizer_dir),
        "--model-config",
        model_preset,
        "--training-mode",
        settings.training_mode,
        "--device",
        device_arg,
        "--amp",
        settings.amp,
        "--max-steps",
        str(settings.max_steps),
        "--batch-size",
        str(settings.batch_size),
        "--gradient-accumulation",
        str(settings.gradient_accumulation),
        "--max-lr",
        repr(settings.max_lr),
        "--min-lr",
        repr(settings.min_lr),
        "--warmup-steps",
        str(settings.warmup_steps),
        "--weight-decay",
        repr(settings.weight_decay),
        "--gradient-clip",
        repr(settings.gradient_clip),
        "--aux-loss-weight",
        repr(model_config.aux_loss_weight),
        "--router-z-loss-weight",
        repr(model_config.router_z_loss_weight),
        "--state-dropout",
        repr(model_config.state_dropout),
        "--state-prior-scale",
        repr(model_config.state_prior_scale),
        "--seed",
        str(settings.seed),
        "--eval-every",
        str(eval_every),
        "--eval-batches",
        str(eval_batches),
        "--checkpoint-every",
        str(checkpoint_every),
    ]
    if settings.training_mode == STATE_CONDITIONED_MIX_MODE:
        parts.extend(["--state-mix-ratio", repr(settings.state_mix_ratio)])
    if settings.distill_mix_ratio > 0.0:
        parts.extend(["--distill-mix-ratio", repr(settings.distill_mix_ratio)])
    if readiness_report_path is not None:
        parts.extend(["--readiness-report", _cli_path(readiness_report_path)])
    if dense_ablation_receipt_path is not None:
        parts.extend(
            [
                "--dense-ablation-receipt",
                _cli_path(dense_ablation_receipt_path),
            ]
        )
    if init_from is not None:
        parts.extend(["--init-from", _cli_path(init_from)])
    if not settings.deterministic:
        parts.append("--allow-nondeterministic")
    if settings.max_train_documents is not None:
        parts.extend(["--max-train-documents", str(settings.max_train_documents)])
    if settings.max_validation_documents is not None:
        parts.extend(
            [
                "--max-validation-documents",
                str(settings.max_validation_documents),
            ]
        )
    return " ".join(shlex.quote(part) for part in parts)


def validate_rsi_receipt(receipt: Mapping[str, Any]) -> None:
    if receipt.get("format_version") != RSI_RECEIPT_FORMAT_VERSION:
        raise RSIError("Unsupported rsi_receipt format_version.")
    step_id = receipt.get("step_id")
    if not isinstance(step_id, str):
        raise RSIError("rsi_receipt is missing a valid step_id.")
    validate_step_id(step_id)

    seed = receipt.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise RSIError("rsi_receipt seed must be an int.")
    git_commit = receipt.get("git_commit")
    if not isinstance(git_commit, str) or not git_commit:
        raise RSIError("rsi_receipt git_commit must be a non-empty string.")
    if receipt.get("schema_version") != SCHEMA_VERSION:
        raise RSIError("rsi_receipt schema_version does not match current schema.")
    if receipt.get("schema_fingerprint") != SCHEMA_FINGERPRINT:
        raise RSIError("rsi_receipt schema_fingerprint does not match current schema.")

    training_mode = receipt.get("training_mode")
    if training_mode not in SUPPORTED_TRAINING_MODES:
        raise RSIError(f"Unsupported rsi_receipt training_mode: {training_mode!r}")

    for digest_key in (
        "dataset_manifest_sha256",
        "documents_sha256",
        "candidate_sha256",
    ):
        if not _is_sha256(receipt.get(digest_key)):
            raise RSIError(f"rsi_receipt {digest_key} is not a valid SHA-256 digest.")

    tokenizer_fp = receipt.get("tokenizer_fingerprint")
    if not isinstance(tokenizer_fp, str) or not tokenizer_fp:
        raise RSIError("rsi_receipt tokenizer_fingerprint is missing.")

    config_map = receipt.get("config")
    if not isinstance(config_map, Mapping):
        raise RSIError("rsi_receipt config block is missing.")
    for required_cfg in (
        "hidden_size",
        "num_experts",
        "top_k_experts",
        "max_lr",
        "aux_loss_weight",
        "router_z_loss_weight",
        "state_dropout",
        "state_prior_scale",
    ):
        if required_cfg not in config_map:
            raise RSIError(f"rsi_receipt config is missing {required_cfg!r}.")
    num_experts = config_map.get("num_experts")
    if (
        isinstance(num_experts, bool)
        or not isinstance(num_experts, int)
        or num_experts < 1
    ):
        raise RSIError("rsi_receipt config.num_experts must be a positive integer.")

    if not _is_finite_float(receipt.get("validation_loss")):
        raise RSIError("rsi_receipt validation_loss must be finite.")

    val_log_ppl = receipt.get("val_log_ppl")
    if not isinstance(val_log_ppl, Mapping):
        raise RSIError("rsi_receipt val_log_ppl block is missing.")
    if not _is_finite_float(val_log_ppl.get("no_state")):
        raise RSIError("rsi_receipt val_log_ppl['no_state'] must be finite.")
    if training_mode == STATE_CONDITIONED_MIX_MODE:
        for key in ("correct_state", "shuffled_state"):
            if not _is_finite_float(val_log_ppl.get(key)):
                raise RSIError(f"rsi_receipt val_log_ppl[{key!r}] must be finite.")
        if not _is_sha256(receipt.get("stateful_turns_sha256")):
            raise RSIError("rsi_receipt stateful_turns_sha256 is missing or invalid.")
        if not _is_sha256(receipt.get("readiness_report_sha256")):
            raise RSIError("rsi_receipt readiness_report_sha256 is missing or invalid.")
    settings_map = receipt.get("settings")
    if isinstance(settings_map, Mapping):
        raw_distill = settings_map.get("distill_mix_ratio", 0.0)
        if (
            isinstance(raw_distill, (int, float))
            and not isinstance(raw_distill, bool)
            and float(raw_distill) > 0.0
            and not _is_sha256(receipt.get("synthetic_rollouts_sha256"))
        ):
            raise RSIError(
                "rsi_receipt synthetic_rollouts_sha256 is required when "
                "distill_mix_ratio > 0.0."
            )

    for metric_key in (
        "routing_entropy_min",
        "routing_entropy_mean",
        "expert_load_cv",
        "expert_load_min_ratio",
        "expert_load_max_ratio",
    ):
        if not _is_finite_float(receipt.get(metric_key)):
            raise RSIError(f"rsi_receipt {metric_key} must be a finite float.")

    reproduce = receipt.get("reproduce_command")
    if not isinstance(reproduce, str) or not reproduce.strip():
        raise RSIError("rsi_receipt reproduce_command must be a non-empty string.")


def _verify_finite_checkpoint(checkpoint_path: Path) -> None:
    payload = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(payload, Mapping):
        raise RSIError("Candidate checkpoint payload is not a mapping.")
    model_state = payload.get("model_state")
    if not isinstance(model_state, Mapping) or not model_state:
        raise RSIError("Candidate checkpoint model_state is missing.")
    nonfinite = [
        name
        for name, tensor in model_state.items()
        if isinstance(tensor, torch.Tensor)
        and tensor.is_floating_point()
        and not torch.isfinite(tensor).all()
    ]
    if nonfinite:
        raise RSIError(
            f"Candidate checkpoint contains non-finite tensors: {nonfinite[:3]}"
        )


def run_rsi_step(
    *,
    step_id: str,
    dataset_dir: Path,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    runs_root: Path = DEFAULT_RUNS_ROOT,
    model_config: AuroraLMConfig = MOE_PILOT,
    model_preset: str = "moe_pilot",
    settings: TrainingSettings | None = None,
    device: torch.device | None = None,
    device_arg: str = "auto",
    eval_every: int = 100,
    eval_batches: int = 20,
    checkpoint_every: int | None = None,
    progress_every: int = 10,
    readiness_report_path: Path | None = None,
    base_candidate_run: Path | None = None,
    base_baseline_run: Path | None = None,
    scorecard_path: Path | None = None,
    calibration_manifest_path: Path | None = None,
    dense_ablation_receipt_path: Path | None = None,
    init_from: Path | None = None,
    champion_manifest_path: Path | None = None,
    promotion_epsilon: float = DEFAULT_PROMOTION_EPSILON,
    min_entropy_ratio: float = DEFAULT_MIN_ENTROPY_RATIO,
    ci_passed: bool = True,
) -> dict[str, Any]:
    validate_step_id(step_id)
    if model_config.num_experts < 1:
        raise RSIError(
            "run_rsi_step requires a sparse MoE configuration (num_experts > 0)."
        )
    if not 0.0 <= float(model_config.state_dropout) < 1.0 or isinstance(
        model_config.state_dropout, bool
    ):
        raise ValueError("state_dropout must be in [0.0, 1.0).")

    resolved_device = device if device is not None else resolve_device(device_arg)
    if settings is None:
        settings = TrainingSettings(
            max_steps=model_config.max_steps,
            batch_size=model_config.batch_size,
            gradient_accumulation=1,
            max_lr=model_config.max_lr,
            min_lr=model_config.min_lr,
            warmup_steps=model_config.warmup_steps,
            weight_decay=0.1,
            gradient_clip=model_config.gradient_clip,
            seed=42,
            amp="auto",
            deterministic=True,
            max_train_documents=None,
            max_validation_documents=None,
            training_mode=STATE_CONDITIONED_MIX_MODE,
            state_mix_ratio=DEFAULT_STATE_MIX_RATIO,
        )
    validate_settings(settings)
    resolved_amp = resolve_amp(settings.amp, resolved_device)
    if resolved_amp != settings.amp:
        settings = replace(settings, amp=resolved_amp)

    # Keep model_config's optimisation metadata aligned with actual TrainingSettings.
    effective_checkpoint_every = (
        checkpoint_every
        if checkpoint_every is not None
        else min(model_config.checkpoint_every, settings.max_steps)
    )
    synced_config = replace(
        model_config,
        max_lr=settings.max_lr,
        min_lr=settings.min_lr,
        warmup_steps=settings.warmup_steps,
        max_steps=settings.max_steps,
        batch_size=settings.batch_size,
        gradient_clip=settings.gradient_clip,
        checkpoint_every=effective_checkpoint_every,
    )
    validate_model_config(synced_config)

    runs_root = Path(runs_root)
    dataset_dir = Path(dataset_dir)
    tokenizer_dir = Path(tokenizer_dir)
    step_dir = runs_root / f"rsi_{step_id}"
    if step_dir.exists():
        raise RSIError(
            f"RSI step directory already exists: {step_dir}. "
            "Supply a fresh step_id so previous receipts remain immutable."
        )

    staged_readiness_path: Path | None = None
    effective_readiness_path = readiness_report_path
    try:
        # --- Step A: Dataset Manifest & Readiness Gate Audit ---
        if settings.training_mode == STATE_CONDITIONED_MIX_MODE:
            if effective_readiness_path is None:
                if base_candidate_run is None or base_baseline_run is None:
                    raise ContractError(
                        "state_conditioned_mix RSI steps require either "
                        "--readiness-report or both --base-candidate-run and "
                        "--base-baseline-run for live readiness_gate auditing."
                    )
                audit_report = run_readiness_audit(
                    candidate_run=base_candidate_run,
                    baseline_run=base_baseline_run,
                    dataset_dir=dataset_dir,
                    scorecard_path=scorecard_path,
                    calibration_manifest_path=calibration_manifest_path,
                )
                decision = audit_report.get("decision", {})
                if decision.get("state_conditioned_training_authorised") is not True:
                    raise ContractError(
                        "Readiness gate audit blocked state-conditioned RSI step: "
                        f"gate_1={audit_report.get('gate_1', {}).get('status')!r}, "
                        f"gate_2={audit_report.get('gate_2', {}).get('status')!r}."
                    )
                staged_readiness_path = (
                    runs_root / f".rsi_{step_id}_readiness_audit.tmp.json"
                )
                _atomic_write_bytes(staged_readiness_path, _json_bytes(audit_report))
                effective_readiness_path = staged_readiness_path

        load_training_contracts(
            dataset_dir,
            tokenizer_dir,
            synced_config,
            training_mode=settings.training_mode,
            readiness_report_path=effective_readiness_path,
            dense_ablation_receipt_path=dense_ablation_receipt_path,
            distill_mix_ratio=settings.distill_mix_ratio,
        )

        # --- Step B: Candidate MoE Training & Atomic candidate.pt ---
        logger.info("Starting RSI step %s in %s", step_id, step_dir)
        train_result = run_training(
            model_config=synced_config,
            dataset_dir=dataset_dir,
            tokenizer_dir=tokenizer_dir,
            run_dir=step_dir,
            settings=settings,
            device=resolved_device,
            eval_every=eval_every,
            eval_batches=eval_batches,
            checkpoint_every=effective_checkpoint_every,
            progress_every=progress_every,
            init_from=init_from,
            readiness_report_path=effective_readiness_path,
            dense_ablation_receipt_path=dense_ablation_receipt_path,
        )
        if staged_readiness_path is not None and staged_readiness_path.is_file():
            persisted_report_path = step_dir / GENERATED_READINESS_REPORT_FILENAME
            _atomic_copy_file(staged_readiness_path, persisted_report_path)
            effective_readiness_path = persisted_report_path
    finally:
        if staged_readiness_path is not None and staged_readiness_path.exists():
            staged_readiness_path.unlink()

    completed_steps = train_result.get("completed_steps")
    if completed_steps != settings.max_steps:
        raise RSIError(
            f"Candidate training stopped at step {completed_steps}; "
            f"expected {settings.max_steps}."
        )

    latest_info = json.loads(
        (step_dir / LATEST_CHECKPOINT_FILENAME).read_text(encoding="utf-8")
    )
    final_ckpt_name = latest_info.get("checkpoint")
    expected_ckpt_sha256 = latest_info.get("sha256")
    if not isinstance(final_ckpt_name, str) or not _is_sha256(expected_ckpt_sha256):
        raise RSIError("latest.json in RSI run directory is incomplete.")
    final_ckpt_path = step_dir / final_ckpt_name
    if not final_ckpt_path.is_file():
        raise RSIError(f"Final checkpoint is missing: {final_ckpt_path}")

    candidate_path = step_dir / CANDIDATE_CHECKPOINT_FILENAME
    candidate_sha256 = _atomic_copy_file(final_ckpt_path, candidate_path)
    if (
        candidate_sha256 != expected_ckpt_sha256
        or sha256_file(candidate_path) != expected_ckpt_sha256
    ):
        raise RSIError("candidate.pt SHA-256 verification failed after atomic save.")
    _verify_finite_checkpoint(candidate_path)

    # --- Step C: Held-Out val_log_ppl & Routing Telemetry Receipt ---
    last_metrics = train_result.get("last_metrics", {})
    validation_loss = last_metrics.get("validation_loss")
    if not _is_finite_float(validation_loss):
        raise RSIError("Final RSI metrics lack a finite validation_loss.")

    raw_ablations = last_metrics.get("val_log_ppl")
    if settings.training_mode == STATE_CONDITIONED_MIX_MODE:
        if not isinstance(raw_ablations, Mapping):
            raise RSIError(
                "state_conditioned_mix RSI run is missing held-out val_log_ppl."
            )
        val_log_ppl: dict[str, float | None] = {
            "no_state": float(raw_ablations["no_state"]),
            "correct_state": float(raw_ablations["correct_state"]),
            "shuffled_state": float(raw_ablations["shuffled_state"]),
        }
    else:
        val_log_ppl = {
            "no_state": float(validation_loss),
            "correct_state": None,
            "shuffled_state": None,
        }

    val_routing = last_metrics.get("val_routing")
    if not isinstance(val_routing, Mapping):
        raise RSIError("Final RSI metrics lack validation MoE routing telemetry.")

    contracts_dict = train_result["contracts"]
    reproduce_cmd = build_reproduce_command(
        step_id=step_id,
        runs_root=runs_root,
        dataset_dir=dataset_dir,
        tokenizer_dir=tokenizer_dir,
        model_preset=model_preset,
        model_config=synced_config,
        settings=settings,
        eval_every=eval_every,
        eval_batches=eval_batches,
        checkpoint_every=effective_checkpoint_every,
        device_arg=device_arg,
        readiness_report_path=effective_readiness_path,
        dense_ablation_receipt_path=dense_ablation_receipt_path,
        init_from=init_from,
    )

    receipt: dict[str, Any] = {
        "format_version": RSI_RECEIPT_FORMAT_VERSION,
        "step_id": step_id,
        "seed": settings.seed,
        "git_commit": resolve_git_commit(),
        "schema_version": synced_config.schema_version,
        "schema_fingerprint": synced_config.schema_fingerprint,
        "training_mode": settings.training_mode,
        "tokenizer_fingerprint": contracts_dict["tokenizer_fingerprint"],
        "dataset_manifest_sha256": contracts_dict["dataset_manifest_sha256"],
        "documents_sha256": contracts_dict["documents_sha256"],
        "stateful_turns_sha256": contracts_dict.get("stateful_turns_sha256"),
        "readiness_report_sha256": contracts_dict.get("readiness_report_sha256"),
        "dense_ablation_receipt_sha256": contracts_dict.get(
            "dense_ablation_receipt_sha256"
        ),
        "synthetic_rollouts_sha256": contracts_dict.get("synthetic_rollouts_sha256"),
        "config": asdict(synced_config),
        "settings": asdict(settings),
        "completed_steps": completed_steps,
        "validation_loss": float(validation_loss),
        "val_log_ppl": val_log_ppl,
        "routing_entropy_min": float(val_routing["min_layer_router_entropy"]),
        "routing_entropy_mean": float(val_routing["mean_router_entropy"]),
        "expert_load_cv": float(val_routing["expert_load_cv"]),
        "expert_load_min_ratio": float(val_routing["expert_load_min_ratio"]),
        "expert_load_max_ratio": float(val_routing["expert_load_max_ratio"]),
        "candidate_checkpoint": CANDIDATE_CHECKPOINT_FILENAME,
        "candidate_sha256": candidate_sha256,
        "reproduce_command": reproduce_cmd,
    }
    validate_rsi_receipt(receipt)

    receipt_path = step_dir / RSI_RECEIPT_FILENAME
    _atomic_write_bytes(receipt_path, _json_bytes(receipt))

    if champion_manifest_path is not None:
        decision = promote_if_qualified(
            receipt_path,
            champion_manifest_path,
            candidate_checkpoint_path=candidate_path,
            tokenizer_dir=tokenizer_dir,
            epsilon=promotion_epsilon,
            min_entropy_ratio=min_entropy_ratio,
            ci_passed=ci_passed,
            device=resolved_device,
        )
        receipt["promotion"] = decision.to_dict()
        _atomic_write_bytes(receipt_path, _json_bytes(receipt))
    return receipt


def _build_parser() -> argparse.ArgumentParser:
    moe_presets = tuple(
        name for name, cfg in MODEL_CONFIG_PRESETS.items() if cfg.num_experts > 0
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step-id", required=True)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument(
        "--model-config",
        choices=moe_presets,
        default="moe_pilot",
        help="Named sparse-MoE preset to train.",
    )
    parser.add_argument(
        "--training-mode",
        choices=SUPPORTED_TRAINING_MODES,
        default=STATE_CONDITIONED_MIX_MODE,
    )
    parser.add_argument("--state-mix-ratio", type=float)
    parser.add_argument("--distill-mix-ratio", type=float, default=0.0)
    parser.add_argument("--readiness-report", type=Path)
    parser.add_argument("--base-candidate-run", type=Path)
    parser.add_argument("--base-baseline-run", type=Path)
    parser.add_argument("--scorecard", type=Path)
    parser.add_argument("--calibration-manifest", type=Path)
    parser.add_argument("--dense-ablation-receipt", type=Path)
    parser.add_argument("--init-from", type=Path)
    parser.add_argument("--champion-manifest", type=Path)
    parser.add_argument(
        "--promotion-epsilon",
        type=float,
        default=DEFAULT_PROMOTION_EPSILON,
    )
    parser.add_argument(
        "--min-entropy-ratio",
        type=float,
        default=DEFAULT_MIN_ENTROPY_RATIO,
    )
    parser.add_argument(
        "--ci-status",
        choices=("pass", "fail"),
        default="pass",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    parser.add_argument(
        "--amp",
        choices=("auto", "none", "bfloat16", "float16"),
        default="auto",
    )
    parser.add_argument("--max-steps", type=int, default=MOE_PILOT.max_steps)
    parser.add_argument("--batch-size", type=int, default=MOE_PILOT.batch_size)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--max-lr", type=float, default=MOE_PILOT.max_lr)
    parser.add_argument("--min-lr", type=float, default=MOE_PILOT.min_lr)
    parser.add_argument("--warmup-steps", type=int, default=MOE_PILOT.warmup_steps)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=MOE_PILOT.gradient_clip)
    parser.add_argument("--aux-loss-weight", type=float)
    parser.add_argument("--router-z-loss-weight", type=float)
    parser.add_argument("--state-dropout", type=float)
    parser.add_argument("--state-prior-scale", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--max-train-documents", type=int)
    parser.add_argument("--max-validation-documents", type=int)
    parser.add_argument("--allow-nondeterministic", action="store_true")
    parser.add_argument("--cpu-threads", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise ValueError("cpu_threads must be at least 1.")
        torch.set_num_threads(args.cpu_threads)

    model_config = MODEL_CONFIG_PRESETS[args.model_config]
    overrides: dict[str, Any] = {}
    if args.aux_loss_weight is not None:
        overrides["aux_loss_weight"] = args.aux_loss_weight
    if args.router_z_loss_weight is not None:
        overrides["router_z_loss_weight"] = args.router_z_loss_weight
    if args.state_dropout is not None:
        overrides["state_dropout"] = args.state_dropout
    if args.state_prior_scale is not None:
        overrides["state_prior_scale"] = args.state_prior_scale
    if overrides:
        model_config = replace(model_config, **overrides)

    if args.state_mix_ratio is None:
        state_mix_ratio = (
            DEFAULT_STATE_MIX_RATIO
            if args.training_mode == STATE_CONDITIONED_MIX_MODE
            else 0.0
        )
    else:
        state_mix_ratio = args.state_mix_ratio

    settings = TrainingSettings(
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        gradient_accumulation=args.gradient_accumulation,
        max_lr=args.max_lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        gradient_clip=args.gradient_clip,
        seed=args.seed,
        amp=args.amp,
        deterministic=not args.allow_nondeterministic,
        max_train_documents=args.max_train_documents,
        max_validation_documents=args.max_validation_documents,
        training_mode=args.training_mode,
        state_mix_ratio=state_mix_ratio,
        distill_mix_ratio=args.distill_mix_ratio,
    )
    receipt = run_rsi_step(
        step_id=args.step_id,
        dataset_dir=args.dataset_dir,
        tokenizer_dir=args.tokenizer_dir,
        runs_root=args.runs_root,
        model_config=model_config,
        model_preset=args.model_config,
        settings=settings,
        device_arg=args.device,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        checkpoint_every=args.checkpoint_every,
        progress_every=args.progress_every,
        readiness_report_path=args.readiness_report,
        base_candidate_run=args.base_candidate_run,
        base_baseline_run=args.base_baseline_run,
        scorecard_path=args.scorecard,
        calibration_manifest_path=args.calibration_manifest,
        dense_ablation_receipt_path=args.dense_ablation_receipt,
        init_from=args.init_from,
        champion_manifest_path=args.champion_manifest,
        promotion_epsilon=args.promotion_epsilon,
        min_entropy_ratio=args.min_entropy_ratio,
        ci_passed=(args.ci_status == "pass"),
    )
    receipt_path = Path(args.runs_root) / f"rsi_{args.step_id}" / RSI_RECEIPT_FILENAME
    target_ppl = (
        receipt["val_log_ppl"]["correct_state"]
        if receipt["val_log_ppl"]["correct_state"] is not None
        else receipt["val_log_ppl"]["no_state"]
    )
    sys.stdout.write(
        f"RSI step {receipt['step_id']} complete: "
        f"val_log_ppl={target_ppl:.4f} "
        f"entropy_min={receipt['routing_entropy_min']:.4f} "
        f"candidate_sha256={receipt['candidate_sha256'][:12]} "
        f"receipt={receipt_path}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
