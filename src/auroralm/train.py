"""
Deterministic language-model training for AuroraLM's PILOT stage.

Supports two contract-checked training modes:

* ``dense_neutral_state`` (default): trains on clean ``documents.jsonl``
  records only with ``aurora_state=None``.
* ``state_conditioned_mix``: gated on a passing two-gate readiness report from
  ``auroralm.readiness_gate``, mixes general ``documents.jsonl`` blocks (80% by
  default) with calibrated ``stateful_turns.jsonl`` captures (20% by default),
  and evaluates validation log perplexity across ``no_state``,
  ``correct_state``, and ``shuffled_state`` ablations.

The trainer binds every run and checkpoint to:

* the complete model configuration and state-schema fingerprint;
* the frozen tokenizer artifact fingerprint;
* the dataset manifest, documents-file, and (when conditioned) stateful-turn
  and readiness-report hashes;
* the packed-data statistics and optimisation settings.

Example:

    python -m auroralm.train \
        --run-dir runs/pilot_dense_v1 \
        --device auto
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import random
import sys
import time
from array import array
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, overload

import torch
import torch.nn.functional as F

from auroralm.config import (
    ACTIVATION_CEILING,
    CONTROL_PILOT,
    CONTROL_SMALL,
    CONTROL_SMALL_8K,
    MOE_PILOT,
    MOE_SMALL,
    MOE_SMALL_8K,
    PILOT,
    REGULATOR_COUNT,
    REGULATOR_NAMES,
    SMALL,
    SMALL_8K,
    AuroraLMConfig,
)
from auroralm.dataset import (
    SYNTHETIC_ALIGNMENT_QUALITY,
    SYNTHETIC_ROLLOUT_SOURCE,
    SYNTHETIC_ROLLOUTS_FILENAME,
    DatasetError,
    _validate_regulators,
    clean_text,
)
from auroralm.experts import SparseMoEOutput
from auroralm.NN import AuroraLM
from auroralm.readiness_gate import (
    AUDIT_FORMAT_VERSION,
    ReadinessGateError,
    evaluate_state_material_gate,
)
from auroralm.state_schema import EMOTION_COUNT, STATE_SOURCE, AuroraState171
from auroralm.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    AuroraTokenizer,
)

TRAINER_FORMAT_VERSION = 1
CHECKPOINT_FORMAT_VERSION = 1
TRAINING_MODE = "dense_neutral_state"
STATE_CONDITIONED_MIX_MODE = "state_conditioned_mix"
SUPPORTED_TRAINING_MODES = (TRAINING_MODE, STATE_CONDITIONED_MIX_MODE)
DEFAULT_STATE_MIX_RATIO = 0.20
IGNORE_INDEX = -100
_MIX_RATIO_SCALE = 1_000_000

MODEL_CONFIG_PRESETS: dict[str, AuroraLMConfig] = {
    "pilot": PILOT,
    "control_pilot": CONTROL_PILOT,
    "moe_pilot": MOE_PILOT,
    "small": SMALL,
    "control_small": CONTROL_SMALL,
    "moe_small": MOE_SMALL,
    "small_8k": SMALL_8K,
    "control_small_8k": CONTROL_SMALL_8K,
    "moe_small_8k": MOE_SMALL_8K,
}

_UPCYCLE_SHARED_MODEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "schema_fingerprint",
    "vocab_size",
    "context_length",
    "hidden_size",
    "num_layers",
    "num_attention_heads",
    "num_kv_heads",
    "intermediate_size",
    "source_state_dim",
    "regulator_dim",
    "state_size",
    "state_hidden_dim",
    "state_dropout",
    "rms_norm_eps",
)

DEFAULT_DATASET_DIR = Path("data/aurora_smollm_v1")
DEFAULT_TOKENIZER_DIR = Path("artifacts/aurora_bpe_8192_v1")
DOCUMENTS_FILENAME = "documents.jsonl"
STATEFUL_TURNS_FILENAME = "stateful_turns.jsonl"
DATASET_MANIFEST_FILENAME = "manifest.json"
TOKENIZER_TRAINING_MANIFEST_FILENAME = "training_manifest.json"
LATEST_CHECKPOINT_FILENAME = "latest.json"
RUN_CONFIG_FILENAME = "run_config.json"
METRICS_FILENAME = "metrics.jsonl"


class TrainingError(RuntimeError):
    """Base error for unsafe or invalid training requests."""


class ContractError(TrainingError):
    """Raised when a dataset, tokenizer, run, or checkpoint contract drifts."""


@dataclass(frozen=True)
class TrainingSettings:
    max_steps: int
    batch_size: int
    gradient_accumulation: int
    max_lr: float
    min_lr: float
    warmup_steps: int
    weight_decay: float
    gradient_clip: float
    seed: int
    amp: str
    deterministic: bool
    max_train_documents: int | None
    max_validation_documents: int | None
    training_mode: str = TRAINING_MODE
    state_mix_ratio: float = 0.0
    distill_mix_ratio: float = 0.0
    state_conditioning_dropout: float = 0.0


@dataclass(frozen=True)
class TrainingContracts:
    training_mode: str
    tokenizer_fingerprint: str
    tokenizer_training_manifest_sha256: str
    dataset_manifest_sha256: str
    documents_sha256: str
    state_schema_version: str
    state_schema_fingerprint: str
    stateful_turns_sha256: str | None = None
    readiness_report_sha256: str | None = None
    activation_ceiling: float | None = None
    dense_ablation_receipt_sha256: str | None = None
    synthetic_rollouts_sha256: str | None = None


@dataclass(frozen=True)
class PackedDataStats:
    split: str
    documents: int
    tokens: int
    blocks: int
    context_length: int
    trailing_tokens_dropped: int


@dataclass(frozen=True)
class StatefulDataStats:
    split: str
    examples: int
    supervised_tokens: int
    distinct_state_vectors: int
    context_length: int
    truncated_examples: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"Could not read valid JSON from {path}.") from exc
    if not isinstance(value, dict):
        raise ContractError(f"Expected a JSON object in {path}.")
    return value


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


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


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _require_non_negative_finite(value: Any, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a non-negative finite float.")
    return float(value)


def validate_model_config(model_config: AuroraLMConfig) -> None:
    _require_non_negative_finite(
        model_config.aux_loss_weight,
        name="aux_loss_weight",
    )
    _require_non_negative_finite(
        model_config.router_z_loss_weight,
        name="router_z_loss_weight",
    )
    _require_non_negative_finite(
        model_config.state_prior_scale,
        name="state_prior_scale",
    )
    if isinstance(model_config.num_experts, bool) or model_config.num_experts < 0:
        raise ValueError("num_experts must be a non-negative integer.")
    if model_config.num_experts > 0:
        if (
            isinstance(model_config.top_k_experts, bool)
            or not 1 <= model_config.top_k_experts <= model_config.num_experts
        ):
            raise ValueError("top_k_experts must be between 1 and num_experts.")
        if (
            isinstance(model_config.expert_capacity_factor, bool)
            or not isinstance(model_config.expert_capacity_factor, (int, float))
            or not math.isfinite(float(model_config.expert_capacity_factor))
            or float(model_config.expert_capacity_factor) <= 0.0
        ):
            raise ValueError("expert_capacity_factor must be a positive finite float.")


def validate_settings(settings: TrainingSettings) -> None:
    if settings.max_steps < 1:
        raise ValueError("max_steps must be at least 1.")
    if settings.batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if settings.gradient_accumulation < 1:
        raise ValueError("gradient_accumulation must be at least 1.")
    if settings.max_lr <= 0.0 or settings.min_lr < 0.0:
        raise ValueError("Learning rates must be non-negative and max_lr > 0.")
    if settings.min_lr > settings.max_lr:
        raise ValueError("min_lr cannot exceed max_lr.")
    if settings.warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative.")
    if settings.weight_decay < 0.0:
        raise ValueError("weight_decay cannot be negative.")
    if settings.gradient_clip <= 0.0:
        raise ValueError("gradient_clip must be positive.")
    for name, value in (
        ("max_train_documents", settings.max_train_documents),
        ("max_validation_documents", settings.max_validation_documents),
    ):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be at least 1 when supplied.")
    if settings.training_mode not in SUPPORTED_TRAINING_MODES:
        raise ValueError(
            f"Unsupported training_mode {settings.training_mode!r}; "
            f"expected one of {SUPPORTED_TRAINING_MODES}."
        )
    if isinstance(settings.state_mix_ratio, bool) or not math.isfinite(
        float(settings.state_mix_ratio)
    ):
        raise ValueError("state_mix_ratio must be a finite float.")
    if isinstance(settings.distill_mix_ratio, bool) or not math.isfinite(
        float(settings.distill_mix_ratio)
    ):
        raise ValueError("distill_mix_ratio must be a finite float.")
    if isinstance(settings.state_conditioning_dropout, bool) or not math.isfinite(
        float(settings.state_conditioning_dropout)
    ):
        raise ValueError("state_conditioning_dropout must be a finite float.")
    if settings.training_mode == TRAINING_MODE:
        if settings.state_mix_ratio != 0.0:
            raise ValueError(
                "state_mix_ratio must be 0.0 when training_mode is dense_neutral_state."
            )
        if settings.distill_mix_ratio != 0.0:
            raise ValueError(
                "distill_mix_ratio must be 0.0 when training_mode is "
                "dense_neutral_state."
            )
        if settings.state_conditioning_dropout != 0.0:
            raise ValueError(
                "state_conditioning_dropout must be 0.0 when training_mode is "
                "dense_neutral_state."
            )
    else:
        if not 0.0 < settings.state_mix_ratio <= 1.0:
            raise ValueError(
                "state_mix_ratio must be in (0.0, 1.0] when training_mode is "
                "state_conditioned_mix."
            )
        if not 0.0 <= settings.distill_mix_ratio < 1.0:
            raise ValueError(
                "distill_mix_ratio must be in [0.0, 1.0) when training_mode is "
                "state_conditioned_mix."
            )
        if settings.state_mix_ratio + settings.distill_mix_ratio > 1.0 + 1e-12:
            raise ValueError("state_mix_ratio + distill_mix_ratio cannot exceed 1.0.")
        if not 0.0 <= settings.state_conditioning_dropout < 1.0:
            raise ValueError(
                "state_conditioning_dropout must be in [0.0, 1.0) when "
                "training_mode is state_conditioned_mix."
            )


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise TrainingError(
            "CUDA was requested, but torch.cuda.is_available() is false."
        )
    return torch.device(requested)


def _cuda_supports_native_bf16(device: torch.device) -> bool:
    """Return True only when the accelerator supports native hardware bfloat16."""
    if getattr(torch.version, "hip", None):
        return bool(torch.cuda.is_bf16_supported())
    if not torch.cuda.is_available():
        return False
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    major, _minor = torch.cuda.get_device_capability(device_index)
    if major < 8:
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def resolve_amp(requested: str, device: torch.device) -> str:
    if requested == "auto":
        if device.type != "cuda":
            return "none"
        return "bfloat16" if _cuda_supports_native_bf16(device) else "float16"
    if requested == "float16" and device.type != "cuda":
        raise TrainingError("float16 AMP is supported only on CUDA by this trainer.")
    if requested == "bfloat16" and device.type not in {"cpu", "cuda"}:
        raise TrainingError(f"bfloat16 AMP is not supported on {device.type}.")
    return requested


def set_reproducible_seed(seed: int, deterministic: bool) -> None:
    if deterministic:
        # CUDA >= 10.2 (including CUDA 12.x / 13.x) requires a deterministic
        # CuBLAS workspace configuration before GEMM kernels execute under
        # torch.use_deterministic_algorithms(True).
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)


def _validate_file_descriptor(
    path: Path,
    descriptor: Mapping[str, Any],
    *,
    label: str,
) -> str:
    if not path.is_file():
        raise ContractError(f"{label} is missing: {path}")
    expected_bytes = descriptor.get("bytes")
    expected_hash = descriptor.get("sha256")
    if not isinstance(expected_bytes, int) or not isinstance(expected_hash, str):
        raise ContractError(f"{label} manifest entry is incomplete.")
    actual_bytes = path.stat().st_size
    actual_hash = sha256_file(path)
    if actual_bytes != expected_bytes or actual_hash != expected_hash:
        raise ContractError(
            f"{label} does not match its manifest: expected "
            f"{expected_bytes} bytes/{expected_hash}, found "
            f"{actual_bytes} bytes/{actual_hash}."
        )
    return actual_hash


def validate_readiness_report(
    readiness_report_path: Path | None,
    *,
    dataset_dir: Path,
    expected_stateful_turns_sha256: str,
    allow_not_ready_gate1: bool = False,
) -> str:
    if readiness_report_path is None:
        raise ContractError(
            "state_conditioned_mix requires a passing readiness gate report "
            "(--readiness-report)."
        )
    report_path = Path(readiness_report_path)
    if not report_path.is_file():
        raise ContractError(f"Readiness gate report is missing: {report_path}")

    report = _read_json(report_path)
    if (
        report.get("format_version") != AUDIT_FORMAT_VERSION
        or report.get("test") != "pre_state_conditioning_two_gate_readiness"
    ):
        raise ContractError("Readiness gate report format or test identifier drifted.")

    gate_1 = report.get("gate_1")
    gate_2 = report.get("gate_2")
    decision = report.get("decision")
    if (
        not isinstance(gate_1, Mapping)
        or not isinstance(gate_2, Mapping)
        or not isinstance(decision, Mapping)
    ):
        raise ContractError("Readiness gate report is missing gate or decision blocks.")

    allowed_gate_1_statuses = (
        {"PASS", "NOT_READY"} if allow_not_ready_gate1 else {"PASS"}
    )
    gate_1_status = gate_1.get("status")
    if (
        gate_1.get("gate") != "base_model_readiness"
        or gate_1_status not in allowed_gate_1_statuses
    ):
        raise ContractError(f"Readiness Gate 1 is not PASS (status={gate_1_status!r}).")
    if (
        gate_2.get("gate") != "state_material_readiness"
        or gate_2.get("status") != "PASS"
    ):
        raise ContractError(
            f"Readiness Gate 2 is not PASS (status={gate_2.get('status')!r})."
        )
    if gate_1_status == "PASS":
        if (
            decision.get("status") != "PASS"
            or decision.get("state_conditioned_training_authorised") is not True
            or decision.get("state_ablation_authorised") is not True
        ):
            raise ContractError(
                "Readiness gate decision does not authorise state-conditioned training."
            )
    elif decision.get("status") != "BLOCKED":
        raise ContractError(
            "Readiness gate decision block is inconsistent with Gate 1 NOT_READY."
        )

    stateful_turns_info = gate_2.get("stateful_turns")
    if (
        not isinstance(stateful_turns_info, Mapping)
        or stateful_turns_info.get("manifest_descriptor_valid") is not True
        or stateful_turns_info.get("sha256") != expected_stateful_turns_sha256
    ):
        raise ContractError(
            "Readiness Gate 2 stateful_turns digest does not match dataset_dir."
        )

    calibration_info = gate_2.get("calibration")
    if (
        not isinstance(calibration_info, Mapping)
        or calibration_info.get("config_value_valid") is not True
        or calibration_info.get("manifest_valid") is not True
        or calibration_info.get("config_activation_ceiling") != ACTIVATION_CEILING
    ):
        raise ContractError(
            "Readiness Gate 2 calibration ceiling does not match ACTIVATION_CEILING."
        )

    manifest_path_raw = calibration_info.get("manifest_path")
    calibration_manifest_path = (
        Path(manifest_path_raw) if isinstance(manifest_path_raw, str) else None
    )
    try:
        live_gate_2 = evaluate_state_material_gate(
            dataset_dir=dataset_dir,
            calibration_manifest_path=calibration_manifest_path,
            activation_ceiling=ACTIVATION_CEILING,
        )
    except ReadinessGateError as exc:
        raise ContractError("Live Gate 2 verification failed.") from exc
    if (
        live_gate_2.get("status") != "PASS"
        or live_gate_2.get("stateful_turns", {}).get("sha256")
        != expected_stateful_turns_sha256
    ):
        raise ContractError(
            f"Live Gate 2 verification blocked training: {live_gate_2.get('reasons')}"
        )

    return sha256_file(report_path)


def _require_positive_finite_metric(value: Any, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ContractError(f"{name} must be a positive finite float.")
    return float(value)


def validate_dense_ablation_receipt(
    receipt_source: Path | None,
    *,
    expected_tokenizer_fingerprint: str,
    expected_documents_sha256: str,
    expected_stateful_turns_sha256: str,
    expected_schema_version: str,
    expected_schema_fingerprint: str,
) -> str:
    if receipt_source is None:
        raise ContractError(
            "state_prior_scale > 0.0 requires a verified dense ablation receipt "
            "(--dense-ablation-receipt)."
        )
    source_path = Path(receipt_source)
    if (
        source_path.is_file()
        and source_path.name == LATEST_CHECKPOINT_FILENAME
        and (source_path.parent / RUN_CONFIG_FILENAME).is_file()
    ):
        source_path = source_path.parent

    if source_path.is_dir():
        run_config_path = source_path / RUN_CONFIG_FILENAME
        latest_path = source_path / LATEST_CHECKPOINT_FILENAME
        run_config = _read_json(run_config_path)
        latest = _read_json(latest_path)
        checkpoint_name = latest.get("checkpoint")
        expected_ckpt_hash = latest.get("sha256")
        if (
            not isinstance(checkpoint_name, str)
            or Path(checkpoint_name).name != checkpoint_name
            or not isinstance(expected_ckpt_hash, str)
        ):
            raise ContractError(
                f"{latest_path} contains an invalid checkpoint pointer."
            )
        checkpoint_path = source_path / checkpoint_name
        if not checkpoint_path.is_file():
            raise ContractError(
                f"Dense ablation checkpoint is missing: {checkpoint_path}"
            )
        if sha256_file(checkpoint_path) != expected_ckpt_hash:
            raise ContractError(
                "Dense ablation checkpoint hash does not match latest.json."
            )
        source_model_config = run_config.get("model_config")
        source_contracts = run_config.get("contracts")
        val_log_ppl = latest.get("val_log_ppl")
        receipt_digest = hashlib.sha256(
            run_config_path.read_bytes() + b"\0" + latest_path.read_bytes()
        ).hexdigest()
    elif source_path.is_file():
        receipt = _read_json(source_path)
        source_model_config = receipt.get("model_config")
        source_contracts = receipt.get("contracts")
        val_log_ppl = receipt.get("val_log_ppl")
        receipt_digest = sha256_file(source_path)
    else:
        raise ContractError(f"Dense ablation receipt is missing: {source_path}")

    if not isinstance(source_model_config, Mapping):
        raise ContractError("Dense ablation receipt is missing model_config.")
    num_experts = source_model_config.get("num_experts")
    state_size = source_model_config.get("state_size")
    if (
        isinstance(num_experts, bool)
        or not isinstance(num_experts, int)
        or num_experts != 0
        or isinstance(state_size, bool)
        or not isinstance(state_size, int)
        or state_size < 1
    ):
        raise ContractError(
            "Dense ablation receipt must originate from a dense state-conditioned "
            "model (num_experts == 0, state_size > 0)."
        )

    if not isinstance(source_contracts, Mapping):
        raise ContractError("Dense ablation receipt is missing training contracts.")
    if (
        source_contracts.get("training_mode") != STATE_CONDITIONED_MIX_MODE
        or source_contracts.get("tokenizer_fingerprint")
        != expected_tokenizer_fingerprint
        or source_contracts.get("documents_sha256") != expected_documents_sha256
        or source_contracts.get("stateful_turns_sha256")
        != expected_stateful_turns_sha256
        or source_contracts.get("state_schema_version") != expected_schema_version
        or source_contracts.get("state_schema_fingerprint")
        != expected_schema_fingerprint
    ):
        raise ContractError(
            "Dense ablation receipt contracts do not match the current dataset, "
            "tokenizer, or state schema."
        )

    if not isinstance(val_log_ppl, Mapping):
        raise ContractError("Dense ablation receipt is missing val_log_ppl.")
    no_state = _require_positive_finite_metric(
        val_log_ppl.get("no_state"),
        name="val_log_ppl['no_state']",
    )
    correct_state = _require_positive_finite_metric(
        val_log_ppl.get("correct_state"),
        name="val_log_ppl['correct_state']",
    )
    shuffled_state = _require_positive_finite_metric(
        val_log_ppl.get("shuffled_state"),
        name="val_log_ppl['shuffled_state']",
    )
    if not (correct_state < no_state and correct_state < shuffled_state):
        raise ContractError(
            "Dense ablation receipt does not authorise state_prior_scale > 0.0: "
            f"correct_state ({correct_state:.6f}) must beat both no_state "
            f"({no_state:.6f}) and shuffled_state ({shuffled_state:.6f})."
        )
    return receipt_digest


def load_training_contracts(
    dataset_dir: Path,
    tokenizer_dir: Path,
    model_config: AuroraLMConfig,
    *,
    training_mode: str = TRAINING_MODE,
    readiness_report_path: Path | None = None,
    dense_ablation_receipt_path: Path | None = None,
    distill_mix_ratio: float = 0.0,
    allow_not_ready_gate1: bool = False,
) -> tuple[AuroraTokenizer, TrainingContracts]:
    validate_model_config(model_config)
    if training_mode not in SUPPORTED_TRAINING_MODES:
        raise ValueError(f"Unsupported training_mode {training_mode!r}.")
    if isinstance(distill_mix_ratio, bool) or not math.isfinite(
        float(distill_mix_ratio)
    ):
        raise ValueError("distill_mix_ratio must be a finite float.")
    if distill_mix_ratio < 0.0 or distill_mix_ratio >= 1.0:
        raise ValueError("distill_mix_ratio must be in [0.0, 1.0).")
    if training_mode == TRAINING_MODE and distill_mix_ratio > 0.0:
        raise ValueError(
            "distill_mix_ratio > 0.0 is supported only in state_conditioned_mix mode."
        )
    if model_config.state_prior_scale > 0.0:
        if model_config.num_experts < 1:
            raise ContractError(
                "state_prior_scale > 0.0 requires an MoE model (num_experts > 0)."
            )
        if model_config.state_size < 1:
            raise ContractError(
                "state_prior_scale > 0.0 requires state conditioning (state_size > 0)."
            )
        if training_mode != STATE_CONDITIONED_MIX_MODE:
            raise ContractError(
                "state_prior_scale > 0.0 requires state_conditioned_mix mode, "
                "a passing readiness report, and a verified dense ablation receipt."
            )
    if training_mode == TRAINING_MODE and readiness_report_path is not None:
        raise ValueError(
            "readiness_report_path is supported only in state_conditioned_mix mode."
        )
    if training_mode == TRAINING_MODE and allow_not_ready_gate1:
        raise ValueError(
            "allow_not_ready_gate1 is supported only in state_conditioned_mix mode."
        )
    if training_mode == TRAINING_MODE and dense_ablation_receipt_path is not None:
        raise ValueError(
            "dense_ablation_receipt_path is supported only in "
            "state_conditioned_mix mode."
        )

    dataset_dir = Path(dataset_dir)
    tokenizer_dir = Path(tokenizer_dir)
    dataset_manifest_path = dataset_dir / DATASET_MANIFEST_FILENAME
    documents_path = dataset_dir / DOCUMENTS_FILENAME
    tokenizer_manifest_path = tokenizer_dir / TOKENIZER_TRAINING_MANIFEST_FILENAME

    dataset_manifest = _read_json(dataset_manifest_path)
    outputs = dataset_manifest.get("outputs")
    if not isinstance(outputs, dict) or not isinstance(
        outputs.get(DOCUMENTS_FILENAME), dict
    ):
        raise ContractError(
            f"{dataset_manifest_path} does not describe {DOCUMENTS_FILENAME}."
        )
    documents_hash = _validate_file_descriptor(
        documents_path,
        outputs[DOCUMENTS_FILENAME],
        label="Documents file",
    )

    stateful_turns_hash: str | None = None
    readiness_report_hash: str | None = None
    activation_ceiling_contract: float | None = None
    synthetic_rollouts_hash: str | None = None
    if training_mode == STATE_CONDITIONED_MIX_MODE:
        stateful_descriptor = outputs.get(STATEFUL_TURNS_FILENAME)
        if not isinstance(stateful_descriptor, dict):
            raise ContractError(
                f"{dataset_manifest_path} does not describe {STATEFUL_TURNS_FILENAME}."
            )
        stateful_turns_hash = _validate_file_descriptor(
            dataset_dir / STATEFUL_TURNS_FILENAME,
            stateful_descriptor,
            label="Stateful turns file",
        )
        if distill_mix_ratio > 0.0:
            synthetic_descriptor = outputs.get(SYNTHETIC_ROLLOUTS_FILENAME)
            if not isinstance(synthetic_descriptor, dict):
                raise ContractError(
                    f"{dataset_manifest_path} does not describe "
                    f"{SYNTHETIC_ROLLOUTS_FILENAME}."
                )
            synthetic_rollouts_hash = _validate_file_descriptor(
                dataset_dir / SYNTHETIC_ROLLOUTS_FILENAME,
                synthetic_descriptor,
                label="Synthetic rollouts file",
            )
        if model_config.state_size > 0:
            if model_config.source_state_dim != EMOTION_COUNT:
                raise ContractError(
                    f"Model source_state_dim={model_config.source_state_dim} "
                    f"must equal {EMOTION_COUNT}."
                )
            if model_config.regulator_dim != REGULATOR_COUNT:
                raise ContractError(
                    f"Model regulator_dim={model_config.regulator_dim} "
                    f"must equal {REGULATOR_COUNT}."
                )
        readiness_report_hash = validate_readiness_report(
            readiness_report_path,
            dataset_dir=dataset_dir,
            expected_stateful_turns_sha256=stateful_turns_hash,
            allow_not_ready_gate1=allow_not_ready_gate1,
        )
        activation_ceiling_contract = ACTIVATION_CEILING

    tokenizer = AuroraTokenizer.load(tokenizer_dir)
    tokenizer.validate_config(model_config)

    tokenizer_manifest = _read_json(tokenizer_manifest_path)
    artifact = tokenizer_manifest.get("artifact")
    if not isinstance(artifact, dict):
        raise ContractError(
            f"{tokenizer_manifest_path} does not contain artifact provenance."
        )
    if artifact.get("fingerprint") != tokenizer.fingerprint:
        raise ContractError(
            "Tokenizer fingerprint does not match its training manifest."
        )

    tokenizer_json_descriptor = artifact.get("tokenizer_json")
    if not isinstance(tokenizer_json_descriptor, dict):
        raise ContractError("Tokenizer training manifest lacks tokenizer_json.")
    _validate_file_descriptor(
        tokenizer_dir / "tokenizer.json",
        tokenizer_json_descriptor,
        label="Tokenizer JSON",
    )

    schema_version = getattr(model_config, "schema_version", None)
    schema_fingerprint = getattr(model_config, "schema_fingerprint", None)
    if not isinstance(schema_version, str) or not schema_version:
        raise ContractError("Model config lacks a state schema version.")
    if not isinstance(schema_fingerprint, str) or not schema_fingerprint:
        raise ContractError("Model config lacks a state schema fingerprint.")

    dense_ablation_receipt_hash: str | None = None
    if model_config.state_prior_scale > 0.0 or dense_ablation_receipt_path is not None:
        assert stateful_turns_hash is not None
        dense_ablation_receipt_hash = validate_dense_ablation_receipt(
            dense_ablation_receipt_path,
            expected_tokenizer_fingerprint=tokenizer.fingerprint,
            expected_documents_sha256=documents_hash,
            expected_stateful_turns_sha256=stateful_turns_hash,
            expected_schema_version=schema_version,
            expected_schema_fingerprint=schema_fingerprint,
        )

    contracts = TrainingContracts(
        training_mode=training_mode,
        tokenizer_fingerprint=tokenizer.fingerprint,
        tokenizer_training_manifest_sha256=sha256_file(tokenizer_manifest_path),
        dataset_manifest_sha256=sha256_file(dataset_manifest_path),
        documents_sha256=documents_hash,
        state_schema_version=schema_version,
        state_schema_fingerprint=schema_fingerprint,
        stateful_turns_sha256=stateful_turns_hash,
        readiness_report_sha256=readiness_report_hash,
        activation_ceiling=activation_ceiling_contract,
        dense_ablation_receipt_sha256=dense_ablation_receipt_hash,
        synthetic_rollouts_sha256=synthetic_rollouts_hash,
    )
    return tokenizer, contracts


def iter_document_texts(
    documents_path: Path,
    split: str,
    *,
    max_documents: int | None = None,
) -> Iterator[str]:
    if split not in {"train", "validation"}:
        raise ValueError("split must be 'train' or 'validation'.")

    count = 0
    with Path(documents_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(
                    f"Invalid JSON in {documents_path}:{line_number}."
                ) from exc
            if not isinstance(record, dict):
                raise ContractError(
                    f"Non-object record in {documents_path}:{line_number}."
                )
            if record.get("split") != split:
                continue
            text = record.get("text")
            if not isinstance(text, str) or not text:
                raise ContractError(
                    f"Missing document text in {documents_path}:{line_number}."
                )
            count += 1
            yield text
            if max_documents is not None and count >= max_documents:
                return


class PackedTokenDataset(torch.utils.data.Dataset):
    """
    Fixed-length causal-LM blocks backed by compact 32-bit token storage.

    Adjacent blocks overlap by one token, so no next-token target is lost at a
    block boundary. Only the final incomplete tail of a split is dropped.
    """

    def __init__(
        self,
        token_ids: array,
        *,
        context_length: int,
        split: str,
        document_count: int,
    ):
        if context_length < 2:
            raise ValueError("context_length must be at least 2.")
        if token_ids.typecode != "I":
            raise TypeError("token_ids must use array('I') storage.")

        block_count = (len(token_ids) - 1) // context_length
        if block_count < 1:
            raise TrainingError(
                f"The {split} split does not contain enough tokens for one "
                f"{context_length}-token training block."
            )

        self._storage = token_ids
        self._tokens = torch.frombuffer(
            memoryview(self._storage),
            dtype=torch.int32,
        )
        self.context_length = context_length
        self.split = split
        self.document_count = document_count
        self.block_count = block_count
        self.trailing_tokens_dropped = len(token_ids) - (
            block_count * context_length + 1
        )

    @property
    def token_count(self) -> int:
        return len(self._storage)

    @property
    def stats(self) -> PackedDataStats:
        return PackedDataStats(
            split=self.split,
            documents=self.document_count,
            tokens=self.token_count,
            blocks=self.block_count,
            context_length=self.context_length,
            trailing_tokens_dropped=self.trailing_tokens_dropped,
        )

    def __len__(self) -> int:
        return self.block_count

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self.block_count
        if index < 0 or index >= self.block_count:
            raise IndexError(index)
        start = index * self.context_length
        chunk = self._tokens[start : start + self.context_length + 1]
        inputs = chunk[:-1].to(dtype=torch.long)
        labels = chunk[1:].to(dtype=torch.long)
        return inputs, labels


def build_packed_dataset(
    documents_path: Path,
    tokenizer: AuroraTokenizer,
    split: str,
    *,
    context_length: int,
    max_documents: int | None = None,
) -> PackedTokenDataset:
    token_ids = array("I")
    document_count = 0
    for text in iter_document_texts(
        documents_path,
        split,
        max_documents=max_documents,
    ):
        encoded = tokenizer.encode(text, add_special_tokens=True)
        if any(token_id < 0 or token_id > 0xFFFFFFFF for token_id in encoded):
            raise TrainingError("Tokenizer emitted an ID outside uint32 range.")
        token_ids.extend(encoded)
        document_count += 1

    if document_count == 0:
        raise TrainingError(f"The dataset contains no {split} documents.")
    return PackedTokenDataset(
        token_ids,
        context_length=context_length,
        split=split,
        document_count=document_count,
    )


def _encode_stateful_turn(
    tokenizer: AuroraTokenizer,
    input_text: str,
    output_text: str,
    *,
    context_length: int,
) -> tuple[list[int], list[int], bool]:
    if context_length < 2:
        raise ValueError("context_length must be at least 2.")
    prompt_ids = tokenizer.encode(f"{input_text}\n", add_special_tokens=False)
    output_ids = tokenizer.encode(output_text, add_special_tokens=False)
    if not prompt_ids or not output_ids:
        raise ContractError("Stateful turn tokenised to an empty prompt or output.")

    max_seq_tokens = context_length + 1
    max_output_tokens = max_seq_tokens - 2
    truncated = False
    if len(output_ids) + 1 <= max_output_tokens:
        target_seq = [*output_ids, EOS_TOKEN_ID]
    else:
        target_seq = [*output_ids[: max_output_tokens - 1], EOS_TOKEN_ID]
        truncated = True

    prompt_budget = max_seq_tokens - len(target_seq)
    if 1 + len(prompt_ids) <= prompt_budget:
        prompt_seq = [BOS_TOKEN_ID, *prompt_ids]
    else:
        prompt_seq = [BOS_TOKEN_ID, *prompt_ids[-(prompt_budget - 1) :]]
        truncated = True

    sequence = [*prompt_seq, *target_seq]
    inputs = list(sequence[:-1])
    labels = list(sequence[1:])
    prompt_mask_len = len(prompt_seq) - 1
    for idx in range(prompt_mask_len):
        labels[idx] = IGNORE_INDEX

    pad_count = context_length - len(inputs)
    if pad_count > 0:
        inputs.extend([PAD_TOKEN_ID] * pad_count)
        labels.extend([IGNORE_INDEX] * pad_count)
    return inputs, labels, truncated


class StatefulTurnDataset(torch.utils.data.Dataset):
    """
    Exact turn-captured ``aurora-state-171-effective/v4`` + 11 regulator turns.

    Prompt and padding targets are masked with ``IGNORE_INDEX`` (-100) so loss
    and ``val_log_ppl`` measure only Aurora's state-conditioned continuation.
    """

    def __init__(
        self,
        *,
        inputs: torch.Tensor,
        labels: torch.Tensor,
        aurora_states: torch.Tensor,
        regulators: torch.Tensor,
        state_keys: Sequence[str],
        split: str,
        context_length: int,
        truncated_examples: int,
    ):
        if inputs.ndim != 2 or labels.shape != inputs.shape:
            raise ValueError("inputs and labels must have matching [N, T] shape.")
        if inputs.shape[0] < 1:
            raise TrainingError(f"The {split} split contains no usable stateful turns.")
        if aurora_states.shape != (inputs.shape[0], EMOTION_COUNT):
            raise ValueError("aurora_states shape does not match [N, 171].")
        if regulators.shape != (inputs.shape[0], REGULATOR_COUNT):
            raise ValueError("regulators shape does not match [N, 11].")
        if len(state_keys) != inputs.shape[0]:
            raise ValueError("state_keys length must match example count.")

        self.inputs = inputs
        self.labels = labels
        self.aurora_states = aurora_states
        self.regulators = regulators
        self.state_keys = tuple(state_keys)
        self.split = split
        self.context_length = context_length
        self.truncated_examples = truncated_examples
        self.supervised_tokens = int((self.labels != IGNORE_INDEX).sum().item())
        if self.supervised_tokens < 1:
            raise TrainingError(
                f"The {split} stateful split contains zero supervised tokens."
            )

    @property
    def stats(self) -> StatefulDataStats:
        return StatefulDataStats(
            split=self.split,
            examples=int(self.inputs.shape[0]),
            supervised_tokens=self.supervised_tokens,
            distinct_state_vectors=len(set(self.state_keys)),
            context_length=self.context_length,
            truncated_examples=self.truncated_examples,
        )

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        count = len(self)
        if index < 0:
            index += count
        if index < 0 or index >= count:
            raise IndexError(index)
        return (
            self.inputs[index],
            self.labels[index],
            self.aurora_states[index],
            self.regulators[index],
        )


def build_stateful_dataset(
    stateful_turns_path: Path,
    tokenizer: AuroraTokenizer,
    split: str,
    *,
    context_length: int,
    activation_ceiling: float = ACTIVATION_CEILING,
) -> StatefulTurnDataset:
    if split not in {"train", "validation"}:
        raise ValueError("split must be 'train' or 'validation'.")

    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    state_rows: list[tuple[float, ...]] = []
    regulator_rows: list[list[float]] = []
    state_keys: list[str] = []
    truncated_count = 0

    with Path(stateful_turns_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            location = f"{stateful_turns_path}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"Invalid JSON in {location}.") from exc
            if not isinstance(record, dict):
                raise ContractError(f"Non-object record in {location}.")
            row_split = record.get("split")
            if row_split not in {"train", "validation"}:
                raise ContractError(f"Invalid split in {location}.")
            if record.get("alignment_quality") != "exact_turn_capture":
                raise ContractError(
                    f"{location} alignment_quality must be 'exact_turn_capture'."
                )

            state_record = record.get("aurora_state")
            if not isinstance(state_record, Mapping):
                raise ContractError(f"{location} is missing aurora_state.")
            try:
                state = AuroraState171.from_record(state_record)
                normalised_state = state.normalised_values(
                    activation_ceiling=activation_ceiling,
                    clip=False,
                )
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    f"{location} violates state or calibration contract: {exc}"
                ) from exc
            if state.source != STATE_SOURCE:
                raise ContractError(
                    f"{location} state source must be {STATE_SOURCE!r}."
                )
            if record.get("timestamp") != state.captured_at:
                raise ContractError(
                    f"{location} turn timestamp does not match state.captured_at."
                )

            try:
                validated_regs = _validate_regulators(
                    record.get("regulators"),
                    location=location,
                )
            except DatasetError as exc:
                raise ContractError(str(exc)) from exc

            input_text = clean_text(record.get("input_text"))
            if not input_text:
                raise ContractError(f"{location} has no usable input_text.")
            raw_output = record.get("output_text")
            if raw_output is not None and not isinstance(raw_output, str):
                raise ContractError(f"{location} output_text must be str or null.")
            output_text = clean_text(raw_output) if raw_output is not None else ""
            expressed = record.get("expressed")
            if not isinstance(expressed, bool) or expressed != bool(output_text):
                raise ContractError(f"{location} expressed/output_text mismatch.")

            if row_split != split or not expressed:
                continue

            encoded_in, encoded_lbl, was_truncated = _encode_stateful_turn(
                tokenizer,
                input_text,
                output_text,
                context_length=context_length,
            )
            if was_truncated:
                truncated_count += 1
            input_rows.append(encoded_in)
            label_rows.append(encoded_lbl)
            state_rows.append(normalised_state)
            regulator_rows.append([validated_regs[name] for name in REGULATOR_NAMES])
            state_keys.append(
                hashlib.sha256(
                    json.dumps(state.values, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
            )

    if not input_rows:
        raise TrainingError(
            f"The dataset contains no usable expressed {split} stateful turns."
        )
    if split == "validation" and len(set(state_keys)) < 2:
        raise ContractError(
            "Validation stateful split requires at least two distinct state "
            "vectors for shuffled_state ablation."
        )

    return StatefulTurnDataset(
        inputs=torch.tensor(input_rows, dtype=torch.long),
        labels=torch.tensor(label_rows, dtype=torch.long),
        aurora_states=torch.tensor(state_rows, dtype=torch.float32),
        regulators=torch.tensor(regulator_rows, dtype=torch.float32),
        state_keys=state_keys,
        split=split,
        context_length=context_length,
        truncated_examples=truncated_count,
    )


def build_synthetic_rollout_dataset(
    synthetic_rollouts_path: Path,
    tokenizer: AuroraTokenizer,
    *,
    context_length: int,
    activation_ceiling: float = ACTIVATION_CEILING,
) -> StatefulTurnDataset:
    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    state_rows: list[tuple[float, ...]] = []
    regulator_rows: list[list[float]] = []
    state_keys: list[str] = []
    truncated_count = 0

    with Path(synthetic_rollouts_path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            location = f"{synthetic_rollouts_path}:{line_number}"
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"Invalid JSON in {location}.") from exc
            if not isinstance(record, dict):
                raise ContractError(f"Non-object record in {location}.")
            row_split = record.get("split")
            if row_split not in {"train", "validation"}:
                raise ContractError(f"Invalid split in {location}.")
            if record.get("source") != SYNTHETIC_ROLLOUT_SOURCE:
                raise ContractError(
                    f"{location} source must be {SYNTHETIC_ROLLOUT_SOURCE!r}."
                )
            if record.get("alignment_quality") != SYNTHETIC_ALIGNMENT_QUALITY:
                raise ContractError(
                    f"{location} alignment_quality must be "
                    f"{SYNTHETIC_ALIGNMENT_QUALITY!r}."
                )

            state_record = record.get("aurora_state")
            if not isinstance(state_record, Mapping):
                raise ContractError(f"{location} is missing aurora_state.")
            try:
                state = AuroraState171.from_record(state_record)
                normalised_state = state.normalised_values(
                    activation_ceiling=activation_ceiling,
                    clip=False,
                )
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    f"{location} violates state or calibration contract: {exc}"
                ) from exc
            if state.source != SYNTHETIC_ROLLOUT_SOURCE:
                raise ContractError(
                    f"{location} state source must be {SYNTHETIC_ROLLOUT_SOURCE!r}."
                )

            try:
                validated_regs = _validate_regulators(
                    record.get("regulators"),
                    location=location,
                )
            except DatasetError as exc:
                raise ContractError(str(exc)) from exc

            input_text = clean_text(record.get("input_text"))
            raw_output = record.get("output_text")
            output_text = clean_text(raw_output) if isinstance(raw_output, str) else ""
            if not input_text or not output_text or record.get("expressed") is not True:
                raise ContractError(
                    f"{location} synthetic rollout requires expressed input/output text."
                )

            if row_split != "train":
                continue

            encoded_in, encoded_lbl, was_truncated = _encode_stateful_turn(
                tokenizer,
                input_text,
                output_text,
                context_length=context_length,
            )
            if was_truncated:
                truncated_count += 1
            input_rows.append(encoded_in)
            label_rows.append(encoded_lbl)
            state_rows.append(normalised_state)
            regulator_rows.append([validated_regs[name] for name in REGULATOR_NAMES])
            state_keys.append(
                hashlib.sha256(
                    json.dumps(state.values, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
            )

    if not input_rows:
        raise TrainingError("The dataset contains no usable train synthetic rollouts.")

    return StatefulTurnDataset(
        inputs=torch.tensor(input_rows, dtype=torch.long),
        labels=torch.tensor(label_rows, dtype=torch.long),
        aurora_states=torch.tensor(state_rows, dtype=torch.float32),
        regulators=torch.tensor(regulator_rows, dtype=torch.float32),
        state_keys=state_keys,
        split="train",
        context_length=context_length,
        truncated_examples=truncated_count,
    )


def is_stateful_microstep(micro_step: int, state_mix_ratio: float) -> bool:
    if micro_step < 0:
        raise ValueError("micro_step must be non-negative.")
    if state_mix_ratio <= 0.0:
        return False
    numerator = max(
        1,
        min(_MIX_RATIO_SCALE, int(round(state_mix_ratio * _MIX_RATIO_SCALE))),
    )
    return ((micro_step + 1) * numerator) // _MIX_RATIO_SCALE > (
        micro_step * numerator
    ) // _MIX_RATIO_SCALE


def select_microstep_source(
    micro_step: int,
    state_mix_ratio: float,
    distill_mix_ratio: float = 0.0,
) -> Literal["general", "stateful", "synthetic"]:
    if micro_step < 0:
        raise ValueError("micro_step must be non-negative.")
    if distill_mix_ratio <= 0.0:
        return (
            "stateful"
            if is_stateful_microstep(micro_step, state_mix_ratio)
            else "general"
        )
    state_num = max(
        1,
        min(_MIX_RATIO_SCALE, int(round(state_mix_ratio * _MIX_RATIO_SCALE))),
    )
    distill_num = max(
        1,
        min(
            _MIX_RATIO_SCALE - state_num,
            int(round(distill_mix_ratio * _MIX_RATIO_SCALE)),
        ),
    )
    combined_num = state_num + distill_num
    is_conditioned = ((micro_step + 1) * combined_num) // _MIX_RATIO_SCALE > (
        micro_step * combined_num
    ) // _MIX_RATIO_SCALE
    if not is_conditioned:
        return "general"
    conditioned_index = (micro_step * combined_num) // _MIX_RATIO_SCALE
    is_genuine = ((conditioned_index + 1) * state_num) // combined_num > (
        conditioned_index * state_num
    ) // combined_num
    return "stateful" if is_genuine else "synthetic"


def should_drop_state_conditioning(
    micro_step: int,
    dropout_prob: float,
    *,
    seed: int,
) -> bool:
    if isinstance(micro_step, bool) or micro_step < 0:
        raise ValueError("micro_step must be a non-negative integer.")
    if (
        isinstance(dropout_prob, bool)
        or not math.isfinite(float(dropout_prob))
        or not 0.0 <= float(dropout_prob) < 1.0
    ):
        raise ValueError("dropout_prob must be in [0.0, 1.0).")
    if dropout_prob == 0.0:
        return False
    payload = f"state-conditioning-dropout\0{seed}\0{micro_step}".encode()
    bucket = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return (bucket / float(2**64)) < float(dropout_prob)


def build_shuffled_state_indices(
    state_keys: Sequence[str],
    *,
    seed: int,
) -> list[int]:
    count = len(state_keys)
    if count < 2:
        raise ContractError("At least two validation stateful turns are required.")
    groups: dict[str, list[int]] = {}
    for idx, key in enumerate(state_keys):
        groups.setdefault(key, []).append(idx)
    if len(groups) < 2:
        raise ContractError(
            "At least two distinct state vectors are required to shuffle states."
        )

    rng = random.Random(seed)
    group_keys = list(groups)
    rng.shuffle(group_keys)
    ordered_indices: list[int] = []
    for key in group_keys:
        members = list(groups[key])
        rng.shuffle(members)
        ordered_indices.extend(members)

    shift = count // 2
    permuted = [0] * count
    for position, original_index in enumerate(ordered_indices):
        permuted[original_index] = ordered_indices[(position + shift) % count]
    return permuted


class DeterministicBatchSampler:
    """Epoch-style shuffled batches with checkpointable exact sampler state."""

    def __init__(self, dataset_size: int, batch_size: int, seed: int):
        if dataset_size < 1:
            raise ValueError("dataset_size must be positive.")
        if batch_size < 1 or batch_size > dataset_size:
            raise ValueError("batch_size must be between 1 and the number of blocks.")
        self.dataset_size = dataset_size
        self.batch_size = batch_size
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.epoch = 0
        self.cursor = 0
        self.order = torch.randperm(
            self.dataset_size,
            generator=self.generator,
        )

    def next_indices(self) -> torch.Tensor:
        if self.cursor + self.batch_size > self.dataset_size:
            self.epoch += 1
            self.cursor = 0
            self.order = torch.randperm(
                self.dataset_size,
                generator=self.generator,
            )
        indices = self.order[self.cursor : self.cursor + self.batch_size]
        self.cursor += self.batch_size
        return indices

    def state_dict(self) -> dict[str, Any]:
        return {
            "dataset_size": self.dataset_size,
            "batch_size": self.batch_size,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": self.order.clone(),
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if state.get("dataset_size") != self.dataset_size:
            raise ContractError("Checkpoint sampler dataset size has drifted.")
        if state.get("batch_size") != self.batch_size:
            raise ContractError("Checkpoint sampler batch size has drifted.")
        order = state.get("order")
        generator_state = state.get("generator_state")
        cursor = state.get("cursor")
        epoch = state.get("epoch")
        if (
            not isinstance(order, torch.Tensor)
            or order.numel() != self.dataset_size
            or not isinstance(generator_state, torch.Tensor)
            or not isinstance(cursor, int)
            or not 0 <= cursor <= self.dataset_size
            or not isinstance(epoch, int)
            or epoch < 0
        ):
            raise ContractError("Checkpoint sampler state is invalid.")
        self.order = order.to(device="cpu", dtype=torch.long)
        self.cursor = cursor
        self.epoch = epoch
        self.generator.set_state(generator_state.to(device="cpu"))


def _stack_batch(
    dataset: PackedTokenDataset,
    indices: Sequence[int] | torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [dataset[int(index)] for index in indices]
    inputs = torch.stack([row[0] for row in rows]).to(
        device=device,
        non_blocking=device.type == "cuda",
    )
    labels = torch.stack([row[1] for row in rows]).to(
        device=device,
        non_blocking=device.type == "cuda",
    )
    return inputs, labels


def _stack_stateful_batch(
    dataset: StatefulTurnDataset,
    indices: Sequence[int] | torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    index_tensor = torch.as_tensor(list(indices), dtype=torch.long)
    non_blocking = device.type == "cuda"
    return (
        dataset.inputs[index_tensor].to(device=device, non_blocking=non_blocking),
        dataset.labels[index_tensor].to(device=device, non_blocking=non_blocking),
        dataset.aurora_states[index_tensor].to(
            device=device, non_blocking=non_blocking
        ),
        dataset.regulators[index_tensor].to(device=device, non_blocking=non_blocking),
    )


@overload
def _forward_model(
    model: AuroraLM,
    inputs: torch.Tensor,
    *,
    aurora_state: torch.Tensor | None = None,
    regulators: torch.Tensor | None = None,
    return_routing: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def _forward_model(
    model: AuroraLM,
    inputs: torch.Tensor,
    *,
    aurora_state: torch.Tensor | None = None,
    regulators: torch.Tensor | None = None,
    return_routing: Literal[True],
) -> tuple[torch.Tensor, tuple[SparseMoEOutput, ...]]: ...


def _forward_model(
    model: AuroraLM,
    inputs: torch.Tensor,
    *,
    aurora_state: torch.Tensor | None = None,
    regulators: torch.Tensor | None = None,
    return_routing: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, tuple[SparseMoEOutput, ...]]:
    resolved_state = (
        aurora_state
        if model.state_encoder is not None and aurora_state is not None
        else None
    )
    resolved_regs = regulators if resolved_state is not None else None
    if return_routing:
        return model(
            inputs,
            aurora_state=resolved_state,
            regulators=resolved_regs,
            return_routing=True,
        )
    return model(
        inputs,
        aurora_state=resolved_state,
        regulators=resolved_regs,
    )


def compute_moe_auxiliary_losses(
    routing_outputs: Sequence[SparseMoEOutput],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not routing_outputs:
        raise TrainingError("MoE forward pass returned no routing telemetry.")
    mean_balance_loss = torch.stack(
        [layer_out.router.load_balancing_loss for layer_out in routing_outputs]
    ).mean()
    mean_z_loss = torch.stack(
        [layer_out.router.router_z_loss for layer_out in routing_outputs]
    ).mean()
    return mean_balance_loss, mean_z_loss


class _MoERoutingAccumulator:
    """Accumulates token-weighted router entropy and dispatched expert loads."""

    def __init__(self, *, num_layers: int, num_experts: int) -> None:
        if num_layers < 1 or num_experts < 1:
            raise ValueError("num_layers and num_experts must be positive.")
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.total_weight = 0
        self.entropy_sums = [0.0] * num_layers
        self.expert_counts = torch.zeros(
            (num_layers, num_experts),
            dtype=torch.long,
        )

    def update(
        self,
        routing_outputs: Sequence[SparseMoEOutput],
        *,
        weight: int,
    ) -> None:
        if weight < 1:
            raise ValueError("weight must be positive.")
        if len(routing_outputs) != self.num_layers:
            raise TrainingError(
                f"Expected {self.num_layers} MoE routing outputs, "
                f"got {len(routing_outputs)}."
            )
        self.total_weight += weight
        for layer_idx, output in enumerate(routing_outputs):
            self.entropy_sums[layer_idx] += (
                float(output.router.entropy.detach().item()) * weight
            )
            self.expert_counts[layer_idx] += output.dispatch.expert_counts.detach().to(
                device="cpu",
                dtype=torch.long,
            )

    def summary(self) -> dict[str, float]:
        if self.total_weight < 1:
            raise TrainingError("MoE routing accumulator recorded zero tokens.")
        layer_entropies = [
            total / float(self.total_weight) for total in self.entropy_sums
        ]
        mean_entropy = sum(layer_entropies) / float(self.num_layers)
        min_entropy = min(layer_entropies)

        min_ratio = float("inf")
        max_ratio = 0.0
        mean_share = 1.0 / float(self.num_experts)
        layer_cvs: list[float] = []
        for layer_idx in range(self.num_layers):
            counts = self.expert_counts[layer_idx].tolist()
            layer_total = sum(counts)
            if layer_total < 1:
                raise TrainingError("MoE layer dispatched zero assignments.")
            ratios = [float(count) / float(layer_total) for count in counts]
            min_ratio = min(min_ratio, min(ratios))
            max_ratio = max(max_ratio, max(ratios))
            variance = sum((ratio - mean_share) ** 2 for ratio in ratios) / float(
                self.num_experts
            )
            layer_cvs.append(math.sqrt(variance) / mean_share)

        return {
            "mean_router_entropy": mean_entropy,
            "min_layer_router_entropy": min_entropy,
            "expert_load_min_ratio": min_ratio,
            "expert_load_max_ratio": max_ratio,
            "expert_load_cv": sum(layer_cvs) / float(self.num_layers),
        }


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError("Expected logits [B,T,V] and labels [B,T].")
    if logits.shape[:2] != labels.shape:
        raise ValueError("Logit and label batch/sequence dimensions differ.")
    if int((labels != IGNORE_INDEX).sum().item()) == 0:
        raise TrainingError("Batch contains zero non-ignored target tokens.")
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )


def learning_rate_for_step(
    step_index: int,
    *,
    max_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    if step_index < 0 or step_index >= max_steps:
        raise ValueError("step_index must be inside the training schedule.")
    if warmup_steps > 0 and step_index < warmup_steps:
        return max_lr * float(step_index + 1) / float(warmup_steps)
    decay_steps = max_steps - warmup_steps
    if decay_steps <= 1:
        return min_lr if step_index == max_steps - 1 else max_lr
    progress = (step_index - warmup_steps) / float(decay_steps - 1)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def _autocast_context(device: torch.device, amp: str):
    if amp == "none":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if amp == "bfloat16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _create_grad_scaler(amp: str):
    enabled = amp == "float16"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


@torch.no_grad()
def evaluate(
    model: AuroraLM,
    dataset: PackedTokenDataset,
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    amp: str,
) -> float:
    if max_batches < 1:
        raise ValueError("max_batches must be at least 1.")
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch_index, start in enumerate(range(0, len(dataset), batch_size)):
        if batch_index >= max_batches:
            break
        end = min(start + batch_size, len(dataset))
        inputs, labels = _stack_batch(dataset, range(start, end), device)
        with _autocast_context(device, amp):
            logits = model(inputs, aurora_state=None)
            loss = causal_lm_loss(logits, labels)
        token_count = int((labels != IGNORE_INDEX).sum().item())
        total_loss += float(loss.item()) * token_count
        total_tokens += token_count
    if was_training:
        model.train()
    if total_tokens == 0:
        raise TrainingError("Validation did not evaluate any tokens.")
    return total_loss / total_tokens


@torch.no_grad()
def evaluate_state_ablations(
    model: AuroraLM,
    dataset: StatefulTurnDataset,
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    amp: str,
    permutation_seed: int,
) -> dict[str, float]:
    if batch_size < 1 or max_batches < 1:
        raise ValueError("batch_size and max_batches must be at least 1.")
    evaluated_count = min(len(dataset), batch_size * max_batches)
    shuffled_map = build_shuffled_state_indices(
        dataset.state_keys[:evaluated_count],
        seed=permutation_seed,
    )

    was_training = model.training
    model.eval()
    totals = {"no_state": 0.0, "correct_state": 0.0, "shuffled_state": 0.0}
    total_tokens = 0
    non_blocking = device.type == "cuda"

    for start in range(0, evaluated_count, batch_size):
        end = min(start + batch_size, evaluated_count)
        batch_indices = list(range(start, end))
        shuffled_indices = [shuffled_map[idx] for idx in batch_indices]

        inputs, labels, states, regs = _stack_stateful_batch(
            dataset,
            batch_indices,
            device,
        )
        shuffled_idx_tensor = torch.tensor(shuffled_indices, dtype=torch.long)
        shuffled_states = dataset.aurora_states[shuffled_idx_tensor].to(
            device=device,
            non_blocking=non_blocking,
        )
        shuffled_regs = dataset.regulators[shuffled_idx_tensor].to(
            device=device,
            non_blocking=non_blocking,
        )

        token_count = int((labels != IGNORE_INDEX).sum().item())
        with _autocast_context(device, amp):
            no_state_logits = _forward_model(
                model,
                inputs,
                aurora_state=None,
                regulators=None,
            )
            correct_logits = _forward_model(
                model,
                inputs,
                aurora_state=states,
                regulators=regs,
            )
            shuffled_logits = _forward_model(
                model,
                inputs,
                aurora_state=shuffled_states,
                regulators=shuffled_regs,
            )
            totals["no_state"] += (
                float(causal_lm_loss(no_state_logits, labels).item()) * token_count
            )
            totals["correct_state"] += (
                float(causal_lm_loss(correct_logits, labels).item()) * token_count
            )
            totals["shuffled_state"] += (
                float(causal_lm_loss(shuffled_logits, labels).item()) * token_count
            )
        total_tokens += token_count

    if was_training:
        model.train()
    if total_tokens == 0:
        raise TrainingError("State ablation evaluation did not score any tokens.")
    return {name: total / total_tokens for name, total in totals.items()}


@torch.no_grad()
def evaluate_moe_routing(
    model: AuroraLM,
    dataset: PackedTokenDataset | StatefulTurnDataset,
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    amp: str,
) -> dict[str, float]:
    if model.config.num_experts < 1:
        raise ValueError("evaluate_moe_routing requires model.config.num_experts > 0.")
    if batch_size < 1 or max_batches < 1:
        raise ValueError("batch_size and max_batches must be at least 1.")

    was_training = model.training
    model.eval()
    accumulator = _MoERoutingAccumulator(
        num_layers=model.config.num_layers,
        num_experts=model.config.num_experts,
    )
    for batch_index, start in enumerate(range(0, len(dataset), batch_size)):
        if batch_index >= max_batches:
            break
        end = min(start + batch_size, len(dataset))
        if isinstance(dataset, StatefulTurnDataset):
            inputs, _, states, regs = _stack_stateful_batch(
                dataset,
                range(start, end),
                device,
            )
            with _autocast_context(device, amp):
                _, routing_outputs = _forward_model(
                    model,
                    inputs,
                    aurora_state=states,
                    regulators=regs,
                    return_routing=True,
                )
        else:
            inputs, _ = _stack_batch(dataset, range(start, end), device)
            with _autocast_context(device, amp):
                _, routing_outputs = _forward_model(
                    model,
                    inputs,
                    aurora_state=None,
                    regulators=None,
                    return_routing=True,
                )
        accumulator.update(routing_outputs, weight=int(inputs.numel()))

    if was_training:
        model.train()
    return accumulator.summary()


def _capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: Mapping[str, Any]) -> None:
    python_state = state.get("python")
    torch_cpu_state = state.get("torch_cpu")
    if python_state is None or not isinstance(torch_cpu_state, torch.Tensor):
        raise ContractError("Checkpoint RNG state is incomplete.")
    random.setstate(python_state)
    torch.set_rng_state(torch_cpu_state.to(device="cpu", dtype=torch.uint8))
    cuda_state = state.get("torch_cuda")
    if cuda_state is not None and torch.cuda.is_available():
        if not isinstance(cuda_state, Sequence) or not all(
            isinstance(item, torch.Tensor) for item in cuda_state
        ):
            raise ContractError("Checkpoint CUDA RNG state is invalid.")
        # load_checkpoint(..., map_location=device) moves checkpoint tensors
        # onto the target CUDA device, whereas torch.cuda.set_rng_state_all
        # requires CPU ByteTensors.
        cpu_cuda_states = [
            item.to(device="cpu", dtype=torch.uint8) for item in cuda_state
        ]
        torch.cuda.set_rng_state_all(cpu_cuda_states)


def _runtime_contract() -> dict[str, str]:
    return {
        "python_major_minor": (f"{sys.version_info.major}.{sys.version_info.minor}"),
        "torch": torch.__version__.split("+", 1)[0],
        "tokenizers": importlib.metadata.version("tokenizers"),
    }


def _contract_payload(
    *,
    model_config: AuroraLMConfig,
    settings: TrainingSettings,
    contracts: TrainingContracts,
    train_stats: PackedDataStats,
    validation_stats: PackedDataStats,
    initialization: Mapping[str, Any],
    stateful_train_stats: StatefulDataStats | None = None,
    stateful_validation_stats: StatefulDataStats | None = None,
    distill_train_stats: StatefulDataStats | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trainer_format_version": TRAINER_FORMAT_VERSION,
        "runtime_contract": _runtime_contract(),
        "model_config": asdict(model_config),
        "settings": asdict(settings),
        "contracts": asdict(contracts),
        "initialization": dict(initialization),
        "packed_data": {
            "train": asdict(train_stats),
            "validation": asdict(validation_stats),
        },
    }
    if stateful_train_stats is not None and stateful_validation_stats is not None:
        payload["stateful_data"] = {
            "train": asdict(stateful_train_stats),
            "validation": asdict(stateful_validation_stats),
        }
    if distill_train_stats is not None:
        payload["synthetic_rollouts_data"] = {
            "train": asdict(distill_train_stats),
        }
    return payload


def _require_exact_contract(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    label: str,
) -> None:
    if dict(actual) != dict(expected):
        raise ContractError(
            f"{label} contract does not match the current training request."
        )


def save_checkpoint(
    *,
    run_dir: Path,
    completed_steps: int,
    model: AuroraLM,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    sampler: DeterministicBatchSampler,
    stateful_sampler: DeterministicBatchSampler | None = None,
    distill_sampler: DeterministicBatchSampler | None = None,
    contract: Mapping[str, Any],
    last_metrics: Mapping[str, Any],
) -> Path:
    checkpoint_path = run_dir / f"step_{completed_steps:08d}.pt"
    payload: dict[str, Any] = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "completed_steps": completed_steps,
        "contract": dict(contract),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "sampler_state": sampler.state_dict(),
        "rng_state": _capture_rng_state(),
        "last_metrics": dict(last_metrics),
    }
    if stateful_sampler is not None:
        payload["stateful_sampler_state"] = stateful_sampler.state_dict()
    if distill_sampler is not None:
        payload["distill_sampler_state"] = distill_sampler.state_dict()
    _atomic_torch_save(checkpoint_path, payload)
    latest: dict[str, Any] = {
        "checkpoint": checkpoint_path.name,
        "completed_steps": completed_steps,
        "sha256": sha256_file(checkpoint_path),
    }
    if "val_log_ppl" in last_metrics:
        latest["val_log_ppl"] = dict(last_metrics["val_log_ppl"])
    if "val_routing" in last_metrics:
        latest["val_routing"] = dict(last_metrics["val_routing"])
    _atomic_write_bytes(
        run_dir / LATEST_CHECKPOINT_FILENAME,
        _json_bytes(latest),
    )
    return checkpoint_path


def resolve_resume_path(run_dir: Path, resume: str) -> Path:
    if resume != "latest":
        return Path(resume)
    latest_path = run_dir / LATEST_CHECKPOINT_FILENAME
    latest = _read_json(latest_path)
    name = latest.get("checkpoint")
    expected_hash = latest.get("sha256")
    if not isinstance(name, str) or Path(name).name != name:
        raise ContractError(f"{latest_path} contains an invalid checkpoint name.")
    checkpoint_path = run_dir / name
    if not checkpoint_path.is_file():
        raise ContractError(f"Latest checkpoint is missing: {checkpoint_path}")
    if (
        not isinstance(expected_hash, str)
        or sha256_file(checkpoint_path) != expected_hash
    ):
        raise ContractError("Latest checkpoint hash does not match latest.json.")
    return checkpoint_path


def resolve_initial_checkpoint(source: Path) -> tuple[Path, str]:
    source = Path(source)
    if source.is_dir():
        latest_path = source / LATEST_CHECKPOINT_FILENAME
        latest = _read_json(latest_path)
        name = latest.get("checkpoint")
        expected_hash = latest.get("sha256")
        if (
            not isinstance(name, str)
            or Path(name).name != name
            or not isinstance(expected_hash, str)
        ):
            raise ContractError(
                f"{latest_path} contains an invalid checkpoint pointer."
            )
        checkpoint_path = source / name
        if not checkpoint_path.is_file():
            raise ContractError(f"Initial checkpoint is missing: {checkpoint_path}")
        actual_hash = sha256_file(checkpoint_path)
        if actual_hash != expected_hash:
            raise ContractError("Initial checkpoint hash does not match latest.json.")
        return checkpoint_path, actual_hash
    if not source.is_file():
        raise ContractError(f"Initial checkpoint does not exist: {source}")
    return source, sha256_file(source)


def _contracts_compatible_for_init(
    source_contracts: Mapping[str, Any],
    target_contracts: TrainingContracts,
) -> bool:
    target_dict = asdict(target_contracts)
    if dict(source_contracts) == target_dict:
        return True
    if target_contracts.training_mode == STATE_CONDITIONED_MIX_MODE and (
        source_contracts.get("training_mode")
        in {TRAINING_MODE, STATE_CONDITIONED_MIX_MODE}
    ):
        shared_keys = (
            "tokenizer_fingerprint",
            "tokenizer_training_manifest_sha256",
            "documents_sha256",
            "state_schema_version",
            "state_schema_fingerprint",
        )
        if not all(
            source_contracts.get(key) == target_dict[key] for key in shared_keys
        ):
            return False
        if source_contracts.get("training_mode") == STATE_CONDITIONED_MIX_MODE:
            return (
                source_contracts.get("stateful_turns_sha256")
                == target_contracts.stateful_turns_sha256
            )
        return True
    return False


def inspect_initial_checkpoint(
    source: Path,
    *,
    model_config: AuroraLMConfig,
    contracts: TrainingContracts,
    device: torch.device,
    upcycle_dense_to_moe: bool = False,
) -> tuple[dict[str, Any], Mapping[str, torch.Tensor]]:
    checkpoint_path, checkpoint_hash = resolve_initial_checkpoint(source)
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ContractError(
            f"Could not load initial checkpoint {checkpoint_path}."
        ) from exc
    if not isinstance(checkpoint, dict):
        raise ContractError("Initial checkpoint payload is not a dictionary.")
    if checkpoint.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ContractError("Unsupported initial checkpoint format version.")
    source_contract = checkpoint.get("contract")
    if not isinstance(source_contract, dict):
        raise ContractError("Initial checkpoint contract is missing.")
    if upcycle_dense_to_moe:
        if isinstance(model_config.num_experts, bool) or model_config.num_experts < 1:
            raise ContractError(
                "--upcycle-dense-to-moe requires an MoE target model (num_experts > 0)."
            )
        source_model_config = source_contract.get("model_config")
        if not isinstance(source_model_config, Mapping):
            raise ContractError("Initial checkpoint model configuration is missing.")
        source_num_experts = source_model_config.get("num_experts")
        if (
            isinstance(source_num_experts, bool)
            or not isinstance(source_num_experts, int)
            or source_num_experts != 0
        ):
            raise ContractError(
                "--upcycle-dense-to-moe requires a dense source checkpoint "
                "(num_experts == 0)."
            )
        target_model_dict = asdict(model_config)
        mismatched_keys = [
            key
            for key in _UPCYCLE_SHARED_MODEL_KEYS
            if source_model_config.get(key) != target_model_dict[key]
        ]
        if mismatched_keys:
            raise ContractError(
                "Initial checkpoint backbone/state configuration does not match "
                f"target MoE model ({', '.join(mismatched_keys)})."
            )
    elif source_contract.get("model_config") != asdict(model_config):
        raise ContractError("Initial checkpoint model configuration has drifted.")
    source_training_contracts = source_contract.get("contracts")
    if not isinstance(
        source_training_contracts, Mapping
    ) or not _contracts_compatible_for_init(
        source_training_contracts,
        contracts,
    ):
        raise ContractError(
            "Initial checkpoint data/tokenizer/schema contracts have drifted."
        )
    if source_contract.get("runtime_contract") != _runtime_contract():
        raise ContractError("Initial checkpoint runtime contract has drifted.")

    completed_steps = checkpoint.get("completed_steps")
    model_state = checkpoint.get("model_state")
    if (
        not isinstance(completed_steps, int)
        or completed_steps < 0
        or not isinstance(model_state, dict)
    ):
        raise ContractError("Initial checkpoint model state is incomplete.")
    if upcycle_dense_to_moe:
        descriptor: dict[str, Any] = {
            "kind": "dense_to_moe_upcycle",
            "source_file": checkpoint_path.name,
            "source_sha256": checkpoint_hash,
            "source_completed_steps": completed_steps,
            "target_num_experts": model_config.num_experts,
        }
    else:
        descriptor = {
            "kind": "checkpoint",
            "source_file": checkpoint_path.name,
            "source_sha256": checkpoint_hash,
            "source_completed_steps": completed_steps,
        }
    return descriptor, model_state


def load_checkpoint(
    checkpoint_path: Path,
    *,
    model: AuroraLM,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    sampler: DeterministicBatchSampler,
    stateful_sampler: DeterministicBatchSampler | None = None,
    distill_sampler: DeterministicBatchSampler | None = None,
    expected_contract: Mapping[str, Any],
    device: torch.device,
) -> tuple[int, dict[str, Any]]:
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ContractError(f"Could not load checkpoint {checkpoint_path}.") from exc
    if not isinstance(checkpoint, dict):
        raise ContractError("Checkpoint payload is not a dictionary.")
    if checkpoint.get("checkpoint_format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ContractError("Unsupported checkpoint format version.")
    contract = checkpoint.get("contract")
    if not isinstance(contract, dict):
        raise ContractError("Checkpoint contract is missing.")
    _require_exact_contract(
        expected_contract,
        contract,
        label="Checkpoint",
    )
    try:
        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        sampler.load_state_dict(checkpoint["sampler_state"])
        if stateful_sampler is not None:
            stateful_state = checkpoint.get("stateful_sampler_state")
            if not isinstance(stateful_state, Mapping):
                raise ContractError("Checkpoint stateful_sampler_state is missing.")
            stateful_sampler.load_state_dict(stateful_state)
        if distill_sampler is not None:
            distill_state = checkpoint.get("distill_sampler_state")
            if not isinstance(distill_state, Mapping):
                raise ContractError("Checkpoint distill_sampler_state is missing.")
            distill_sampler.load_state_dict(distill_state)
        _restore_rng_state(checkpoint["rng_state"])
    except (KeyError, RuntimeError, ValueError, TypeError) as exc:
        raise ContractError("Checkpoint training state is incomplete.") from exc
    completed_steps = checkpoint.get("completed_steps")
    if not isinstance(completed_steps, int) or completed_steps < 0:
        raise ContractError("Checkpoint completed_steps is invalid.")
    last_metrics = checkpoint.get("last_metrics")
    return completed_steps, (
        dict(last_metrics) if isinstance(last_metrics, dict) else {}
    )


def _append_metric(path: Path, metric: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write((json.dumps(dict(metric), sort_keys=True) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def _prepare_run_directory(
    run_dir: Path,
    *,
    contract: Mapping[str, Any],
    resume: str | None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config_path = run_dir / RUN_CONFIG_FILENAME
    if resume is None:
        existing = [path for path in run_dir.iterdir()]
        if existing:
            raise TrainingError(
                f"Run directory is not empty: {run_dir}. "
                "Choose a new directory or use --resume."
            )
        run_config = {
            **dict(contract),
            "runtime": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
            },
        }
        _atomic_write_bytes(run_config_path, _json_bytes(run_config))
        return

    existing_config = _read_json(run_config_path)
    existing_contract = {key: existing_config.get(key) for key in contract}
    _require_exact_contract(
        contract,
        existing_contract,
        label="Run directory",
    )


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{seconds:02d}s"
    return f"{seconds}s"


def format_progress(
    *,
    completed_steps: int,
    max_steps: int,
    train_loss: float,
    learning_rate: float,
    tokens_per_second: float,
    eta_seconds: float,
    width: int = 24,
) -> str:
    fraction = completed_steps / max_steps
    filled = min(width, max(0, int(round(fraction * width))))
    bar = "#" * filled + "-" * (width - filled)
    return (
        f"[{bar}] {fraction * 100:6.2f}% "
        f"{completed_steps}/{max_steps} "
        f"loss={train_loss:.4f} lr={learning_rate:.3e} "
        f"{tokens_per_second:.0f} tok/s "
        f"ETA {_format_duration(eta_seconds)}"
    )


def run_training(
    *,
    model_config: AuroraLMConfig,
    dataset_dir: Path,
    tokenizer_dir: Path,
    run_dir: Path,
    settings: TrainingSettings,
    device: torch.device,
    eval_every: int,
    eval_batches: int,
    checkpoint_every: int,
    progress_every: int = 10,
    resume: str | None = None,
    init_from: Path | None = None,
    upcycle_dense_to_moe: bool = False,
    stop_after_step: int | None = None,
    readiness_report_path: Path | None = None,
    dense_ablation_receipt_path: Path | None = None,
    allow_not_ready_gate1: bool = False,
    full_eval_on_checkpoint: bool = False,
) -> dict[str, Any]:
    validate_model_config(model_config)
    validate_settings(settings)
    if eval_every < 1 or eval_batches < 1 or checkpoint_every < 1 or progress_every < 1:
        raise ValueError(
            "eval_every, eval_batches, checkpoint_every, and progress_every "
            "must be positive."
        )
    if resume is not None and init_from is not None:
        raise ValueError("--resume and --init-from are mutually exclusive.")
    if resume is not None and upcycle_dense_to_moe:
        raise ValueError("--resume and --upcycle-dense-to-moe are mutually exclusive.")
    if upcycle_dense_to_moe and init_from is None:
        raise ValueError("--upcycle-dense-to-moe requires --init-from.")
    if stop_after_step is not None and not 1 <= stop_after_step <= settings.max_steps:
        raise ValueError("stop_after_step must be between 1 and max_steps.")

    resolved_amp = resolve_amp(settings.amp, device)
    if resolved_amp != settings.amp:
        settings = TrainingSettings(**{**asdict(settings), "amp": resolved_amp})
    set_reproducible_seed(settings.seed, settings.deterministic)

    dataset_dir = Path(dataset_dir)
    tokenizer, contracts = load_training_contracts(
        dataset_dir,
        Path(tokenizer_dir),
        model_config,
        training_mode=settings.training_mode,
        readiness_report_path=readiness_report_path,
        dense_ablation_receipt_path=dense_ablation_receipt_path,
        distill_mix_ratio=settings.distill_mix_ratio,
        allow_not_ready_gate1=allow_not_ready_gate1,
    )
    documents_path = dataset_dir / DOCUMENTS_FILENAME
    print("Packing deterministic train split...")
    train_data = build_packed_dataset(
        documents_path,
        tokenizer,
        "train",
        context_length=model_config.context_length,
        max_documents=settings.max_train_documents,
    )
    print("Packing deterministic validation split...")
    validation_data = build_packed_dataset(
        documents_path,
        tokenizer,
        "validation",
        context_length=model_config.context_length,
        max_documents=settings.max_validation_documents,
    )
    if settings.batch_size > len(train_data):
        raise TrainingError(
            f"batch_size={settings.batch_size} exceeds "
            f"{len(train_data)} packed train blocks."
        )

    stateful_train_data: StatefulTurnDataset | None = None
    stateful_validation_data: StatefulTurnDataset | None = None
    distill_train_data: StatefulTurnDataset | None = None
    if settings.training_mode == STATE_CONDITIONED_MIX_MODE:
        stateful_path = dataset_dir / STATEFUL_TURNS_FILENAME
        print("Building calibrated stateful train split...")
        stateful_train_data = build_stateful_dataset(
            stateful_path,
            tokenizer,
            "train",
            context_length=model_config.context_length,
            activation_ceiling=ACTIVATION_CEILING,
        )
        print("Building calibrated stateful validation split...")
        stateful_validation_data = build_stateful_dataset(
            stateful_path,
            tokenizer,
            "validation",
            context_length=model_config.context_length,
            activation_ceiling=ACTIVATION_CEILING,
        )
        if settings.distill_mix_ratio > 0.0:
            synthetic_path = dataset_dir / SYNTHETIC_ROLLOUTS_FILENAME
            print("Building calibrated synthetic teacher rollout train split...")
            distill_train_data = build_synthetic_rollout_dataset(
                synthetic_path,
                tokenizer,
                context_length=model_config.context_length,
                activation_ceiling=ACTIVATION_CEILING,
            )

    run_dir = Path(run_dir)
    initial_model_state: Mapping[str, torch.Tensor] | None = None
    if resume is not None:
        run_config_path = run_dir / RUN_CONFIG_FILENAME
        if not run_config_path.is_file():
            raise ContractError(f"Cannot resume without {run_config_path}.")
        stored_initialization = _read_json(run_config_path).get("initialization")
        if not isinstance(stored_initialization, dict):
            raise ContractError("Run contract has no valid initialization record.")
        initialization = dict(stored_initialization)
    elif init_from is None:
        initialization = {
            "kind": "random_seed",
            "seed": settings.seed,
        }
    else:
        initialization, initial_model_state = inspect_initial_checkpoint(
            init_from,
            model_config=model_config,
            contracts=contracts,
            device=device,
            upcycle_dense_to_moe=upcycle_dense_to_moe,
        )

    contract = _contract_payload(
        model_config=model_config,
        settings=settings,
        contracts=contracts,
        train_stats=train_data.stats,
        validation_stats=validation_data.stats,
        initialization=initialization,
        stateful_train_stats=(
            stateful_train_data.stats if stateful_train_data is not None else None
        ),
        stateful_validation_stats=(
            stateful_validation_data.stats
            if stateful_validation_data is not None
            else None
        ),
        distill_train_stats=(
            distill_train_data.stats if distill_train_data is not None else None
        ),
    )
    _prepare_run_directory(run_dir, contract=contract, resume=resume)

    model = AuroraLM(model_config).to(device)
    if initial_model_state is not None:
        try:
            if upcycle_dense_to_moe:
                model.upcycle_from_dense_state_dict_(initial_model_state)
            else:
                model.load_state_dict(initial_model_state, strict=True)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ContractError(
                "Initial checkpoint weights do not match the model."
            ) from exc
        if upcycle_dense_to_moe:
            print(
                f"Upcycled dense checkpoint {initialization['source_file']} "
                f"at source step {initialization['source_completed_steps']} "
                f"into {model_config.num_experts} experts."
            )
        else:
            print(
                f"Initialised from {initialization['source_file']} at source "
                f"step {initialization['source_completed_steps']}."
            )
        del initial_model_state
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.max_lr,
        weight_decay=settings.weight_decay,
    )
    scaler = _create_grad_scaler(settings.amp)
    sampler = DeterministicBatchSampler(
        len(train_data),
        settings.batch_size,
        settings.seed + 1,
    )
    stateful_sampler: DeterministicBatchSampler | None = None
    if stateful_train_data is not None:
        stateful_sampler = DeterministicBatchSampler(
            len(stateful_train_data),
            min(settings.batch_size, len(stateful_train_data)),
            settings.seed + 2,
        )
    distill_sampler: DeterministicBatchSampler | None = None
    if distill_train_data is not None:
        distill_sampler = DeterministicBatchSampler(
            len(distill_train_data),
            min(settings.batch_size, len(distill_train_data)),
            settings.seed + 3,
        )

    completed_steps = 0
    last_metrics: dict[str, Any] = {}
    if resume is not None:
        checkpoint_path = resolve_resume_path(run_dir, resume)
        completed_steps, last_metrics = load_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            sampler=sampler,
            stateful_sampler=stateful_sampler,
            distill_sampler=distill_sampler,
            expected_contract=contract,
            device=device,
        )
        if completed_steps >= settings.max_steps:
            raise TrainingError(
                f"Checkpoint already completed {completed_steps} steps; "
                f"max_steps is {settings.max_steps}."
            )
        print(f"Resumed from {checkpoint_path} at step {completed_steps}.")

    total_parameters, trainable_parameters = model.count_parameters()
    print(
        f"Device={device}; AMP={settings.amp}; "
        f"parameters={total_parameters:,}; trainable={trainable_parameters:,}"
    )
    print(
        f"Packed blocks: train={len(train_data):,}, validation={len(validation_data):,}"
    )
    if stateful_train_data is not None and stateful_validation_data is not None:
        print(
            f"Stateful turns: train={len(stateful_train_data):,}, "
            f"validation={len(stateful_validation_data):,} "
            f"(mix={settings.state_mix_ratio:.2f})"
        )

    ablation_seed = settings.seed + 10_000
    initial_val_log_ppl: dict[str, float] | None = None
    if stateful_validation_data is not None and completed_steps == 0:
        initial_val_log_ppl = evaluate_state_ablations(
            model,
            stateful_validation_data,
            batch_size=min(settings.batch_size, len(stateful_validation_data)),
            max_batches=eval_batches,
            device=device,
            amp=settings.amp,
            permutation_seed=ablation_seed,
        )

    metrics_path = run_dir / METRICS_FILENAME
    model.train()
    progress_started = time.perf_counter()
    progress_origin = completed_steps
    while completed_steps < settings.max_steps:
        step_index = completed_steps
        learning_rate = learning_rate_for_step(
            step_index,
            max_steps=settings.max_steps,
            warmup_steps=settings.warmup_steps,
            max_lr=settings.max_lr,
            min_lr=settings.min_lr,
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        optimizer.zero_grad(set_to_none=True)
        is_moe = model_config.num_experts > 0
        step_loss = 0.0
        step_ce_loss = 0.0
        step_balance_loss = 0.0
        step_z_loss = 0.0
        step_routing: _MoERoutingAccumulator | None = (
            _MoERoutingAccumulator(
                num_layers=model_config.num_layers,
                num_experts=model_config.num_experts,
            )
            if is_moe
            else None
        )
        tokens_processed = 0
        stateful_microbatches = 0
        distill_microbatches = 0
        dropped_state_microbatches = 0
        step_started = time.perf_counter()
        for micro_index in range(settings.gradient_accumulation):
            micro_step = step_index * settings.gradient_accumulation + micro_index
            batch_source = (
                select_microstep_source(
                    micro_step,
                    settings.state_mix_ratio,
                    settings.distill_mix_ratio,
                )
                if stateful_train_data is not None and stateful_sampler is not None
                else "general"
            )
            batch_states: torch.Tensor | None = None
            batch_regs: torch.Tensor | None = None
            if batch_source == "stateful":
                assert stateful_train_data is not None
                assert stateful_sampler is not None
                stateful_indices = stateful_sampler.next_indices()
                inputs, labels, batch_states, batch_regs = _stack_stateful_batch(
                    stateful_train_data,
                    stateful_indices,
                    device,
                )
                stateful_microbatches += 1
            elif batch_source == "synthetic":
                assert distill_train_data is not None
                assert distill_sampler is not None
                distill_indices = distill_sampler.next_indices()
                inputs, labels, batch_states, batch_regs = _stack_stateful_batch(
                    distill_train_data,
                    distill_indices,
                    device,
                )
                distill_microbatches += 1
            else:
                indices = sampler.next_indices()
                inputs, labels = _stack_batch(train_data, indices, device)

            if batch_source in {"stateful", "synthetic"} and (
                should_drop_state_conditioning(
                    micro_step,
                    settings.state_conditioning_dropout,
                    seed=settings.seed,
                )
            ):
                batch_states = None
                batch_regs = None
                dropped_state_microbatches += 1

            micro_tokens = int(inputs.numel())
            with _autocast_context(device, settings.amp):
                if is_moe:
                    logits, routing_outputs = _forward_model(
                        model,
                        inputs,
                        aurora_state=batch_states,
                        regulators=batch_regs,
                        return_routing=True,
                    )
                    ce_loss = causal_lm_loss(logits, labels)
                    mean_balance_loss, mean_z_loss = compute_moe_auxiliary_losses(
                        routing_outputs
                    )
                    loss = (
                        ce_loss
                        + model_config.aux_loss_weight * mean_balance_loss
                        + model_config.router_z_loss_weight * mean_z_loss
                    )
                    assert step_routing is not None
                    step_routing.update(routing_outputs, weight=micro_tokens)
                    step_ce_loss += float(ce_loss.detach().item())
                    step_balance_loss += float(mean_balance_loss.detach().item())
                    step_z_loss += float(mean_z_loss.detach().item())
                else:
                    logits = _forward_model(
                        model,
                        inputs,
                        aurora_state=batch_states,
                        regulators=batch_regs,
                    )
                    loss = causal_lm_loss(logits, labels)
                scaled_loss = loss / settings.gradient_accumulation

            tokens_processed += micro_tokens
            scaler.scale(scaled_loss).backward()
            step_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            settings.gradient_clip,
        )
        scaler.step(optimizer)
        scaler.update()
        completed_steps += 1

        elapsed = max(time.perf_counter() - step_started, 1e-9)
        last_metrics = {
            "step": completed_steps,
            "train_loss": step_loss / settings.gradient_accumulation,
            "learning_rate": learning_rate,
            "gradient_norm": float(gradient_norm),
            "tokens_per_second": tokens_processed / elapsed,
            "sampler_epoch": sampler.epoch,
        }
        if step_routing is not None:
            routing_summary = step_routing.summary()
            last_metrics["train_ce_loss"] = (
                step_ce_loss / settings.gradient_accumulation
            )
            last_metrics["load_balancing_loss"] = (
                step_balance_loss / settings.gradient_accumulation
            )
            last_metrics["router_z_loss"] = step_z_loss / settings.gradient_accumulation
            last_metrics.update(routing_summary)
        if stateful_sampler is not None:
            last_metrics["stateful_sampler_epoch"] = stateful_sampler.epoch
            last_metrics["stateful_microbatches"] = stateful_microbatches
            if settings.state_conditioning_dropout > 0.0:
                last_metrics["dropped_state_microbatches"] = dropped_state_microbatches
        if distill_sampler is not None:
            last_metrics["distill_sampler_epoch"] = distill_sampler.epoch
            last_metrics["distill_microbatches"] = distill_microbatches

        should_report_progress = (
            completed_steps == progress_origin + 1
            or completed_steps % progress_every == 0
            or completed_steps == settings.max_steps
            or completed_steps == stop_after_step
        )
        if should_report_progress:
            progress_steps = max(1, completed_steps - progress_origin)
            average_step_seconds = (
                time.perf_counter() - progress_started
            ) / progress_steps
            eta_seconds = (settings.max_steps - completed_steps) * average_step_seconds
            print(
                format_progress(
                    completed_steps=completed_steps,
                    max_steps=settings.max_steps,
                    train_loss=last_metrics["train_loss"],
                    learning_rate=learning_rate,
                    tokens_per_second=last_metrics["tokens_per_second"],
                    eta_seconds=eta_seconds,
                ),
                flush=True,
            )

        should_checkpoint = (
            completed_steps % checkpoint_every == 0
            or completed_steps == settings.max_steps
            or completed_steps == stop_after_step
        )
        use_full_eval = full_eval_on_checkpoint and should_checkpoint
        should_evaluate = (
            use_full_eval
            or completed_steps == 1
            or completed_steps % eval_every == 0
            or completed_steps == settings.max_steps
            or completed_steps == stop_after_step
        )
        if should_evaluate:
            packed_eval_bs = min(settings.batch_size, len(validation_data))
            packed_max_batches = (
                math.ceil(len(validation_data) / packed_eval_bs)
                if use_full_eval
                else eval_batches
            )
            validation_loss = evaluate(
                model,
                validation_data,
                batch_size=packed_eval_bs,
                max_batches=packed_max_batches,
                device=device,
                amp=settings.amp,
            )
            last_metrics["validation_loss"] = validation_loss
            last_metrics["validation_perplexity"] = (
                math.exp(validation_loss) if validation_loss < 50.0 else float("inf")
            )
            ablation_suffix = ""
            if stateful_validation_data is not None:
                stateful_eval_bs = min(
                    settings.batch_size, len(stateful_validation_data)
                )
                stateful_max_batches = (
                    math.ceil(len(stateful_validation_data) / stateful_eval_bs)
                    if use_full_eval
                    else eval_batches
                )
                val_log_ppl = evaluate_state_ablations(
                    model,
                    stateful_validation_data,
                    batch_size=stateful_eval_bs,
                    max_batches=stateful_max_batches,
                    device=device,
                    amp=settings.amp,
                    permutation_seed=ablation_seed,
                )
                last_metrics["val_log_ppl"] = val_log_ppl
                ablation_suffix = (
                    f" val_log_ppl(no={val_log_ppl['no_state']:.4f},"
                    f"correct={val_log_ppl['correct_state']:.4f},"
                    f"shuffled={val_log_ppl['shuffled_state']:.4f})"
                )
            if model_config.num_experts > 0:
                routing_eval_data: PackedTokenDataset | StatefulTurnDataset = (
                    stateful_validation_data
                    if stateful_validation_data is not None
                    else validation_data
                )
                routing_eval_bs = min(settings.batch_size, len(routing_eval_data))
                routing_max_batches = (
                    math.ceil(len(routing_eval_data) / routing_eval_bs)
                    if use_full_eval
                    else eval_batches
                )
                last_metrics["val_routing"] = evaluate_moe_routing(
                    model,
                    routing_eval_data,
                    batch_size=routing_eval_bs,
                    max_batches=routing_max_batches,
                    device=device,
                    amp=settings.amp,
                )
            _append_metric(metrics_path, last_metrics)
            print(
                f"step {completed_steps:>6}/{settings.max_steps} "
                f"train={last_metrics['train_loss']:.4f} "
                f"validation={validation_loss:.4f} "
                f"lr={learning_rate:.3e}{ablation_suffix}"
            )

        if should_checkpoint:
            checkpoint_path = save_checkpoint(
                run_dir=run_dir,
                completed_steps=completed_steps,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                sampler=sampler,
                stateful_sampler=stateful_sampler,
                distill_sampler=distill_sampler,
                contract=contract,
                last_metrics=last_metrics,
            )
            print(f"Saved checkpoint: {checkpoint_path}")

        if completed_steps == stop_after_step:
            break

    result: dict[str, Any] = {
        "completed_steps": completed_steps,
        "last_metrics": last_metrics,
        "contracts": asdict(contracts),
        "train_stats": asdict(train_data.stats),
        "validation_stats": asdict(validation_data.stats),
        "initialization": initialization,
    }
    if stateful_train_data is not None and stateful_validation_data is not None:
        result["stateful_train_stats"] = asdict(stateful_train_data.stats)
        result["stateful_validation_stats"] = asdict(stateful_validation_data.stats)
    if distill_train_data is not None:
        result["synthetic_rollouts_train_stats"] = asdict(distill_train_data.stats)
    if initial_val_log_ppl is not None:
        result["initial_val_log_ppl"] = initial_val_log_ppl
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=DEFAULT_TOKENIZER_DIR,
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--model-config",
        choices=tuple(MODEL_CONFIG_PRESETS),
        default="pilot",
        help="Named model preset to train (pilot, control_pilot, or moe_pilot).",
    )
    parser.add_argument(
        "--training-mode",
        choices=SUPPORTED_TRAINING_MODES,
        default=TRAINING_MODE,
        help="Training contract mode.",
    )
    parser.add_argument(
        "--state-mix-ratio",
        type=float,
        help=(
            "Fraction of micro-batches drawn from stateful_turns.jsonl in "
            "state_conditioned_mix mode (default 0.20)."
        ),
    )
    parser.add_argument(
        "--distill-mix-ratio",
        type=float,
        default=0.0,
        help=(
            "Fraction of training micro-batches drawn from calibrated "
            "synthetic_rollouts.jsonl in state_conditioned_mix mode (default 0.0)."
        ),
    )
    parser.add_argument(
        "--state-conditioning-dropout",
        type=float,
        default=0.0,
        help=(
            "Probability of masking whole-example state and regulators to None "
            "on stateful/synthetic micro-batches in state_conditioned_mix mode "
            "(default 0.0)."
        ),
    )
    parser.add_argument(
        "--readiness-report",
        type=Path,
        help=(
            "Passing two-gate readiness report JSON required by "
            "state_conditioned_mix mode."
        ),
    )
    parser.add_argument(
        "--allow-not-ready-gate1",
        action="store_true",
        help=(
            "Explicit owner override allowing state_conditioned_mix when "
            "Gate 1 completed semantic review as NOT_READY while Gate 2 is PASS."
        ),
    )
    parser.add_argument(
        "--dense-ablation-receipt",
        type=Path,
        help=(
            "Verified dense ablation run directory or JSON receipt required "
            "when state_prior_scale > 0.0."
        ),
    )
    parser.add_argument(
        "--aux-loss-weight",
        type=float,
        help="Override MoE router load-balancing auxiliary loss weight.",
    )
    parser.add_argument(
        "--router-z-loss-weight",
        type=float,
        help="Override MoE router z-loss regularisation weight.",
    )
    parser.add_argument(
        "--state-prior-scale",
        type=float,
        help=(
            "Override MoE state routing-prior scale (requires readiness report "
            "and dense ablation receipt when > 0.0)."
        ),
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
    parser.add_argument("--max-steps", type=int, default=PILOT.max_steps)
    parser.add_argument("--batch-size", type=int, default=PILOT.batch_size)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--max-lr", type=float, default=PILOT.max_lr)
    parser.add_argument("--min-lr", type=float, default=PILOT.min_lr)
    parser.add_argument("--warmup-steps", type=int, default=PILOT.warmup_steps)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=PILOT.gradient_clip,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument(
        "--full-eval-on-checkpoint",
        action="store_true",
        help=(
            "Evaluate the entire general and stateful validation splits "
            "whenever a checkpoint is saved."
        ),
    )
    parser.add_argument(
        "--checkpoint-every",
        "--save-every",
        dest="checkpoint_every",
        type=int,
        default=PILOT.checkpoint_every,
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=10,
        help="Print progress, throughput, and ETA every N optimiser steps.",
    )
    parser.add_argument(
        "--resume",
        help="Checkpoint path or 'latest' within --run-dir.",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help=(
            "Start a new optimisation phase from a verified checkpoint or "
            "run directory; optimizer, scheduler, sampler, and RNG start fresh."
        ),
    )
    parser.add_argument(
        "--upcycle-dense-to-moe",
        action="store_true",
        help=(
            "Function-preserving sparse upcycling: clone dense SwiGLU FFN "
            "weights from --init-from into all MoE experts while keeping "
            "freshly seeded router and state routing-prior heads."
        ),
    )
    parser.add_argument(
        "--stop-after-step",
        type=int,
        help="Cleanly stop after this step; useful for pre-emption tests.",
    )
    parser.add_argument("--max-train-documents", type=int)
    parser.add_argument("--max-validation-documents", type=int)
    parser.add_argument(
        "--allow-nondeterministic",
        action="store_true",
        help="Permit non-deterministic torch kernels.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        help="Set torch CPU worker threads for local smoke runs.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            raise ValueError("cpu_threads must be at least 1.")
        torch.set_num_threads(args.cpu_threads)

    model_config = MODEL_CONFIG_PRESETS[args.model_config]
    config_overrides: dict[str, Any] = {}
    if args.aux_loss_weight is not None:
        config_overrides["aux_loss_weight"] = args.aux_loss_weight
    if args.router_z_loss_weight is not None:
        config_overrides["router_z_loss_weight"] = args.router_z_loss_weight
    if args.state_prior_scale is not None:
        config_overrides["state_prior_scale"] = args.state_prior_scale
    if config_overrides:
        model_config = replace(model_config, **config_overrides)
    if args.state_mix_ratio is None:
        state_mix_ratio = (
            DEFAULT_STATE_MIX_RATIO
            if args.training_mode == STATE_CONDITIONED_MIX_MODE
            else 0.0
        )
    else:
        state_mix_ratio = args.state_mix_ratio

    device = resolve_device(args.device)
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
        state_conditioning_dropout=args.state_conditioning_dropout,
    )
    result = run_training(
        model_config=model_config,
        dataset_dir=args.dataset_dir,
        tokenizer_dir=args.tokenizer_dir,
        run_dir=args.run_dir,
        settings=settings,
        device=device,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        checkpoint_every=args.checkpoint_every,
        progress_every=args.progress_every,
        resume=args.resume,
        init_from=args.init_from,
        upcycle_dense_to_moe=args.upcycle_dense_to_moe,
        stop_after_step=args.stop_after_step,
        readiness_report_path=args.readiness_report,
        dense_ablation_receipt_path=args.dense_ablation_receipt,
        allow_not_ready_gate1=args.allow_not_ready_gate1,
        full_eval_on_checkpoint=args.full_eval_on_checkpoint,
    )
    print(
        f"Training stopped cleanly at step {result['completed_steps']}. "
        f"Mode={settings.training_mode}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
