"""
Strict multi-gate champion checkpoint promotion for AuroraLM's RSI factory.

Prevents noisy validation fluctuations, expert routing collapse, non-finite
weights, dataset/tokenizer drift, or state-schema mismatches from replacing the
active local ``champion.pt`` checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeGuard

import torch

from auroralm.inference import (
    DEFAULT_TOKENIZER_DIR,
    InferenceError,
    load_inference_session,
    resolve_device,
)
from auroralm.state_schema import SCHEMA_FINGERPRINT, SCHEMA_VERSION
from auroralm.train import (
    STATE_CONDITIONED_MIX_MODE,
    SUPPORTED_TRAINING_MODES,
    sha256_file,
)

logger = logging.getLogger(__name__)

CHAMPION_MANIFEST_FORMAT_VERSION = 1
SUPPORTED_RECEIPT_FORMAT_VERSION = 1
DEFAULT_CHAMPION_MANIFEST = Path("runs/champion/champion.json")
CHAMPION_CHECKPOINT_FILENAME = "champion.pt"
DEFAULT_PROMOTION_EPSILON = 1e-3
DEFAULT_MIN_ENTROPY_RATIO = 0.35

_STEP_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class PromotionError(RuntimeError):
    """Raised when promotion inputs or incumbent champion files are corrupt."""


@dataclass(frozen=True)
class PromotionDecision:
    """Structured outcome of multi-gate candidate evaluation."""

    promoted: bool
    step_id: str
    candidate_sha256: str
    candidate_val_log_ppl: float
    incumbent_val_log_ppl: float | None
    incumbent_sha256: str | None
    epsilon: float
    min_entropy_ratio: float
    gates: dict[str, dict[str, Any]]
    reasons: tuple[str, ...]
    champion_manifest_path: Path
    champion_checkpoint_path: Path | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "promoted": self.promoted,
            "step_id": self.step_id,
            "candidate_sha256": self.candidate_sha256,
            "candidate_val_log_ppl": self.candidate_val_log_ppl,
            "incumbent_val_log_ppl": self.incumbent_val_log_ppl,
            "incumbent_sha256": self.incumbent_sha256,
            "epsilon": self.epsilon,
            "min_entropy_ratio": self.min_entropy_ratio,
            "gates": self.gates,
            "reasons": list(self.reasons),
            "champion_manifest_path": self.champion_manifest_path.as_posix(),
            "champion_checkpoint_path": (
                self.champion_checkpoint_path.as_posix()
                if self.champion_checkpoint_path is not None
                else None
            ),
        }


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_PATTERN.match(value))


def _is_finite_float(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionError(f"Could not read valid JSON for {label}: {path}") from exc
    if not isinstance(value, dict):
        raise PromotionError(f"Expected JSON object for {label}: {path}")
    return value


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    encoded = (json.dumps(dict(payload), indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    try:
        with temporary.open("wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_copy_checkpoint(source: Path, destination: Path) -> str:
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


def _extract_candidate_structure(receipt: Mapping[str, Any]) -> dict[str, Any]:
    if receipt.get("format_version") != SUPPORTED_RECEIPT_FORMAT_VERSION:
        raise PromotionError("Unsupported candidate receipt format_version.")
    step_id = receipt.get("step_id")
    if not isinstance(step_id, str) or not _STEP_ID_PATTERN.match(step_id):
        raise PromotionError("Candidate receipt has an invalid step_id.")
    training_mode = receipt.get("training_mode")
    if training_mode not in SUPPORTED_TRAINING_MODES:
        raise PromotionError(f"Unsupported candidate training_mode: {training_mode!r}")

    candidate_sha256 = receipt.get("candidate_sha256")
    dataset_manifest_sha256 = receipt.get("dataset_manifest_sha256")
    documents_sha256 = receipt.get("documents_sha256")
    if not _is_sha256(candidate_sha256):
        raise PromotionError("Candidate receipt lacks a valid candidate_sha256.")
    if not _is_sha256(dataset_manifest_sha256) or not _is_sha256(documents_sha256):
        raise PromotionError("Candidate receipt lacks valid dataset SHA-256 digests.")

    tokenizer_fp = receipt.get("tokenizer_fingerprint")
    if not isinstance(tokenizer_fp, str) or not tokenizer_fp:
        raise PromotionError("Candidate receipt lacks tokenizer_fingerprint.")

    config_map = receipt.get("config")
    if not isinstance(config_map, Mapping):
        raise PromotionError("Candidate receipt lacks config mapping.")
    num_experts = config_map.get("num_experts")
    state_size = config_map.get("state_size")
    if (
        isinstance(num_experts, bool)
        or not isinstance(num_experts, int)
        or num_experts < 1
    ):
        raise PromotionError("Candidate receipt config.num_experts must be >= 1.")
    if (
        isinstance(state_size, bool)
        or not isinstance(state_size, int)
        or state_size < 0
    ):
        raise PromotionError("Candidate receipt config.state_size is invalid.")

    val_log_ppl = receipt.get("val_log_ppl")
    if not isinstance(val_log_ppl, Mapping):
        raise PromotionError("Candidate receipt lacks val_log_ppl mapping.")
    no_state = val_log_ppl.get("no_state")
    if not _is_finite_float(no_state):
        raise PromotionError(
            "Candidate receipt val_log_ppl['no_state'] must be finite."
        )
    correct_state = val_log_ppl.get("correct_state")
    shuffled_state = val_log_ppl.get("shuffled_state")

    if state_size > 0 or training_mode == STATE_CONDITIONED_MIX_MODE:
        if not _is_finite_float(correct_state) or not _is_finite_float(shuffled_state):
            raise PromotionError(
                "State-conditioned candidate receipt requires finite correct_state "
                "and shuffled_state val_log_ppl."
            )
        target_ppl = float(correct_state)
    else:
        target_ppl = float(no_state)

    routing_entropy_min = receipt.get("routing_entropy_min")
    expert_load_min_ratio = receipt.get("expert_load_min_ratio")
    if not _is_finite_float(routing_entropy_min) or not _is_finite_float(
        expert_load_min_ratio
    ):
        raise PromotionError("Candidate receipt lacks finite routing telemetry.")

    return {
        "step_id": step_id,
        "training_mode": training_mode,
        "candidate_sha256": str(candidate_sha256),
        "dataset_manifest_sha256": str(dataset_manifest_sha256),
        "documents_sha256": str(documents_sha256),
        "stateful_turns_sha256": receipt.get("stateful_turns_sha256"),
        "tokenizer_fingerprint": tokenizer_fp,
        "num_experts": num_experts,
        "state_size": state_size,
        "target_ppl": target_ppl,
        "no_state": float(no_state),
        "correct_state": float(correct_state) if correct_state is not None else None,
        "shuffled_state": float(shuffled_state) if shuffled_state is not None else None,
        "routing_entropy_min": float(routing_entropy_min),
        "expert_load_min_ratio": float(expert_load_min_ratio),
    }


def load_verified_champion(champion_manifest_path: Path) -> dict[str, Any] | None:
    champion_manifest_path = Path(champion_manifest_path)
    if not champion_manifest_path.exists():
        return None
    if not champion_manifest_path.is_file():
        raise PromotionError(
            f"Champion manifest path is not a file: {champion_manifest_path}"
        )
    manifest = _read_json_object(champion_manifest_path, label="champion manifest")
    if manifest.get("format_version") != CHAMPION_MANIFEST_FORMAT_VERSION:
        raise PromotionError("Unsupported champion manifest format_version.")
    ckpt_name = manifest.get("checkpoint")
    expected_sha256 = manifest.get("sha256")
    target_ppl = manifest.get("target_val_log_ppl")
    if (
        not isinstance(ckpt_name, str)
        or Path(ckpt_name).name != ckpt_name
        or not _is_sha256(expected_sha256)
        or not _is_finite_float(target_ppl)
    ):
        raise PromotionError("Champion manifest is incomplete or malformed.")
    ckpt_path = champion_manifest_path.parent / ckpt_name
    if not ckpt_path.is_file():
        raise PromotionError(f"Incumbent champion checkpoint is missing: {ckpt_path}")
    if sha256_file(ckpt_path) != expected_sha256:
        raise PromotionError(
            "Incumbent champion checkpoint SHA-256 does not match champion.json."
        )
    return manifest


def promote_if_qualified(
    candidate_receipt: Mapping[str, Any] | Path,
    champion_manifest_path: Path = DEFAULT_CHAMPION_MANIFEST,
    *,
    candidate_checkpoint_path: Path | None = None,
    tokenizer_dir: Path = DEFAULT_TOKENIZER_DIR,
    epsilon: float = DEFAULT_PROMOTION_EPSILON,
    min_entropy_ratio: float = DEFAULT_MIN_ENTROPY_RATIO,
    ci_passed: bool = True,
    strict_runtime: bool = True,
    device: torch.device | None = None,
) -> PromotionDecision:
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not math.isfinite(float(epsilon))
        or float(epsilon) < 0.0
    ):
        raise ValueError("epsilon must be a non-negative finite float.")
    if (
        isinstance(min_entropy_ratio, bool)
        or not isinstance(min_entropy_ratio, (int, float))
        or not math.isfinite(float(min_entropy_ratio))
        or not 0.0 < float(min_entropy_ratio) <= 1.0
    ):
        raise ValueError("min_entropy_ratio must be in (0.0, 1.0].")
    if not isinstance(ci_passed, bool):
        raise TypeError("ci_passed must be a bool.")

    if isinstance(candidate_receipt, Path):
        receipt_path = Path(candidate_receipt)
        receipt: Mapping[str, Any] = _read_json_object(
            receipt_path,
            label="candidate RSI receipt",
        )
        if candidate_checkpoint_path is None:
            ckpt_field = receipt.get("candidate_checkpoint")
            if not isinstance(ckpt_field, str) or Path(ckpt_field).name != ckpt_field:
                raise PromotionError(
                    "Candidate receipt has invalid candidate_checkpoint."
                )
            candidate_checkpoint_path = receipt_path.parent / ckpt_field
    elif isinstance(candidate_receipt, Mapping):
        receipt = candidate_receipt
        if candidate_checkpoint_path is None:
            raise PromotionError(
                "candidate_checkpoint_path is required when passing a receipt mapping."
            )
    else:
        raise TypeError("candidate_receipt must be a Mapping or Path.")

    parsed = _extract_candidate_structure(receipt)
    champion_manifest_path = Path(champion_manifest_path)
    candidate_checkpoint_path = Path(candidate_checkpoint_path)
    resolved_device = device if device is not None else torch.device("cpu")
    eps = float(epsilon)
    entropy_ratio = float(min_entropy_ratio)

    incumbent = load_verified_champion(champion_manifest_path)
    incumbent_ppl = (
        float(incumbent["target_val_log_ppl"]) if incumbent is not None else None
    )
    incumbent_sha256 = str(incumbent["sha256"]) if incumbent is not None else None

    reasons: list[str] = []

    # --- Gate 1: Perplexity & Split Provenance Gate ---
    ppl_reasons: list[str] = []
    if incumbent is not None:
        assert incumbent_ppl is not None
        if (
            incumbent.get("dataset_manifest_sha256")
            != parsed["dataset_manifest_sha256"]
        ):
            ppl_reasons.append(
                "candidate dataset_manifest_sha256 does not match incumbent champion"
            )
        if incumbent.get("documents_sha256") != parsed["documents_sha256"]:
            ppl_reasons.append(
                "candidate documents_sha256 does not match incumbent champion"
            )
        if incumbent.get("stateful_turns_sha256") != parsed["stateful_turns_sha256"]:
            ppl_reasons.append(
                "candidate stateful_turns_sha256 does not match incumbent champion"
            )
        if incumbent.get("tokenizer_fingerprint") != parsed["tokenizer_fingerprint"]:
            ppl_reasons.append(
                "candidate tokenizer_fingerprint does not match incumbent champion"
            )
        if incumbent.get("training_mode") != parsed["training_mode"]:
            ppl_reasons.append(
                "candidate training_mode does not match incumbent champion"
            )
        threshold_ppl = incumbent_ppl - eps
        if not parsed["target_ppl"] < threshold_ppl:
            ppl_reasons.append(
                f"candidate val_log_ppl ({parsed['target_ppl']:.6f}) does not beat "
                f"champion - epsilon ({threshold_ppl:.6f})"
            )
    perplexity_gate = {
        "status": "PASS" if not ppl_reasons else "FAIL",
        "inaugural": incumbent is None,
        "candidate_val_log_ppl": parsed["target_ppl"],
        "incumbent_val_log_ppl": incumbent_ppl,
        "epsilon": eps,
        "reasons": ppl_reasons,
    }
    reasons.extend(ppl_reasons)

    # --- Gate 2: State Conditioning Gate ---
    state_reasons: list[str] = []
    if parsed["state_size"] > 0:
        correct_ppl = parsed["correct_state"]
        shuffled_ppl = parsed["shuffled_state"]
        if (
            correct_ppl is None
            or shuffled_ppl is None
            or not correct_ppl < shuffled_ppl
        ):
            state_reasons.append(
                "state-conditioned candidate failed correct_state < shuffled_state "
                f"({correct_ppl} vs {shuffled_ppl})"
            )
    state_gate = {
        "status": "PASS" if not state_reasons else "FAIL",
        "applicable": parsed["state_size"] > 0,
        "correct_state": parsed["correct_state"],
        "shuffled_state": parsed["shuffled_state"],
        "reasons": state_reasons,
    }
    reasons.extend(state_reasons)

    # --- Gate 3: Anti-Collapse Routing Entropy & Load Gate ---
    routing_reasons: list[str] = []
    num_experts = parsed["num_experts"]
    min_required_entropy = (
        entropy_ratio * math.log(float(num_experts)) if num_experts > 1 else 0.0
    )
    if parsed["routing_entropy_min"] < min_required_entropy:
        routing_reasons.append(
            f"routing_entropy_min ({parsed['routing_entropy_min']:.6f}) is below "
            f"anti-collapse floor ({min_required_entropy:.6f})"
        )
    if parsed["expert_load_min_ratio"] <= 0.0:
        routing_reasons.append(
            "one or more experts had zero dispatched validation load "
            f"(expert_load_min_ratio={parsed['expert_load_min_ratio']:.6f})"
        )
    routing_gate = {
        "status": "PASS" if not routing_reasons else "FAIL",
        "num_experts": num_experts,
        "routing_entropy_min": parsed["routing_entropy_min"],
        "required_entropy_min": min_required_entropy,
        "expert_load_min_ratio": parsed["expert_load_min_ratio"],
        "reasons": routing_reasons,
    }
    reasons.extend(routing_reasons)

    # --- Gate 4: Integrity, Schema & CI Test Gate ---
    integrity_reasons: list[str] = []
    if receipt.get("schema_version") != SCHEMA_VERSION:
        integrity_reasons.append(
            f"receipt schema_version {receipt.get('schema_version')!r} != "
            f"{SCHEMA_VERSION!r}"
        )
    if receipt.get("schema_fingerprint") != SCHEMA_FINGERPRINT:
        integrity_reasons.append(
            "receipt schema_fingerprint does not match current Aurora schema"
        )
    if not ci_passed:
        integrity_reasons.append("recorded CI test status is not green")
    if not candidate_checkpoint_path.is_file():
        integrity_reasons.append(
            f"candidate checkpoint file is missing: {candidate_checkpoint_path}"
        )
    else:
        actual_sha = sha256_file(candidate_checkpoint_path)
        if actual_sha != parsed["candidate_sha256"]:
            integrity_reasons.append(
                "candidate checkpoint SHA-256 does not match receipt candidate_sha256"
            )
        else:
            try:
                session = load_inference_session(
                    candidate_checkpoint_path,
                    Path(tokenizer_dir),
                    device=resolved_device,
                    strict_runtime=strict_runtime,
                    allowed_training_modes=SUPPORTED_TRAINING_MODES,
                )
                if session.config.schema_version != SCHEMA_VERSION:
                    integrity_reasons.append(
                        "loaded checkpoint config schema_version drifted"
                    )
            except InferenceError as exc:
                integrity_reasons.append(f"load_inference_session failed: {exc}")

    integrity_gate = {
        "status": "PASS" if not integrity_reasons else "FAIL",
        "ci_passed": ci_passed,
        "schema_version": receipt.get("schema_version"),
        "reasons": integrity_reasons,
    }
    reasons.extend(integrity_reasons)

    gates = {
        "perplexity": perplexity_gate,
        "state_conditioning": state_gate,
        "routing_anti_collapse": routing_gate,
        "integrity_and_tests": integrity_gate,
    }

    if reasons:
        return PromotionDecision(
            promoted=False,
            step_id=parsed["step_id"],
            candidate_sha256=parsed["candidate_sha256"],
            candidate_val_log_ppl=parsed["target_ppl"],
            incumbent_val_log_ppl=incumbent_ppl,
            incumbent_sha256=incumbent_sha256,
            epsilon=eps,
            min_entropy_ratio=entropy_ratio,
            gates=gates,
            reasons=tuple(reasons),
            champion_manifest_path=champion_manifest_path,
            champion_checkpoint_path=None,
        )

    champion_dir = champion_manifest_path.parent
    champion_ckpt_path = champion_dir / CHAMPION_CHECKPOINT_FILENAME
    copied_sha = _atomic_copy_checkpoint(candidate_checkpoint_path, champion_ckpt_path)
    if (
        copied_sha != parsed["candidate_sha256"]
        or sha256_file(champion_ckpt_path) != parsed["candidate_sha256"]
    ):
        raise PromotionError("Atomic champion.pt copy failed SHA-256 verification.")

    champion_manifest: dict[str, Any] = {
        "format_version": CHAMPION_MANIFEST_FORMAT_VERSION,
        "checkpoint": CHAMPION_CHECKPOINT_FILENAME,
        "sha256": parsed["candidate_sha256"],
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "source_step_id": parsed["step_id"],
        "training_mode": parsed["training_mode"],
        "schema_version": SCHEMA_VERSION,
        "schema_fingerprint": SCHEMA_FINGERPRINT,
        "tokenizer_fingerprint": parsed["tokenizer_fingerprint"],
        "dataset_manifest_sha256": parsed["dataset_manifest_sha256"],
        "documents_sha256": parsed["documents_sha256"],
        "stateful_turns_sha256": parsed["stateful_turns_sha256"],
        "val_log_ppl": {
            "no_state": parsed["no_state"],
            "correct_state": parsed["correct_state"],
            "shuffled_state": parsed["shuffled_state"],
        },
        "target_val_log_ppl": parsed["target_ppl"],
        "routing_entropy_min": parsed["routing_entropy_min"],
        "expert_load_min_ratio": parsed["expert_load_min_ratio"],
        "epsilon": eps,
        "previous_champion_sha256": incumbent_sha256,
    }
    _atomic_write_json(champion_manifest_path, champion_manifest)
    logger.info(
        "Promoted RSI step %s to %s (val_log_ppl=%.6f)",
        parsed["step_id"],
        champion_ckpt_path,
        parsed["target_ppl"],
    )
    return PromotionDecision(
        promoted=True,
        step_id=parsed["step_id"],
        candidate_sha256=parsed["candidate_sha256"],
        candidate_val_log_ppl=parsed["target_ppl"],
        incumbent_val_log_ppl=incumbent_ppl,
        incumbent_sha256=incumbent_sha256,
        epsilon=eps,
        min_entropy_ratio=entropy_ratio,
        gates=gates,
        reasons=(),
        champion_manifest_path=champion_manifest_path,
        champion_checkpoint_path=champion_ckpt_path,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-receipt",
        type=Path,
        required=True,
        help="Path to candidate rsi_receipt.json.",
    )
    parser.add_argument(
        "--champion-manifest",
        type=Path,
        default=DEFAULT_CHAMPION_MANIFEST,
    )
    parser.add_argument("--candidate-checkpoint", type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER_DIR)
    parser.add_argument(
        "--epsilon",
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
        default="cpu",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    decision = promote_if_qualified(
        args.candidate_receipt,
        args.champion_manifest,
        candidate_checkpoint_path=args.candidate_checkpoint,
        tokenizer_dir=args.tokenizer_dir,
        epsilon=args.epsilon,
        min_entropy_ratio=args.min_entropy_ratio,
        ci_passed=(args.ci_status == "pass"),
        device=resolve_device(args.device),
    )
    if decision.promoted:
        sys.stdout.write(
            f"PROMOTED step={decision.step_id} "
            f"val_log_ppl={decision.candidate_val_log_ppl:.6f} "
            f"sha256={decision.candidate_sha256[:12]} -> "
            f"{decision.champion_manifest_path}\n"
        )
        return 0
    sys.stdout.write(
        f"REJECTED step={decision.step_id}: {'; '.join(decision.reasons)}\n"
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
