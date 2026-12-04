"""
Interpretable linear-regression receipt tracker and compute-ladder proposer.

Fits a ridge-regularised ordinary least squares surrogate in float64 on CPU
over validated ``rsi_receipt.json`` records:

    [log2(hidden_size), num_experts, log10(max_lr), aux_loss_weight, state_dropout]
        -> target held-out val_log_ppl

When fewer than ``d + 2`` (7) receipts exist, proposes deterministic
space-filling Latin-hypercube configurations around ``MOE_PILOT`` before
switching to surrogate-guided trust-region and compute-ladder proposals.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from auroralm.config import MOE_PILOT, AuroraLMConfig
from auroralm.rsi_step import (
    DEFAULT_RUNS_ROOT,
    RSI_RECEIPT_FILENAME,
    RSIError,
    validate_rsi_receipt,
)

logger = logging.getLogger(__name__)

TRACKER_REPORT_FORMAT_VERSION = 1

FEATURE_NAMES: tuple[str, ...] = (
    "log2_hidden_size",
    "num_experts",
    "log10_max_lr",
    "aux_loss_weight",
    "state_dropout",
)
FEATURE_DIM: int = len(FEATURE_NAMES)
COLD_START_MIN_RECEIPTS: int = FEATURE_DIM + 2  # 7 receipts

MAX_LR_BOUNDS: tuple[float, float] = (1e-5, 2e-3)
AUX_LOSS_WEIGHT_BOUNDS: tuple[float, float] = (1e-4, 0.2)
STATE_DROPOUT_BOUNDS: tuple[float, float] = (0.0, 0.3)
NUM_EXPERTS_CANDIDATES: tuple[int, ...] = (2, 4, 6, 8, 12, 16)


@dataclass(frozen=True)
class ComputeLadderRung:
    """Valid transformer geometry along AuroraLM's compute ladder."""

    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    intermediate_size: int
    state_hidden_dim: int


COMPUTE_LADDER_RUNGS: tuple[ComputeLadderRung, ...] = (
    ComputeLadderRung(
        hidden_size=256,
        num_layers=6,
        num_attention_heads=8,
        num_kv_heads=2,
        intermediate_size=688,
        state_hidden_dim=64,
    ),
    ComputeLadderRung(
        hidden_size=512,
        num_layers=8,
        num_attention_heads=8,
        num_kv_heads=2,
        intermediate_size=1376,
        state_hidden_dim=96,
    ),
    ComputeLadderRung(
        hidden_size=768,
        num_layers=12,
        num_attention_heads=12,
        num_kv_heads=4,
        intermediate_size=2048,
        state_hidden_dim=128,
    ),
    ComputeLadderRung(
        hidden_size=1024,
        num_layers=16,
        num_attention_heads=16,
        num_kv_heads=4,
        intermediate_size=2752,
        state_hidden_dim=192,
    ),
    ComputeLadderRung(
        hidden_size=2048,
        num_layers=24,
        num_attention_heads=16,
        num_kv_heads=4,
        intermediate_size=5504,
        state_hidden_dim=256,
    ),
)


class RSITrackerError(RuntimeError):
    """Raised when receipt ingestion, regression fitting, or proposal fails."""


@dataclass(frozen=True)
class LinearSurrogateFit:
    """Standardised and raw-scale ridge OLS fit over RSI receipts."""

    sample_count: int
    ridge_alpha: float
    feature_names: tuple[str, ...]
    feature_means: tuple[float, ...]
    feature_stds: tuple[float, ...]
    standardized_intercept: float
    standardized_weights: tuple[float, ...]
    raw_intercept: float
    raw_slopes: tuple[float, ...]
    r2: float
    rmse: float

    def predict_features(self, features: Sequence[float]) -> float:
        if len(features) != FEATURE_DIM:
            raise ValueError(f"Expected {FEATURE_DIM} features, got {len(features)}.")
        value = self.raw_intercept
        for feat, slope in zip(features, self.raw_slopes):
            value += float(feat) * slope
        return value

    def predict_config(self, config: AuroraLMConfig) -> float:
        return self.predict_features(extract_config_features(config))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["feature_names"] = list(self.feature_names)
        payload["feature_means"] = list(self.feature_means)
        payload["feature_stds"] = list(self.feature_stds)
        payload["standardized_weights"] = list(self.standardized_weights)
        payload["raw_slopes"] = list(self.raw_slopes)
        return payload


@dataclass(frozen=True)
class ProposedCandidate:
    """Next-step candidate MoE configuration and proposal provenance."""

    strategy: str
    config: AuroraLMConfig
    features: tuple[float, ...]
    predicted_val_log_ppl: float | None
    reference_step_id: str | None
    receipt_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "receipt_count": self.receipt_count,
            "reference_step_id": self.reference_step_id,
            "predicted_val_log_ppl": self.predicted_val_log_ppl,
            "features": dict(zip(FEATURE_NAMES, self.features)),
            "config": asdict(self.config),
        }


def extract_config_features(
    config: AuroraLMConfig | Mapping[str, Any],
) -> tuple[float, ...]:
    cfg = config if isinstance(config, Mapping) else asdict(config)
    hidden_size = cfg.get("hidden_size")
    num_experts = cfg.get("num_experts")
    max_lr = cfg.get("max_lr")
    aux_loss_weight = cfg.get("aux_loss_weight")
    state_dropout = cfg.get("state_dropout")

    if (
        isinstance(hidden_size, bool)
        or not isinstance(hidden_size, int)
        or hidden_size < 1
    ):
        raise RSITrackerError("config.hidden_size must be a positive integer.")
    if (
        isinstance(num_experts, bool)
        or not isinstance(num_experts, int)
        or num_experts < 1
    ):
        raise RSITrackerError("config.num_experts must be a positive integer.")
    if (
        isinstance(max_lr, bool)
        or not isinstance(max_lr, (int, float))
        or not math.isfinite(float(max_lr))
        or float(max_lr) <= 0.0
    ):
        raise RSITrackerError("config.max_lr must be a positive finite float.")
    if (
        isinstance(aux_loss_weight, bool)
        or not isinstance(aux_loss_weight, (int, float))
        or not math.isfinite(float(aux_loss_weight))
        or float(aux_loss_weight) < 0.0
    ):
        raise RSITrackerError(
            "config.aux_loss_weight must be a non-negative finite float."
        )
    if (
        isinstance(state_dropout, bool)
        or not isinstance(state_dropout, (int, float))
        or not math.isfinite(float(state_dropout))
        or not 0.0 <= float(state_dropout) < 1.0
    ):
        raise RSITrackerError("config.state_dropout must be in [0.0, 1.0).")

    return (
        math.log2(float(hidden_size)),
        float(num_experts),
        math.log10(float(max_lr)),
        float(aux_loss_weight),
        float(state_dropout),
    )


def extract_target_val_log_ppl(receipt: Mapping[str, Any]) -> float:
    validate_rsi_receipt(receipt)
    val_log_ppl = receipt["val_log_ppl"]
    correct = val_log_ppl.get("correct_state")
    target = correct if correct is not None else val_log_ppl.get("no_state")
    if (
        isinstance(target, bool)
        or not isinstance(target, (int, float))
        or not math.isfinite(float(target))
    ):
        raise RSITrackerError("Receipt lacks a finite target val_log_ppl.")
    return float(target)


def extract_features(
    receipt: Mapping[str, Any],
) -> tuple[tuple[float, ...], float]:
    target = extract_target_val_log_ppl(receipt)
    features = extract_config_features(receipt["config"])
    return features, target


def load_rsi_receipts(runs_root: Path) -> list[dict[str, Any]]:
    runs_root = Path(runs_root)
    if not runs_root.exists():
        return []
    if not runs_root.is_dir():
        raise RSITrackerError(f"runs_root is not a directory: {runs_root}")

    receipt_paths = sorted(runs_root.glob(f"rsi_*/{RSI_RECEIPT_FILENAME}"))
    receipts: list[dict[str, Any]] = []
    seen_step_ids: set[str] = set()
    for path in receipt_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RSITrackerError(f"Invalid JSON in {path}.") from exc
        if not isinstance(payload, dict):
            raise RSITrackerError(f"Expected JSON object in {path}.")
        try:
            validate_rsi_receipt(payload)
        except (RSIError, ValueError) as exc:
            raise RSITrackerError(f"Invalid RSI receipt at {path}: {exc}") from exc
        step_id = str(payload["step_id"])
        if step_id in seen_step_ids:
            raise RSITrackerError(f"Duplicate RSI step_id {step_id!r} in {runs_root}.")
        seen_step_ids.add(step_id)
        receipts.append(payload)

    receipts.sort(key=lambda item: str(item["step_id"]))
    return receipts


def validate_proposed_config(config: AuroraLMConfig) -> None:
    if isinstance(config.hidden_size, bool) or config.hidden_size < 16:
        raise RSITrackerError("hidden_size must be at least 16.")
    if isinstance(config.num_attention_heads, bool) or config.num_attention_heads < 1:
        raise RSITrackerError("num_attention_heads must be positive.")
    if config.hidden_size % config.num_attention_heads != 0:
        raise RSITrackerError("hidden_size must be divisible by num_attention_heads.")
    head_dim = config.hidden_size // config.num_attention_heads
    if head_dim % 2 != 0:
        raise RSITrackerError("Attention head_dim must be even for RoPE.")
    if isinstance(config.num_kv_heads, bool) or config.num_kv_heads < 1:
        raise RSITrackerError("num_kv_heads must be positive.")
    if config.num_attention_heads % config.num_kv_heads != 0:
        raise RSITrackerError("num_attention_heads must be divisible by num_kv_heads.")
    if isinstance(config.num_layers, bool) or config.num_layers < 1:
        raise RSITrackerError("num_layers must be positive.")
    if isinstance(config.intermediate_size, bool) or config.intermediate_size < 1:
        raise RSITrackerError("intermediate_size must be positive.")
    if isinstance(config.num_experts, bool) or config.num_experts < 1:
        raise RSITrackerError("Proposed RSI candidate must have num_experts >= 1.")
    if (
        isinstance(config.top_k_experts, bool)
        or not 1 <= config.top_k_experts <= config.num_experts
    ):
        raise RSITrackerError("top_k_experts must be in [1, num_experts].")
    if (
        isinstance(config.max_lr, bool)
        or not math.isfinite(float(config.max_lr))
        or not MAX_LR_BOUNDS[0] <= float(config.max_lr) <= MAX_LR_BOUNDS[1]
    ):
        raise RSITrackerError(
            f"max_lr must be within {MAX_LR_BOUNDS}, got {config.max_lr!r}."
        )
    if (
        isinstance(config.min_lr, bool)
        or not math.isfinite(float(config.min_lr))
        or not 0.0 <= float(config.min_lr) <= float(config.max_lr)
    ):
        raise RSITrackerError("min_lr must be in [0.0, max_lr].")
    if (
        isinstance(config.aux_loss_weight, bool)
        or not math.isfinite(float(config.aux_loss_weight))
        or not AUX_LOSS_WEIGHT_BOUNDS[0]
        <= float(config.aux_loss_weight)
        <= AUX_LOSS_WEIGHT_BOUNDS[1]
    ):
        raise RSITrackerError(
            f"aux_loss_weight must be within {AUX_LOSS_WEIGHT_BOUNDS}, "
            f"got {config.aux_loss_weight!r}."
        )
    if (
        isinstance(config.state_dropout, bool)
        or not math.isfinite(float(config.state_dropout))
        or not STATE_DROPOUT_BOUNDS[0]
        <= float(config.state_dropout)
        <= STATE_DROPOUT_BOUNDS[1]
    ):
        raise RSITrackerError(
            f"state_dropout must be within {STATE_DROPOUT_BOUNDS}, "
            f"got {config.state_dropout!r}."
        )
    if (
        isinstance(config.state_prior_scale, bool)
        or not math.isfinite(float(config.state_prior_scale))
        or float(config.state_prior_scale) < 0.0
    ):
        raise RSITrackerError("state_prior_scale must be non-negative and finite.")


def fit_linear_surrogate(
    receipts: Sequence[Mapping[str, Any]],
    *,
    ridge_alpha: float = 1e-3,
) -> LinearSurrogateFit:
    if not receipts:
        raise RSITrackerError("At least one RSI receipt is required to fit surrogate.")
    if (
        isinstance(ridge_alpha, bool)
        or not isinstance(ridge_alpha, (int, float))
        or not math.isfinite(float(ridge_alpha))
        or float(ridge_alpha) < 0.0
    ):
        raise ValueError("ridge_alpha must be a non-negative finite float.")

    rows: list[tuple[float, ...]] = []
    targets: list[float] = []
    for receipt in receipts:
        feat, target = extract_features(receipt)
        rows.append(feat)
        targets.append(target)

    x_mat = torch.tensor(rows, dtype=torch.float64, device="cpu")
    y_vec = torch.tensor(targets, dtype=torch.float64, device="cpu")

    means = x_mat.mean(dim=0)
    centered_x = x_mat - means
    stds = torch.sqrt((centered_x * centered_x).mean(dim=0))
    active_mask = stds >= 1e-12
    safe_scales = torch.where(active_mask, stds, torch.ones_like(stds))
    z_mat = torch.where(active_mask, centered_x / safe_scales, torch.zeros_like(x_mat))

    y_mean = float(y_vec.mean().item())
    y_centered = y_vec - y_mean

    alpha = float(ridge_alpha)
    if alpha > 0.0:
        gram = z_mat.T @ z_mat + alpha * torch.eye(
            FEATURE_DIM,
            dtype=torch.float64,
            device="cpu",
        )
        rhs = z_mat.T @ y_centered
        try:
            weights_tensor = torch.linalg.solve(gram, rhs)
        except RuntimeError:
            weights_tensor = torch.linalg.lstsq(gram, rhs).solution
    else:
        weights_tensor = torch.linalg.lstsq(z_mat, y_centered).solution

    weights_tensor = torch.where(
        active_mask,
        weights_tensor,
        torch.zeros_like(weights_tensor),
    )
    raw_slopes_tensor = torch.where(
        active_mask,
        weights_tensor / safe_scales,
        torch.zeros_like(weights_tensor),
    )
    raw_intercept = y_mean - float(torch.sum(raw_slopes_tensor * means).item())

    predictions = raw_intercept + x_mat @ raw_slopes_tensor
    residuals = y_vec - predictions
    mse = float((residuals * residuals).mean().item())
    rmse = math.sqrt(max(0.0, mse))
    ss_tot = float(((y_vec - y_mean) ** 2).sum().item())
    ss_res = float((residuals * residuals).sum().item())
    r2 = (
        1.0
        if ss_tot <= 1e-15 and ss_res <= 1e-15
        else (1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 0.0)
    )

    return LinearSurrogateFit(
        sample_count=len(receipts),
        ridge_alpha=alpha,
        feature_names=FEATURE_NAMES,
        feature_means=tuple(float(v) for v in means.tolist()),
        feature_stds=tuple(float(v) for v in stds.tolist()),
        standardized_intercept=y_mean,
        standardized_weights=tuple(float(v) for v in weights_tensor.tolist()),
        raw_intercept=raw_intercept,
        raw_slopes=tuple(float(v) for v in raw_slopes_tensor.tolist()),
        r2=r2,
        rmse=rmse,
    )


def _allowed_rungs(
    base_config: AuroraLMConfig,
    max_hidden_size: int,
) -> list[ComputeLadderRung]:
    rungs = [
        rung for rung in COMPUTE_LADDER_RUNGS if rung.hidden_size <= max_hidden_size
    ]
    base_rung = ComputeLadderRung(
        hidden_size=base_config.hidden_size,
        num_layers=base_config.num_layers,
        num_attention_heads=base_config.num_attention_heads,
        num_kv_heads=base_config.num_kv_heads,
        intermediate_size=base_config.intermediate_size,
        state_hidden_dim=base_config.state_hidden_dim,
    )
    if all(r.hidden_size != base_rung.hidden_size for r in rungs):
        if base_rung.hidden_size <= max_hidden_size:
            rungs.append(base_rung)
    if not rungs:
        rungs.append(base_rung)
    rungs.sort(key=lambda item: item.hidden_size)
    return rungs


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return min(bounds[1], max(bounds[0], value))


def _config_signature(
    config: AuroraLMConfig | Mapping[str, Any],
) -> tuple[int, int, float, float, float]:
    feat = extract_config_features(config)
    return (
        int(round(2.0 ** feat[0])),
        int(round(feat[1])),
        round(feat[2], 5),
        round(feat[3], 6),
        round(feat[4], 5),
    )


def _materialize_candidate(
    base_config: AuroraLMConfig,
    *,
    rung: ComputeLadderRung,
    num_experts: int,
    max_lr: float,
    aux_loss_weight: float,
    state_dropout: float,
) -> AuroraLMConfig:
    clamped_lr = round(_clamp(max_lr, MAX_LR_BOUNDS), 8)
    clamped_min_lr = round(min(clamped_lr, max(1e-6, clamped_lr * 0.1)), 9)
    clamped_aux = round(_clamp(aux_loss_weight, AUX_LOSS_WEIGHT_BOUNDS), 6)
    clamped_dropout = round(_clamp(state_dropout, STATE_DROPOUT_BOUNDS), 4)
    top_k = min(max(1, base_config.top_k_experts), num_experts)
    state_hidden = rung.state_hidden_dim if base_config.state_size > 0 else 0

    candidate = replace(
        base_config,
        hidden_size=rung.hidden_size,
        num_layers=rung.num_layers,
        num_attention_heads=rung.num_attention_heads,
        num_kv_heads=rung.num_kv_heads,
        intermediate_size=rung.intermediate_size,
        state_hidden_dim=state_hidden,
        num_experts=num_experts,
        top_k_experts=top_k,
        max_lr=clamped_lr,
        min_lr=clamped_min_lr,
        aux_loss_weight=clamped_aux,
        state_dropout=clamped_dropout,
    )
    validate_proposed_config(candidate)
    return candidate


def _build_cold_start_design(
    base_config: AuroraLMConfig,
    *,
    rungs: Sequence[ComputeLadderRung],
    seed: int,
    count: int = 16,
) -> list[AuroraLMConfig]:
    valid_experts = [
        e for e in NUM_EXPERTS_CANDIDATES if e >= max(2, base_config.top_k_experts)
    ] or [max(1, base_config.num_experts)]

    anchor_rung = next(
        (r for r in rungs if r.hidden_size == base_config.hidden_size),
        rungs[0],
    )
    anchor = _materialize_candidate(
        base_config,
        rung=anchor_rung,
        num_experts=max(base_config.top_k_experts, base_config.num_experts),
        max_lr=_clamp(base_config.max_lr, MAX_LR_BOUNDS),
        aux_loss_weight=_clamp(base_config.aux_loss_weight, AUX_LOSS_WEIGHT_BOUNDS),
        state_dropout=_clamp(base_config.state_dropout, STATE_DROPOUT_BOUNDS),
    )
    candidates: list[AuroraLMConfig] = [anchor]

    rng = random.Random(seed)
    lr_log_low, lr_log_high = math.log10(1.5e-4), math.log10(1.2e-3)
    aux_low, aux_high = 0.002, 0.05
    drop_low, drop_high = 0.0, 0.20

    # Stratified Latin-hypercube permutations across `count` strata.
    lr_perm = list(range(count))
    aux_perm = list(range(count))
    drop_perm = list(range(count))
    exp_perm = list(range(count))
    rung_perm = list(range(count))
    for perm in (lr_perm, aux_perm, drop_perm, exp_perm, rung_perm):
        rng.shuffle(perm)

    for idx in range(count):
        lr_frac = (lr_perm[idx] + 0.5) / float(count)
        aux_frac = (aux_perm[idx] + 0.5) / float(count)
        drop_frac = (drop_perm[idx] + 0.5) / float(count)

        rung = rungs[rung_perm[idx] % len(rungs)]
        experts = valid_experts[exp_perm[idx] % len(valid_experts)]
        max_lr = 10.0 ** (lr_log_low + lr_frac * (lr_log_high - lr_log_low))
        aux_weight = aux_low + aux_frac * (aux_high - aux_low)
        dropout = drop_low + drop_frac * (drop_high - drop_low)

        candidates.append(
            _materialize_candidate(
                base_config,
                rung=rung,
                num_experts=experts,
                max_lr=max_lr,
                aux_loss_weight=aux_weight,
                state_dropout=dropout,
            )
        )
    return candidates


def _snap_rung(
    target_log2_hidden: float,
    rungs: Sequence[ComputeLadderRung],
) -> ComputeLadderRung:
    return min(
        rungs,
        key=lambda rung: abs(math.log2(float(rung.hidden_size)) - target_log2_hidden),
    )


def _snap_experts(target_experts: float, min_experts: int) -> int:
    valid = [e for e in NUM_EXPERTS_CANDIDATES if e >= min_experts]
    if not valid:
        return min_experts
    return min(valid, key=lambda val: abs(float(val) - target_experts))


def propose_next_candidate(
    receipts: Sequence[Mapping[str, Any]],
    *,
    base_config: AuroraLMConfig = MOE_PILOT,
    max_hidden_size: int | None = None,
    ridge_alpha: float = 1e-3,
    seed: int = 42,
) -> tuple[ProposedCandidate, LinearSurrogateFit | None]:
    if base_config.num_experts < 1:
        raise RSITrackerError(
            "base_config for RSI proposals must be an MoE config (num_experts >= 1)."
        )
    effective_max_hidden = (
        max_hidden_size if max_hidden_size is not None else base_config.hidden_size
    )
    if effective_max_hidden < 16:
        raise ValueError("max_hidden_size must be at least 16.")

    rungs = _allowed_rungs(base_config, effective_max_hidden)
    seen_signatures = {_config_signature(r["config"]) for r in receipts}

    best_receipt: Mapping[str, Any] | None = None
    if receipts:
        best_receipt = min(receipts, key=extract_target_val_log_ppl)

    if len(receipts) < COLD_START_MIN_RECEIPTS:
        surrogate = (
            fit_linear_surrogate(receipts, ridge_alpha=ridge_alpha)
            if receipts
            else None
        )
        design = _build_cold_start_design(
            base_config,
            rungs=rungs,
            seed=seed,
            count=max(16, COLD_START_MIN_RECEIPTS * 3),
        )
        chosen: AuroraLMConfig | None = None
        for candidate in design:
            if _config_signature(candidate) not in seen_signatures:
                chosen = candidate
                break
        if chosen is None:
            chosen = design[-1]
        predicted = surrogate.predict_config(chosen) if surrogate is not None else None
        return (
            ProposedCandidate(
                strategy="cold_start_latin_grid",
                config=chosen,
                features=extract_config_features(chosen),
                predicted_val_log_ppl=predicted,
                reference_step_id=(
                    str(best_receipt["step_id"]) if best_receipt is not None else None
                ),
                receipt_count=len(receipts),
            ),
            surrogate,
        )

    assert best_receipt is not None
    surrogate = fit_linear_surrogate(receipts, ridge_alpha=ridge_alpha)
    best_cfg_map = best_receipt["config"]
    best_features = extract_config_features(best_cfg_map)
    min_experts = max(2, base_config.top_k_experts)

    weights = torch.tensor(surrogate.standardized_weights, dtype=torch.float64)
    weight_norm = float(torch.linalg.norm(weights).item())
    means = surrogate.feature_means
    stds = tuple(s if s >= 1e-12 else 1.0 for s in surrogate.feature_stds)

    pool: list[AuroraLMConfig] = []

    # 1. Negative standardised gradient trust-region steps around best receipt.
    if weight_norm > 1e-12:
        unit_dir = [float(w) / weight_norm for w in surrogate.standardized_weights]
        z_best = [(best_features[i] - means[i]) / stds[i] for i in range(FEATURE_DIM)]
        for step_radius in (0.25, 0.5, 1.0, 1.5, 2.0):
            z_step = [z_best[i] - step_radius * unit_dir[i] for i in range(FEATURE_DIM)]
            raw_step = [means[i] + z_step[i] * stds[i] for i in range(FEATURE_DIM)]
            pool.append(
                _materialize_candidate(
                    base_config,
                    rung=_snap_rung(raw_step[0], rungs),
                    num_experts=_snap_experts(raw_step[1], min_experts),
                    max_lr=10.0 ** raw_step[2],
                    aux_loss_weight=raw_step[3],
                    state_dropout=raw_step[4],
                )
            )

    # 2. Local coordinate & compute-ladder neighbourhood around best receipt.
    best_rung = _snap_rung(best_features[0], rungs)
    best_experts = _snap_experts(best_features[1], min_experts)
    best_lr = 10.0 ** best_features[2]
    best_aux = best_features[3]
    best_drop = best_features[4]

    for rung in rungs:
        pool.append(
            _materialize_candidate(
                base_config,
                rung=rung,
                num_experts=best_experts,
                max_lr=best_lr,
                aux_loss_weight=best_aux,
                state_dropout=best_drop,
            )
        )
    for experts in NUM_EXPERTS_CANDIDATES:
        if experts >= min_experts:
            pool.append(
                _materialize_candidate(
                    base_config,
                    rung=best_rung,
                    num_experts=experts,
                    max_lr=best_lr,
                    aux_loss_weight=best_aux,
                    state_dropout=best_drop,
                )
            )
    for lr_factor in (0.5, 0.75, 1.25, 1.5, 2.0):
        pool.append(
            _materialize_candidate(
                base_config,
                rung=best_rung,
                num_experts=best_experts,
                max_lr=best_lr * lr_factor,
                aux_loss_weight=best_aux,
                state_dropout=best_drop,
            )
        )
    for aux_candidate in (0.002, 0.005, 0.01, 0.02, 0.05, 0.10):
        pool.append(
            _materialize_candidate(
                base_config,
                rung=best_rung,
                num_experts=best_experts,
                max_lr=best_lr,
                aux_loss_weight=aux_candidate,
                state_dropout=best_drop,
            )
        )
    for drop_delta in (-0.05, -0.02, 0.02, 0.05, 0.10):
        pool.append(
            _materialize_candidate(
                base_config,
                rung=best_rung,
                num_experts=best_experts,
                max_lr=best_lr,
                aux_loss_weight=best_aux,
                state_dropout=best_drop + drop_delta,
            )
        )

    # Also include seeded backup points so all-seen neighbourhoods still advance.
    pool.extend(
        _build_cold_start_design(
            base_config,
            rungs=rungs,
            seed=seed + len(receipts),
            count=12,
        )
    )

    unexplored: list[AuroraLMConfig] = []
    local_seen: set[tuple[int, int, float, float, float]] = set()
    for candidate in pool:
        sig = _config_signature(candidate)
        if sig in seen_signatures or sig in local_seen:
            continue
        local_seen.add(sig)
        unexplored.append(candidate)

    ranked_pool = unexplored if unexplored else pool
    best_candidate = min(ranked_pool, key=surrogate.predict_config)
    predicted_ppl = surrogate.predict_config(best_candidate)
    return (
        ProposedCandidate(
            strategy="linear_regression_surrogate",
            config=best_candidate,
            features=extract_config_features(best_candidate),
            predicted_val_log_ppl=predicted_ppl,
            reference_step_id=str(best_receipt["step_id"]),
            receipt_count=len(receipts),
        ),
        surrogate,
    )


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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--ridge-alpha", type=float, default=1e-3)
    parser.add_argument(
        "--max-hidden-size",
        type=int,
        default=MOE_PILOT.hidden_size,
        help="Maximum compute-ladder hidden_size allowed for proposals.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional path to write the JSON tracker report and proposal.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    receipts = load_rsi_receipts(args.runs_root)
    proposal, surrogate = propose_next_candidate(
        receipts,
        base_config=MOE_PILOT,
        max_hidden_size=args.max_hidden_size,
        ridge_alpha=args.ridge_alpha,
        seed=args.seed,
    )
    report: dict[str, Any] = {
        "format_version": TRACKER_REPORT_FORMAT_VERSION,
        "receipt_count": len(receipts),
        "cold_start_threshold": COLD_START_MIN_RECEIPTS,
        "proposal": proposal.to_dict(),
        "surrogate": surrogate.to_dict() if surrogate is not None else None,
    }
    if args.output is not None:
        _atomic_write_json(args.output, report)

    pred_str = (
        f"{proposal.predicted_val_log_ppl:.4f}"
        if proposal.predicted_val_log_ppl is not None
        else "n/a"
    )
    sys.stdout.write(
        f"RSI tracker ({len(receipts)} receipts, strategy={proposal.strategy}): "
        f"hidden={proposal.config.hidden_size} "
        f"experts={proposal.config.num_experts} "
        f"max_lr={proposal.config.max_lr:.2e} "
        f"aux={proposal.config.aux_loss_weight:.4f} "
        f"dropout={proposal.config.state_dropout:.3f} "
        f"pred_val_log_ppl={pred_str}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
