from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path

from auroralm.config import MOE_PILOT, AuroraLMConfig
from auroralm.rsi_step import RSI_RECEIPT_FILENAME, RSI_RECEIPT_FORMAT_VERSION
from auroralm.rsi_tracker import (
    COLD_START_MIN_RECEIPTS,
    COMPUTE_LADDER_RUNGS,
    MAX_LR_BOUNDS,
    STATE_DROPOUT_BOUNDS,
    RSITrackerError,
    extract_config_features,
    extract_target_val_log_ppl,
    fit_linear_surrogate,
    load_rsi_receipts,
    main,
    propose_next_candidate,
    validate_proposed_config,
)
from auroralm.state_schema import SCHEMA_FINGERPRINT, SCHEMA_VERSION
from auroralm.train import STATE_CONDITIONED_MIX_MODE, TRAINING_MODE

_DUMMY_SHA = "a" * 64


def _make_receipt(
    *,
    step_id: str,
    config: AuroraLMConfig,
    target_ppl: float,
    conditioned: bool = True,
) -> dict:
    training_mode = STATE_CONDITIONED_MIX_MODE if conditioned else TRAINING_MODE
    val_log_ppl = (
        {
            "no_state": target_ppl + 0.15,
            "correct_state": target_ppl,
            "shuffled_state": target_ppl + 0.20,
        }
        if conditioned
        else {
            "no_state": target_ppl,
            "correct_state": None,
            "shuffled_state": None,
        }
    )
    return {
        "format_version": RSI_RECEIPT_FORMAT_VERSION,
        "step_id": step_id,
        "seed": 42,
        "git_commit": "0" * 40,
        "schema_version": SCHEMA_VERSION,
        "schema_fingerprint": SCHEMA_FINGERPRINT,
        "training_mode": training_mode,
        "tokenizer_fingerprint": "tok_fp_v1",
        "dataset_manifest_sha256": _DUMMY_SHA,
        "documents_sha256": _DUMMY_SHA,
        "stateful_turns_sha256": _DUMMY_SHA if conditioned else None,
        "readiness_report_sha256": _DUMMY_SHA if conditioned else None,
        "dense_ablation_receipt_sha256": None,
        "config": asdict(config),
        "settings": {
            "max_steps": config.max_steps,
            "batch_size": config.batch_size,
            "max_lr": config.max_lr,
        },
        "completed_steps": config.max_steps,
        "validation_loss": target_ppl + 0.05,
        "val_log_ppl": val_log_ppl,
        "routing_entropy_min": 1.10,
        "routing_entropy_mean": 1.25,
        "expert_load_cv": 0.08,
        "expert_load_min_ratio": 0.10,
        "expert_load_max_ratio": 0.18,
        "candidate_checkpoint": "candidate.pt",
        "candidate_sha256": _DUMMY_SHA,
        "reproduce_command": f"python -m auroralm.rsi_step --step-id {step_id}",
    }


class TestRSITracker(unittest.TestCase):
    def test_exact_recovery_of_synthetic_linear_response_surface(self) -> None:
        true_intercept = 5.25
        true_slopes = (-0.30, -0.04, 0.35, 2.00, 0.75)

        specs = [
            (COMPUTE_LADDER_RUNGS[0], 4, 2e-4, 0.005, 0.00),
            (COMPUTE_LADDER_RUNGS[1], 8, 6e-4, 0.010, 0.05),
            (COMPUTE_LADDER_RUNGS[2], 12, 1.2e-3, 0.025, 0.10),
            (COMPUTE_LADDER_RUNGS[0], 16, 4e-4, 0.050, 0.15),
            (COMPUTE_LADDER_RUNGS[1], 4, 1.5e-3, 0.015, 0.20),
            (COMPUTE_LADDER_RUNGS[2], 8, 1e-4, 0.080, 0.25),
            (COMPUTE_LADDER_RUNGS[3], 16, 8e-4, 0.030, 0.02),
            (COMPUTE_LADDER_RUNGS[4], 6, 3e-4, 0.040, 0.12),
            (COMPUTE_LADDER_RUNGS[0], 12, 9e-4, 0.002, 0.28),
            (COMPUTE_LADDER_RUNGS[2], 4, 5e-4, 0.100, 0.08),
        ]
        receipts = []
        for idx, (rung, experts, lr, aux, drop) in enumerate(specs):
            cfg = replace(
                MOE_PILOT,
                hidden_size=rung.hidden_size,
                num_layers=rung.num_layers,
                num_attention_heads=rung.num_attention_heads,
                num_kv_heads=rung.num_kv_heads,
                intermediate_size=rung.intermediate_size,
                state_hidden_dim=rung.state_hidden_dim,
                num_experts=experts,
                max_lr=lr,
                min_lr=lr * 0.1,
                aux_loss_weight=aux,
                state_dropout=drop,
            )
            feats = extract_config_features(cfg)
            target = true_intercept + sum(f * s for f, s in zip(feats, true_slopes))
            receipts.append(
                _make_receipt(
                    step_id=f"s_{idx:03d}",
                    config=cfg,
                    target_ppl=target,
                    conditioned=(idx % 2 == 0),
                )
            )

        self.assertAlmostEqual(
            extract_target_val_log_ppl(receipts[1]),
            receipts[1]["val_log_ppl"]["no_state"],
        )

        fit = fit_linear_surrogate(receipts, ridge_alpha=0.0)
        self.assertEqual(fit.sample_count, len(specs))
        self.assertAlmostEqual(fit.r2, 1.0, places=11)
        self.assertLess(fit.rmse, 1e-11)
        self.assertAlmostEqual(fit.raw_intercept, true_intercept, places=9)
        for recovered, expected in zip(fit.raw_slopes, true_slopes):
            self.assertAlmostEqual(recovered, expected, places=9)

    def test_singular_matrix_stability_under_collinearity_and_constant_columns(
        self,
    ) -> None:
        receipts = []
        for idx in range(8):
            drop = 0.02 * idx
            # Exact collinearity: aux_loss_weight = 0.5 * state_dropout + 0.01
            # Constant column: hidden_size fixed at 256
            aux = 0.5 * drop + 0.01
            lr = 1e-4 * (idx + 1)
            experts = 4 if idx % 2 == 0 else 8
            cfg = replace(
                MOE_PILOT,
                hidden_size=256,
                num_experts=experts,
                max_lr=lr,
                min_lr=lr * 0.1,
                aux_loss_weight=aux,
                state_dropout=drop,
            )
            feats = extract_config_features(cfg)
            target = 4.0 - 0.05 * feats[1] + 0.2 * feats[2] + 1.0 * feats[4]
            receipts.append(
                _make_receipt(
                    step_id=f"collinear_{idx:02d}",
                    config=cfg,
                    target_ppl=target,
                )
            )

        for alpha in (0.0, 1e-3, 1e-1):
            fit = fit_linear_surrogate(receipts, ridge_alpha=alpha)
            self.assertEqual(fit.raw_slopes[0], 0.0)
            self.assertEqual(fit.standardized_weights[0], 0.0)
            self.assertTrue(all(math.isfinite(w) for w in fit.standardized_weights))
            self.assertTrue(all(math.isfinite(b) for b in fit.raw_slopes))
            self.assertTrue(math.isfinite(fit.raw_intercept))

        ols_fit = fit_linear_surrogate(receipts, ridge_alpha=0.0)
        self.assertLess(ols_fit.rmse, 1e-11)

    def test_cold_start_design_and_surrogate_guided_ladder_proposal(self) -> None:
        receipts: list[dict] = []
        seen_configs = []

        # Cold start for n = 0 .. 6 (< d + 2 = 7).
        for step in range(COLD_START_MIN_RECEIPTS):
            proposal, surrogate = propose_next_candidate(
                receipts,
                base_config=MOE_PILOT,
                max_hidden_size=768,
                seed=99,
            )
            self.assertEqual(proposal.strategy, "cold_start_latin_grid")
            validate_proposed_config(proposal.config)
            if step == 0:
                self.assertIsNone(surrogate)
                self.assertEqual(proposal.config.hidden_size, MOE_PILOT.hidden_size)
                self.assertEqual(proposal.config.num_experts, MOE_PILOT.num_experts)
            else:
                self.assertIsNotNone(surrogate)

            # Determinism: repeating the same call returns the identical candidate.
            repeat_proposal, _ = propose_next_candidate(
                receipts,
                base_config=MOE_PILOT,
                max_hidden_size=768,
                seed=99,
            )
            self.assertEqual(proposal.config, repeat_proposal.config)

            feats = extract_config_features(proposal.config)
            synthetic_ppl = (
                6.5
                - 0.35 * feats[0]  # rewards larger hidden_size along ladder
                - 0.03 * feats[1]  # rewards more experts
                + 0.20 * feats[2]  # rewards lower max_lr
                + 1.00 * feats[3]  # rewards smaller aux_loss_weight
                + 0.40 * feats[4]  # rewards lower state_dropout
            )
            seen_configs.append(proposal.config)
            receipts.append(
                _make_receipt(
                    step_id=f"step_{step:03d}",
                    config=proposal.config,
                    target_ppl=synthetic_ppl,
                )
            )

        self.assertEqual(len({asdict(c).__repr__() for c in seen_configs}), 7)

        # At n = 7 receipts, tracker switches to regression-guided proposal.
        guided_proposal, guided_fit = propose_next_candidate(
            receipts,
            base_config=MOE_PILOT,
            max_hidden_size=768,
            ridge_alpha=1e-4,
            seed=99,
        )
        self.assertEqual(guided_proposal.strategy, "linear_regression_surrogate")
        self.assertIsNotNone(guided_fit)
        assert guided_fit is not None
        validate_proposed_config(guided_proposal.config)
        best_observed_ppl = min(extract_target_val_log_ppl(r) for r in receipts)
        assert guided_proposal.predicted_val_log_ppl is not None
        self.assertLess(guided_proposal.predicted_val_log_ppl, best_observed_ppl)

    def test_validate_proposed_config_enforces_all_safety_bounds(self) -> None:
        validate_proposed_config(MOE_PILOT)

        invalid_variants = [
            replace(MOE_PILOT, hidden_size=250, num_attention_heads=8),
            replace(MOE_PILOT, hidden_size=24, num_attention_heads=8),  # head_dim=3
            replace(MOE_PILOT, num_attention_heads=8, num_kv_heads=3),
            replace(MOE_PILOT, num_experts=0),
            replace(MOE_PILOT, num_experts=2, top_k_experts=3),
            replace(MOE_PILOT, max_lr=MAX_LR_BOUNDS[0] * 0.1),
            replace(MOE_PILOT, max_lr=MAX_LR_BOUNDS[1] * 2.0),
            replace(MOE_PILOT, state_dropout=STATE_DROPOUT_BOUNDS[1] + 0.05),
        ]
        for bad_cfg in invalid_variants:
            with self.assertRaises(RSITrackerError):
                validate_proposed_config(bad_cfg)

    def test_load_receipts_and_cli_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runs_root = root / "runs"
            for idx in range(3):
                step_dir = runs_root / f"rsi_00{idx}"
                step_dir.mkdir(parents=True)
                cfg = replace(MOE_PILOT, num_experts=4 + 2 * idx)
                receipt = _make_receipt(
                    step_id=f"00{idx}",
                    config=cfg,
                    target_ppl=3.8 - 0.1 * idx,
                )
                (step_dir / RSI_RECEIPT_FILENAME).write_text(
                    json.dumps(receipt, indent=2) + "\n",
                    encoding="utf-8",
                )

            loaded = load_rsi_receipts(runs_root)
            self.assertEqual([r["step_id"] for r in loaded], ["000", "001", "002"])

            out_path = root / "proposal_report.json"
            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                exit_code = main(
                    [
                        "--runs-root",
                        str(runs_root),
                        "--max-hidden-size",
                        "512",
                        "--output",
                        str(out_path),
                    ]
                )
            self.assertEqual(exit_code, 0)
            self.assertIn("RSI tracker (3 receipts", stdout_buf.getvalue())
            report = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(report["receipt_count"], 3)
            self.assertEqual(
                report["proposal"]["strategy"],
                "cold_start_latin_grid",
            )


if __name__ == "__main__":
    unittest.main()
