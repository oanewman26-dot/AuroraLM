from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from auroralm.config import (
    ACTIVATION_CEILING,
    REGULATOR_NAMES,
    AuroraLMConfig,
)
from auroralm.dataset import (
    SYNTHETIC_ALIGNMENT_QUALITY,
    SYNTHETIC_ROLLOUT_SOURCE,
    SYNTHETIC_ROLLOUTS_FILENAME,
)
from auroralm.readiness_gate import (
    AUDIT_FORMAT_VERSION,
    BLIND_SEED,
    QUALITATIVE_FILES,
    SCORECARD_FORMAT_VERSION,
    SEMANTIC_CRITERIA,
    evaluate_state_material_gate,
)
from auroralm.rsi_step import (
    CANDIDATE_CHECKPOINT_FILENAME,
    RSI_RECEIPT_FILENAME,
    RSIError,
    main,
    run_rsi_step,
    validate_rsi_receipt,
    validate_step_id,
)
from auroralm.state_schema import (
    EMOTION_COUNT,
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    STATE_SOURCE,
)
from auroralm.tokenizer import AuroraTokenizer
from auroralm.train import (
    MODEL_CONFIG_PRESETS,
    STATE_CONDITIONED_MIX_MODE,
    TRAINING_MODE,
    ContractError,
    TrainingSettings,
    sha256_file,
)

PRIVATE_SENTINEL_DOC = "PRIVATE_CORPUS_SENTINEL_99481"
PRIVATE_SENTINEL_TURN = "PRIVATE_TURN_SENTINEL_77213"


def _descriptor(path: Path) -> dict[str, int | str]:
    payload = path.read_bytes()
    return {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _tiny_moe_config() -> AuroraLMConfig:
    return AuroraLMConfig(
        name="test_rsi_moe",
        vocab_size=280,
        context_length=16,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        num_kv_heads=1,
        intermediate_size=32,
        state_size=8,
        state_hidden_dim=16,
        state_dropout=0.05,
        num_experts=4,
        top_k_experts=2,
        expert_capacity_factor=1.0,
        aux_loss_weight=0.02,
        router_z_loss_weight=0.002,
        state_prior_scale=0.0,
        max_lr=5e-3,
        min_lr=1e-3,
        warmup_steps=0,
        max_steps=3,
        batch_size=1,
        gradient_clip=1.0,
        checkpoint_every=3,
    )


def _tiny_settings(**overrides) -> TrainingSettings:
    base = TrainingSettings(
        max_steps=3,
        batch_size=1,
        gradient_accumulation=1,
        max_lr=5e-3,
        min_lr=1e-3,
        warmup_steps=0,
        weight_decay=0.01,
        gradient_clip=1.0,
        seed=77,
        amp="none",
        deterministic=True,
        max_train_documents=None,
        max_validation_documents=None,
        training_mode=STATE_CONDITIONED_MIX_MODE,
        state_mix_ratio=0.50,
    )
    return replace(base, **overrides)


def _stateful_row(
    *,
    split: str,
    session_id: str,
    timestamp: str,
    variant: int,
) -> dict:
    values = [0.0] * EMOTION_COUNT
    values[variant] = ACTIVATION_CEILING * 0.8
    regulators = {name: 0.15 for name in REGULATOR_NAMES}
    regulators["dominant_valence"] = 0.4 if variant == 0 else -0.4
    output_text = (
        f"Calm observation {PRIVATE_SENTINEL_TURN}."
        if variant == 0
        else f"Focused observation {PRIVATE_SENTINEL_TURN}."
    )
    return {
        "format_version": 1,
        "record_id": f"{split}-{session_id}",
        "split": split,
        "source": "aurora_session_logger",
        "session_id": session_id,
        "turn": 1,
        "timestamp": timestamp,
        "input_text": "Status check.",
        "output_text": output_text,
        "expressed": True,
        "alignment_quality": "exact_turn_capture",
        "aurora_state": {
            "schema_version": SCHEMA_VERSION,
            "schema_fingerprint": SCHEMA_FINGERPRINT,
            "captured_at": timestamp,
            "source": STATE_SOURCE,
            "values": values,
        },
        "regulators": regulators,
    }


def _write_rsi_fixture(root: Path) -> tuple[Path, Path, AuroraLMConfig, Path]:
    dataset_dir = root / "dataset"
    tokenizer_dir = root / "tokenizer"
    dataset_dir.mkdir(parents=True)

    texts = [
        f"Aurora tracks coherence and entropy {PRIVATE_SENTINEL_DOC}.",
        f"Calm deterministic routing across experts {PRIVATE_SENTINEL_TURN}.",
        "Tokens flow through causal attention blocks cleanly.",
    ] * 25
    tokenizer = AuroraTokenizer.train(
        texts,
        vocab_size=280,
        min_frequency=1,
        show_progress=False,
        length=len(texts),
    )
    tokenizer.save(tokenizer_dir)
    _write_json(
        tokenizer_dir / "training_manifest.json",
        {
            "artifact": {
                "fingerprint": tokenizer.fingerprint,
                "tokenizer_json": _descriptor(tokenizer_dir / "tokenizer.json"),
            }
        },
    )

    doc_rows = []
    for split, count in (("train", 4), ("validation", 3)):
        for idx in range(count):
            doc_rows.append(
                {
                    "format_version": 1,
                    "record_id": f"{split}-{idx}",
                    "split": split,
                    "text": (
                        f"{split} text {idx} {PRIVATE_SENTINEL_DOC}. "
                        "Aurora studies sparse routing dynamics. "
                    )
                    * 5,
                }
            )
    documents_path = dataset_dir / "documents.jsonl"
    documents_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in doc_rows),
        encoding="utf-8",
    )

    stateful_rows = [
        _stateful_row(
            split="train",
            session_id="s-train-0",
            timestamp="2026-11-20T00:00:01+00:00",
            variant=0,
        ),
        _stateful_row(
            split="train",
            session_id="s-train-1",
            timestamp="2026-11-20T00:00:02+00:00",
            variant=1,
        ),
        _stateful_row(
            split="validation",
            session_id="s-val-0",
            timestamp="2026-11-20T00:00:03+00:00",
            variant=0,
        ),
        _stateful_row(
            split="validation",
            session_id="s-val-1",
            timestamp="2026-11-20T00:00:04+00:00",
            variant=1,
        ),
    ]
    stateful_path = dataset_dir / "stateful_turns.jsonl"
    stateful_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in stateful_rows),
        encoding="utf-8",
    )
    _write_json(
        dataset_dir / "manifest.json",
        {
            "outputs": {
                "documents.jsonl": _descriptor(documents_path),
                "stateful_turns.jsonl": _descriptor(stateful_path),
            }
        },
    )

    gate_2 = evaluate_state_material_gate(
        dataset_dir=dataset_dir,
        activation_ceiling=ACTIVATION_CEILING,
    )
    assert gate_2["status"] == "PASS", gate_2
    report_path = root / "readiness_report.json"
    _write_json(
        report_path,
        {
            "format_version": AUDIT_FORMAT_VERSION,
            "test": "pre_state_conditioning_two_gate_readiness",
            "gate_1": {
                "gate": "base_model_readiness",
                "status": "PASS",
            },
            "gate_2": gate_2,
            "decision": {
                "state_ablation_authorised": True,
                "state_conditioned_training_authorised": True,
                "dense_base_pretraining_only": False,
                "status": "PASS",
            },
        },
    )
    return dataset_dir, tokenizer_dir, _tiny_moe_config(), report_path


def _write_mock_base_runs(root: Path, *, complete: bool) -> tuple[Path, Path, Path]:
    baseline_dir = root / "base_baseline"
    candidate_dir = root / "base_candidate"
    baseline_dir.mkdir(parents=True)
    candidate_dir.mkdir(parents=True)

    _write_json(candidate_dir / "run_config.json", {"settings": {"max_steps": 5}})
    _write_json(
        candidate_dir / "latest.json",
        {"completed_steps": 5 if complete else 2},
    )
    baseline_metrics = [{"step": step, "validation_loss": 4.50} for step in range(1, 6)]
    candidate_metrics = [
        {"step": step, "validation_loss": 3.80} for step in range(1, 6)
    ]
    (baseline_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in baseline_metrics),
        encoding="utf-8",
    )
    (candidate_dir / "metrics.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in candidate_metrics),
        encoding="utf-8",
    )

    prompt_items = [
        {"name": "p1", "prompt": "Aurora", "text": "continues"},
    ]
    for _, (base_name, cand_name) in QUALITATIVE_FILES.items():
        _write_json(baseline_dir / base_name, {"results": prompt_items})
        _write_json(candidate_dir / cand_name, {"results": prompt_items})

    scorecard_path = root / "completed_scorecard.json"
    full_scores = {criterion: 3.5 for criterion in SEMANTIC_CRITERIA}
    _write_json(
        scorecard_path,
        {
            "format_version": SCORECARD_FORMAT_VERSION,
            "blind_seed": BLIND_SEED,
            "review_status": "complete",
            "items": [
                {
                    "id": f"{decoding}:p1",
                    "decoding": decoding,
                    "prompt": "Aurora",
                    "continuation_a": "continues",
                    "continuation_b": "continues",
                    "scores": {"a": full_scores, "b": full_scores},
                }
                for decoding in ("sampled", "conservative")
            ],
        },
    )
    return candidate_dir, baseline_dir, scorecard_path


class TestRSIStep(unittest.TestCase):
    def test_step_id_validation_rejects_unsafe_identifiers(self) -> None:
        self.assertEqual(validate_step_id("0001_moe_pilot"), "0001_moe_pilot")
        for invalid in ("", "../escape", "a/b", "-bad", ".hidden", "has space"):
            with self.assertRaises(ValueError):
                validate_step_id(invalid)

    def test_run_rsi_step_emits_atomic_candidate_and_privacy_safe_receipt(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, moe_config, report_path = _write_rsi_fixture(
                root
            )
            runs_root = root / "runs"
            settings = _tiny_settings()

            receipt_a = run_rsi_step(
                step_id="step_0001",
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                runs_root=runs_root,
                model_config=moe_config,
                settings=settings,
                device=torch.device("cpu"),
                device_arg="cpu",
                eval_every=1,
                eval_batches=2,
                checkpoint_every=3,
                readiness_report_path=report_path,
            )
            validate_rsi_receipt(receipt_a)

            step_dir = runs_root / "rsi_step_0001"
            candidate_path = step_dir / CANDIDATE_CHECKPOINT_FILENAME
            receipt_path = step_dir / RSI_RECEIPT_FILENAME
            self.assertTrue(candidate_path.is_file())
            self.assertTrue(receipt_path.is_file())
            self.assertEqual(
                sha256_file(candidate_path),
                receipt_a["candidate_sha256"],
            )

            raw_receipt_text = receipt_path.read_text(encoding="utf-8")
            self.assertNotIn(PRIVATE_SENTINEL_DOC, raw_receipt_text)
            self.assertNotIn(PRIVATE_SENTINEL_TURN, raw_receipt_text)

            parsed_receipt = json.loads(raw_receipt_text)
            self.assertEqual(parsed_receipt, receipt_a)
            self.assertEqual(receipt_a["schema_version"], SCHEMA_VERSION)
            self.assertEqual(receipt_a["schema_fingerprint"], SCHEMA_FINGERPRINT)
            self.assertEqual(receipt_a["config"]["num_experts"], 4)
            self.assertEqual(receipt_a["config"]["max_lr"], settings.max_lr)
            self.assertIn("auroralm.rsi_step", receipt_a["reproduce_command"])
            self.assertGreater(receipt_a["routing_entropy_mean"], 0.0)
            self.assertLessEqual(
                receipt_a["routing_entropy_min"],
                receipt_a["routing_entropy_mean"] + 1e-9,
            )

            # Immutability: reusing an existing step_id fails closed.
            with self.assertRaisesRegex(RSIError, "already exists"):
                run_rsi_step(
                    step_id="step_0001",
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    runs_root=runs_root,
                    model_config=moe_config,
                    settings=settings,
                    device=torch.device("cpu"),
                    readiness_report_path=report_path,
                )

            # Determinism: identical seed and config yield identical metrics & weights.
            receipt_b = run_rsi_step(
                step_id="step_0002",
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                runs_root=runs_root,
                model_config=moe_config,
                settings=settings,
                device=torch.device("cpu"),
                device_arg="cpu",
                eval_every=1,
                eval_batches=2,
                checkpoint_every=3,
                readiness_report_path=report_path,
            )
            self.assertEqual(receipt_a["val_log_ppl"], receipt_b["val_log_ppl"])
            self.assertEqual(
                receipt_a["routing_entropy_min"],
                receipt_b["routing_entropy_min"],
            )
            self.assertEqual(
                receipt_a["routing_entropy_mean"],
                receipt_b["routing_entropy_mean"],
            )
            self.assertEqual(receipt_a["expert_load_cv"], receipt_b["expert_load_cv"])

    def test_live_readiness_audit_and_fail_closed_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, moe_config, report_path = _write_rsi_fixture(
                root
            )
            runs_root = root / "runs"
            settings = _tiny_settings()

            # Dense config rejected by RSI runner.
            with self.assertRaisesRegex(RSIError, "sparse MoE"):
                run_rsi_step(
                    step_id="dense_attempt",
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    runs_root=runs_root,
                    model_config=replace(moe_config, num_experts=0),
                    settings=settings,
                    device=torch.device("cpu"),
                    readiness_report_path=report_path,
                )

            # Incomplete Gate 1 base run blocks via live run_readiness_audit()
            # before creating step_dir.
            bad_cand, base_run, scorecard = _write_mock_base_runs(
                root / "incomplete_gate1",
                complete=False,
            )
            with self.assertRaisesRegex(ContractError, "blocked state-conditioned"):
                run_rsi_step(
                    step_id="blocked_step",
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    runs_root=runs_root,
                    model_config=moe_config,
                    settings=settings,
                    device=torch.device("cpu"),
                    base_candidate_run=bad_cand,
                    base_baseline_run=base_run,
                    scorecard_path=scorecard,
                )
            self.assertFalse((runs_root / "rsi_blocked_step").exists())

            # Passing Gate 1 + Gate 2 via live run_readiness_audit() succeeds.
            good_cand, good_base, good_scorecard = _write_mock_base_runs(
                root / "passing_gate1",
                complete=True,
            )
            live_receipt = run_rsi_step(
                step_id="live_audit_step",
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                runs_root=runs_root,
                model_config=moe_config,
                settings=settings,
                device=torch.device("cpu"),
                eval_every=1,
                eval_batches=2,
                base_candidate_run=good_cand,
                base_baseline_run=good_base,
                scorecard_path=good_scorecard,
            )
            self.assertIsNotNone(live_receipt["readiness_report_sha256"])
            self.assertTrue(
                (runs_root / "rsi_live_audit_step" / "readiness_report.json").is_file()
            )

    def test_cli_main_runs_end_to_end_without_print(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, moe_config, _ = _write_rsi_fixture(root)
            runs_root = root / "runs"
            stdout_buf = io.StringIO()

            with (
                patch.dict(MODEL_CONFIG_PRESETS, {"moe_pilot": moe_config}),
                redirect_stdout(stdout_buf),
            ):
                exit_code = main(
                    [
                        "--step-id",
                        "cli_0001",
                        "--runs-root",
                        str(runs_root),
                        "--dataset-dir",
                        str(dataset_dir),
                        "--tokenizer-dir",
                        str(tokenizer_dir),
                        "--model-config",
                        "moe_pilot",
                        "--training-mode",
                        TRAINING_MODE,
                        "--device",
                        "cpu",
                        "--amp",
                        "none",
                        "--max-steps",
                        "2",
                        "--batch-size",
                        "1",
                        "--max-lr",
                        "0.004",
                        "--min-lr",
                        "0.001",
                        "--warmup-steps",
                        "0",
                        "--eval-every",
                        "1",
                        "--eval-batches",
                        "2",
                        "--checkpoint-every",
                        "2",
                        "--seed",
                        "19",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn("RSI step cli_0001 complete:", stdout_buf.getvalue())
            receipt = json.loads(
                (runs_root / "rsi_cli_0001" / RSI_RECEIPT_FILENAME).read_text(
                    encoding="utf-8"
                )
            )
            validate_rsi_receipt(receipt)
            self.assertIsNone(receipt["val_log_ppl"]["correct_state"])

    def test_rsi_step_ablates_zero_vs_nonzero_distill_mix_ratio_on_same_manifest(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, moe_config, report_path = _write_rsi_fixture(
                root
            )
            synth_rows = []
            for idx in range(2):
                row = _stateful_row(
                    split="train",
                    session_id=f"synth-{idx}",
                    timestamp=f"2026-12-06T01:00:0{idx + 1}+00:00",
                    variant=idx,
                )
                row["source"] = SYNTHETIC_ROLLOUT_SOURCE
                row["alignment_quality"] = SYNTHETIC_ALIGNMENT_QUALITY
                row["aurora_state"]["source"] = SYNTHETIC_ROLLOUT_SOURCE
                synth_rows.append(row)
            synth_path = dataset_dir / SYNTHETIC_ROLLOUTS_FILENAME
            synth_path.write_text(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in synth_rows),
                encoding="utf-8",
            )
            manifest = json.loads(
                (dataset_dir / "manifest.json").read_text(encoding="utf-8")
            )
            manifest["outputs"][SYNTHETIC_ROLLOUTS_FILENAME] = _descriptor(synth_path)
            _write_json(dataset_dir / "manifest.json", manifest)

            runs_root = root / "runs"
            r0 = run_rsi_step(
                step_id="distill_00",
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                runs_root=runs_root,
                model_config=moe_config,
                settings=_tiny_settings(
                    max_steps=4,
                    state_mix_ratio=0.25,
                    distill_mix_ratio=0.0,
                ),
                device=torch.device("cpu"),
                eval_every=2,
                eval_batches=2,
                readiness_report_path=report_path,
            )
            r20 = run_rsi_step(
                step_id="distill_20",
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                runs_root=runs_root,
                model_config=moe_config,
                settings=_tiny_settings(
                    max_steps=4,
                    state_mix_ratio=0.25,
                    distill_mix_ratio=0.20,
                ),
                device=torch.device("cpu"),
                eval_every=2,
                eval_batches=2,
                readiness_report_path=report_path,
            )
            validate_rsi_receipt(r0)
            validate_rsi_receipt(r20)
            self.assertIsNone(r0["synthetic_rollouts_sha256"])
            self.assertEqual(r20["synthetic_rollouts_sha256"], sha256_file(synth_path))
            self.assertIn("--distill-mix-ratio 0.2", r20["reproduce_command"])
            self.assertEqual(
                r0["dataset_manifest_sha256"],
                r20["dataset_manifest_sha256"],
            )


if __name__ == "__main__":
    unittest.main()
