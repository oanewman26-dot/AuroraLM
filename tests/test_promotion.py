from __future__ import annotations

import hashlib
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import torch

from auroralm.config import ACTIVATION_CEILING, REGULATOR_NAMES, AuroraLMConfig
from auroralm.inference import _current_runtime_contract
from auroralm.NN import AuroraLM
from auroralm.promotion import (
    CHAMPION_CHECKPOINT_FILENAME,
    PromotionError,
    main,
    promote_if_qualified,
)
from auroralm.readiness_gate import (
    AUDIT_FORMAT_VERSION,
    evaluate_state_material_gate,
)
from auroralm.rsi_step import RSI_RECEIPT_FORMAT_VERSION, run_rsi_step
from auroralm.state_schema import (
    EMOTION_COUNT,
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    STATE_SOURCE,
)
from auroralm.tokenizer import AuroraTokenizer
from auroralm.train import (
    CHECKPOINT_FORMAT_VERSION,
    STATE_CONDITIONED_MIX_MODE,
    TrainingSettings,
    sha256_file,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _tiny_moe_config() -> AuroraLMConfig:
    return AuroraLMConfig(
        name="promo_moe_tiny",
        vocab_size=280,
        context_length=16,
        hidden_size=16,
        num_layers=2,
        num_attention_heads=2,
        num_kv_heads=1,
        intermediate_size=32,
        state_size=8,
        state_hidden_dim=16,
        num_experts=4,
        top_k_experts=2,
        max_lr=1e-2,
        min_lr=2e-3,
        warmup_steps=0,
        max_steps=12,
        batch_size=1,
        checkpoint_every=12,
    )


def _build_tokenizer(root: Path) -> tuple[Path, AuroraTokenizer]:
    tokenizer_dir = root / "tokenizer"
    texts = [
        "Aurora evaluates candidate checkpoints cleanly.",
        "The garden is calm and peaceful.",
        "Bright stars illuminate the sky.",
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
                "tokenizer_json": {
                    "bytes": (tokenizer_dir / "tokenizer.json").stat().st_size,
                    "sha256": _sha256(tokenizer_dir / "tokenizer.json"),
                },
            }
        },
    )
    return tokenizer_dir, tokenizer


def _write_candidate_bundle(
    step_dir: Path,
    *,
    step_id: str,
    config: AuroraLMConfig,
    tokenizer_fingerprint: str,
    correct_ppl: float = 3.10,
    shuffled_ppl: float = 3.45,
    no_state_ppl: float = 3.35,
    routing_entropy_min: float = 0.95,
    expert_load_min_ratio: float = 0.15,
    dataset_sha: str = "1" * 64,
    documents_sha: str = "2" * 64,
    stateful_sha: str = "3" * 64,
    schema_version: str = SCHEMA_VERSION,
    inject_nan: bool = False,
    seed: int = 101,
) -> tuple[Path, Path, dict]:
    step_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = AuroraLM(config)
    model_state = model.state_dict()
    if inject_nan:
        first_key = next(iter(model_state))
        model_state[first_key] = model_state[first_key].clone()
        model_state[first_key].view(-1)[0] = float("nan")

    ckpt_payload = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "completed_steps": config.max_steps,
        "contract": {
            "runtime_contract": _current_runtime_contract(),
            "model_config": asdict(config),
            "contracts": {
                "training_mode": STATE_CONDITIONED_MIX_MODE,
                "tokenizer_fingerprint": tokenizer_fingerprint,
                "state_schema_version": schema_version,
                "state_schema_fingerprint": SCHEMA_FINGERPRINT,
            },
        },
        "model_state": model_state,
    }
    candidate_path = step_dir / "candidate.pt"
    torch.save(ckpt_payload, candidate_path)
    candidate_sha = sha256_file(candidate_path)

    receipt = {
        "format_version": RSI_RECEIPT_FORMAT_VERSION,
        "step_id": step_id,
        "seed": seed,
        "git_commit": "a" * 40,
        "schema_version": schema_version,
        "schema_fingerprint": SCHEMA_FINGERPRINT,
        "training_mode": STATE_CONDITIONED_MIX_MODE,
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "dataset_manifest_sha256": dataset_sha,
        "documents_sha256": documents_sha,
        "stateful_turns_sha256": stateful_sha,
        "readiness_report_sha256": "4" * 64,
        "dense_ablation_receipt_sha256": None,
        "config": asdict(config),
        "settings": {"max_steps": config.max_steps},
        "completed_steps": config.max_steps,
        "validation_loss": no_state_ppl,
        "val_log_ppl": {
            "no_state": no_state_ppl,
            "correct_state": correct_ppl,
            "shuffled_state": shuffled_ppl,
        },
        "routing_entropy_min": routing_entropy_min,
        "routing_entropy_mean": routing_entropy_min + 0.1,
        "expert_load_cv": 0.10,
        "expert_load_min_ratio": expert_load_min_ratio,
        "expert_load_max_ratio": 0.35,
        "candidate_checkpoint": "candidate.pt",
        "candidate_sha256": candidate_sha,
        "reproduce_command": f"python -m auroralm.rsi_step --step-id {step_id}",
    }
    receipt_path = step_dir / "rsi_receipt.json"
    _write_json(receipt_path, receipt)
    return receipt_path, candidate_path, receipt


class TestPromotionGate(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.tokenizer_dir, self.tokenizer = _build_tokenizer(self.root)
        self.config = _tiny_moe_config()
        self.champion_manifest = self.root / "runs" / "champion" / "champion.json"

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_atomic_inaugural_promotion_and_qualified_upgrade(self) -> None:
        r1_path, _, r1 = _write_candidate_bundle(
            self.root / "runs" / "rsi_0001",
            step_id="0001",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            correct_ppl=3.200,
            seed=11,
        )
        first = promote_if_qualified(
            r1_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
            epsilon=1e-3,
        )
        self.assertTrue(first.promoted)
        self.assertIsNone(first.incumbent_sha256)
        champion_pt = self.champion_manifest.parent / CHAMPION_CHECKPOINT_FILENAME
        self.assertTrue(champion_pt.is_file())
        self.assertEqual(sha256_file(champion_pt), r1["candidate_sha256"])

        manifest_1 = json.loads(self.champion_manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest_1["source_step_id"], "0001")
        self.assertIsNone(manifest_1["previous_champion_sha256"])

        # Upgrade candidate beats 3.200 by 0.050 > epsilon (0.001).
        r2_path, _, r2 = _write_candidate_bundle(
            self.root / "runs" / "rsi_0002",
            step_id="0002",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            correct_ppl=3.150,
            seed=22,
        )
        second = promote_if_qualified(
            r2_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
            epsilon=1e-3,
        )
        self.assertTrue(second.promoted)
        self.assertEqual(second.incumbent_sha256, r1["candidate_sha256"])
        self.assertEqual(sha256_file(champion_pt), r2["candidate_sha256"])

        manifest_2 = json.loads(self.champion_manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest_2["source_step_id"], "0002")
        self.assertEqual(
            manifest_2["previous_champion_sha256"],
            r1["candidate_sha256"],
        )

    def test_rejects_insufficient_epsilon_and_mismatched_dataset_hash(self) -> None:
        r1_path, _, r1 = _write_candidate_bundle(
            self.root / "runs" / "rsi_base",
            step_id="base",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            correct_ppl=3.000,
        )
        self.assertTrue(
            promote_if_qualified(
                r1_path,
                self.champion_manifest,
                tokenizer_dir=self.tokenizer_dir,
                epsilon=1e-3,
            ).promoted
        )
        champion_pt = self.champion_manifest.parent / CHAMPION_CHECKPOINT_FILENAME

        # Improvement is only 0.0004 < epsilon=0.001 -> rejected.
        marginal_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_marginal",
            step_id="marginal",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            correct_ppl=2.9996,
            seed=12,
        )
        marginal_dec = promote_if_qualified(
            marginal_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
            epsilon=1e-3,
        )
        self.assertFalse(marginal_dec.promoted)
        self.assertEqual(marginal_dec.gates["perplexity"]["status"], "FAIL")
        self.assertEqual(sha256_file(champion_pt), r1["candidate_sha256"])

        # Mismatched dataset_manifest_sha256 -> rejected even with much lower ppl.
        drifted_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_drifted_data",
            step_id="drifted_data",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            correct_ppl=2.100,
            dataset_sha="f" * 64,
            seed=13,
        )
        drifted_dec = promote_if_qualified(
            drifted_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
            epsilon=1e-3,
        )
        self.assertFalse(drifted_dec.promoted)
        self.assertEqual(drifted_dec.gates["perplexity"]["status"], "FAIL")
        self.assertTrue(
            any("dataset_manifest_sha256" in reason for reason in drifted_dec.reasons)
        )
        self.assertEqual(sha256_file(champion_pt), r1["candidate_sha256"])

    def test_rejects_collapsed_entropy_dead_expert_and_bad_state_ablation(
        self,
    ) -> None:
        # 1. Collapsed single-expert routing entropy (< 0.35 * ln(4) ~= 0.4852).
        collapsed_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_collapsed",
            step_id="collapsed",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            routing_entropy_min=0.35 * math.log(4.0) - 0.05,
        )
        collapsed_dec = promote_if_qualified(
            collapsed_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
        )
        self.assertFalse(collapsed_dec.promoted)
        self.assertEqual(
            collapsed_dec.gates["routing_anti_collapse"]["status"],
            "FAIL",
        )
        self.assertFalse(self.champion_manifest.exists())

        # 2. Dead expert with zero validation load.
        dead_exp_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_dead_expert",
            step_id="dead_expert",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            expert_load_min_ratio=0.0,
        )
        dead_dec = promote_if_qualified(
            dead_exp_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
        )
        self.assertFalse(dead_dec.promoted)
        self.assertEqual(dead_dec.gates["routing_anti_collapse"]["status"], "FAIL")

        # 3. State conditioning regression (correct_state >= shuffled_state).
        bad_state_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_bad_state",
            step_id="bad_state",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            correct_ppl=3.40,
            shuffled_ppl=3.35,
        )
        bad_state_dec = promote_if_qualified(
            bad_state_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
        )
        self.assertFalse(bad_state_dec.promoted)
        self.assertEqual(bad_state_dec.gates["state_conditioning"]["status"], "FAIL")

    def test_rejects_nonfinite_tensor_schema_mismatch_and_failed_ci(self) -> None:
        # 1. Non-finite tensor injected into candidate.pt.
        nan_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_nan",
            step_id="nan_step",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            inject_nan=True,
        )
        nan_dec = promote_if_qualified(
            nan_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
        )
        self.assertFalse(nan_dec.promoted)
        self.assertEqual(nan_dec.gates["integrity_and_tests"]["status"], "FAIL")
        self.assertTrue(
            any("non-finite" in reason for reason in nan_dec.reasons),
            nan_dec.reasons,
        )

        # 2. Superseded schema version rejected.
        v1_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_v1_schema",
            step_id="v1_schema",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
            schema_version="aurora-state-171/v1",
        )
        v1_dec = promote_if_qualified(
            v1_path,
            self.champion_manifest,
            tokenizer_dir=self.tokenizer_dir,
        )
        self.assertFalse(v1_dec.promoted)
        self.assertEqual(v1_dec.gates["integrity_and_tests"]["status"], "FAIL")

        # 3. Red CI status rejected; CLI returns exit code 2.
        valid_path, _, _ = _write_candidate_bundle(
            self.root / "runs" / "rsi_ci_fail",
            step_id="ci_fail",
            config=self.config,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
        )
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            code = main(
                [
                    "--candidate-receipt",
                    str(valid_path),
                    "--champion-manifest",
                    str(self.champion_manifest),
                    "--tokenizer-dir",
                    str(self.tokenizer_dir),
                    "--ci-status",
                    "fail",
                ]
            )
        self.assertEqual(code, 2)
        self.assertIn("REJECTED", stdout_buf.getvalue())

        # Promote via CLI when CI status is pass -> exit code 0, then verify
        # corrupting incumbent champion.pt raises PromotionError.
        stdout_pass = io.StringIO()
        with redirect_stdout(stdout_pass):
            pass_code = main(
                [
                    "--candidate-receipt",
                    str(valid_path),
                    "--champion-manifest",
                    str(self.champion_manifest),
                    "--tokenizer-dir",
                    str(self.tokenizer_dir),
                    "--ci-status",
                    "pass",
                ]
            )
        self.assertEqual(pass_code, 0)
        self.assertIn("PROMOTED", stdout_pass.getvalue())

        with (self.champion_manifest.parent / CHAMPION_CHECKPOINT_FILENAME).open(
            "ab"
        ) as handle:
            handle.write(b"corrupt")
        with self.assertRaisesRegex(PromotionError, "does not match champion.json"):
            promote_if_qualified(
                valid_path,
                self.champion_manifest,
                tokenizer_dir=self.tokenizer_dir,
            )

    def test_rsi_step_wires_promotion_end_to_end(self) -> None:
        dataset_dir = self.root / "live_dataset"
        dataset_dir.mkdir(parents=True)
        docs = [
            {
                "format_version": 1,
                "record_id": f"{split}-{i}",
                "split": split,
                "text": "Aurora evaluates routing and perplexity. " * 6,
            }
            for split in ("train", "validation")
            for i in range(3)
        ]
        docs_path = dataset_dir / "documents.jsonl"
        docs_path.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in docs),
            encoding="utf-8",
        )

        stateful_rows = []
        for split in ("train", "validation"):
            for variant, out_text in (
                (0, "The garden is calm."),
                (1, "Bright stars illuminate."),
            ):
                vals = [0.0] * EMOTION_COUNT
                vals[variant] = ACTIVATION_CEILING * 0.85
                regs = {name: 0.1 for name in REGULATOR_NAMES}
                regs["dominant_valence"] = 0.6 if variant == 0 else -0.6
                ts = f"2026-11-21T00:00:0{variant + 1}+00:00"
                stateful_rows.append(
                    {
                        "format_version": 1,
                        "record_id": f"{split}-{variant}",
                        "split": split,
                        "source": "aurora_session_logger",
                        "session_id": f"sess-{split}-{variant}",
                        "turn": 1,
                        "timestamp": ts,
                        "input_text": "Check.",
                        "output_text": out_text,
                        "expressed": True,
                        "alignment_quality": "exact_turn_capture",
                        "aurora_state": {
                            "schema_version": SCHEMA_VERSION,
                            "schema_fingerprint": SCHEMA_FINGERPRINT,
                            "captured_at": ts,
                            "source": STATE_SOURCE,
                            "values": vals,
                        },
                        "regulators": regs,
                    }
                )
        stateful_path = dataset_dir / "stateful_turns.jsonl"
        stateful_path.write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in stateful_rows),
            encoding="utf-8",
        )
        _write_json(
            dataset_dir / "manifest.json",
            {
                "outputs": {
                    "documents.jsonl": {
                        "bytes": docs_path.stat().st_size,
                        "sha256": _sha256(docs_path),
                    },
                    "stateful_turns.jsonl": {
                        "bytes": stateful_path.stat().st_size,
                        "sha256": _sha256(stateful_path),
                    },
                }
            },
        )
        gate_2 = evaluate_state_material_gate(
            dataset_dir=dataset_dir,
            activation_ceiling=ACTIVATION_CEILING,
        )
        report_path = self.root / "live_readiness.json"
        _write_json(
            report_path,
            {
                "format_version": AUDIT_FORMAT_VERSION,
                "test": "pre_state_conditioning_two_gate_readiness",
                "gate_1": {"gate": "base_model_readiness", "status": "PASS"},
                "gate_2": gate_2,
                "decision": {
                    "state_ablation_authorised": True,
                    "state_conditioned_training_authorised": True,
                    "dense_base_pretraining_only": False,
                    "status": "PASS",
                },
            },
        )

        settings = TrainingSettings(
            max_steps=20,
            batch_size=2,
            gradient_accumulation=1,
            max_lr=1.5e-2,
            min_lr=5e-3,
            warmup_steps=0,
            weight_decay=0.01,
            gradient_clip=1.0,
            seed=42,
            amp="none",
            deterministic=True,
            max_train_documents=None,
            max_validation_documents=None,
            training_mode=STATE_CONDITIONED_MIX_MODE,
            state_mix_ratio=0.50,
        )
        champ_manifest = self.root / "live_runs" / "champion" / "champion.json"
        receipt = run_rsi_step(
            step_id="e2e_promo",
            dataset_dir=dataset_dir,
            tokenizer_dir=self.tokenizer_dir,
            runs_root=self.root / "live_runs",
            model_config=self.config,
            settings=settings,
            device=torch.device("cpu"),
            eval_every=20,
            eval_batches=4,
            checkpoint_every=20,
            readiness_report_path=report_path,
            champion_manifest_path=champ_manifest,
        )
        self.assertIn("promotion", receipt)
        self.assertTrue(receipt["promotion"]["promoted"], receipt["promotion"])
        self.assertTrue(champ_manifest.is_file())


if __name__ == "__main__":
    unittest.main()
