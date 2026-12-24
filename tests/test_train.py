import hashlib
import json
import os
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from auroralm.config import (
    ACTIVATION_CEILING,
    CONTROL_SMALL,
    CONTROL_SMALL_8K,
    MOE_PILOT,
    MOE_SMALL,
    MOE_SMALL_8K,
    REGULATOR_NAMES,
    SMALL,
    SMALL_8K,
    AuroraLMConfig,
)
from auroralm.dataset import (
    SYNTHETIC_ALIGNMENT_QUALITY,
    SYNTHETIC_ROLLOUT_SOURCE,
    SYNTHETIC_ROLLOUTS_FILENAME,
)
from auroralm.NN import AuroraLM
from auroralm.readiness_gate import (
    AUDIT_FORMAT_VERSION,
    evaluate_state_material_gate,
)
from auroralm.state_schema import (
    EMOTION_COUNT,
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    STATE_SOURCE,
)
from auroralm.tokenizer import AuroraTokenizer
from auroralm.train import (
    DEFAULT_STATE_MIX_RATIO,
    MODEL_CONFIG_PRESETS,
    STATE_CONDITIONED_MIX_MODE,
    ContractError,
    DeterministicBatchSampler,
    TrainingError,
    TrainingSettings,
    _build_parser,
    _create_grad_scaler,
    _restore_rng_state,
    build_packed_dataset,
    build_shuffled_state_indices,
    build_stateful_dataset,
    evaluate,
    evaluate_state_ablations,
    format_progress,
    is_stateful_microstep,
    learning_rate_for_step,
    load_training_contracts,
    resolve_amp,
    run_training,
    select_microstep_source,
    set_reproducible_seed,
    should_drop_state_conditioning,
    validate_settings,
)


def _descriptor(path: Path) -> dict:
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


def _tiny_config() -> AuroraLMConfig:
    return AuroraLMConfig(
        name="test_tiny",
        vocab_size=280,
        context_length=8,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_kv_heads=1,
        intermediate_size=32,
        state_size=0,
        state_hidden_dim=8,
        num_experts=0,
        max_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=0,
        max_steps=2,
        batch_size=1,
        gradient_clip=1.0,
        checkpoint_every=1,
    )


def _tiny_settings(**overrides) -> TrainingSettings:
    settings = TrainingSettings(
        max_steps=2,
        batch_size=1,
        gradient_accumulation=1,
        max_lr=1e-3,
        min_lr=1e-4,
        warmup_steps=0,
        weight_decay=0.01,
        gradient_clip=1.0,
        seed=123,
        amp="none",
        deterministic=True,
        max_train_documents=None,
        max_validation_documents=None,
    )
    return replace(settings, **overrides)


def _write_training_fixture(root: Path) -> tuple[Path, Path, AuroraLMConfig]:
    dataset_dir = root / "dataset"
    tokenizer_dir = root / "tokenizer"
    dataset_dir.mkdir(parents=True)

    tokenizer_texts = [
        "Aurora observes tension, coherence, salience, and novelty.",
        "The garden is quiet while the system continues listening.",
        "Unicode remains whole: café, naïve, em dash —, and stars ✨.",
        "A causal language model predicts the next token only.",
    ] * 20
    tokenizer = AuroraTokenizer.train(
        tokenizer_texts,
        vocab_size=280,
        min_frequency=1,
        show_progress=False,
        length=len(tokenizer_texts),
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

    records = []
    for split, count in (("train", 5), ("validation", 3)):
        for index in range(count):
            text = (
                f"{split} document {index}. "
                "Aurora follows a deterministic thread of thought. "
            ) * 5
            records.append(
                {
                    "format_version": 1,
                    "record_id": f"{split}-{index}",
                    "split": split,
                    "text": text,
                }
            )
    documents_path = dataset_dir / "documents.jsonl"
    documents_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    _write_json(
        dataset_dir / "manifest.json",
        {
            "outputs": {
                "documents.jsonl": _descriptor(documents_path),
            }
        },
    )
    return dataset_dir, tokenizer_dir, _tiny_config()


class _NumericTokenizer:
    def encode(self, text, *, add_special_tokens=True):
        content = [10 + int(part) for part in text.split()]
        return [1, *content, 2] if add_special_tokens else content


class TestTrainingPipeline(unittest.TestCase):
    def test_progress_indicator_contains_percent_throughput_and_eta(self):
        rendered = format_progress(
            completed_steps=50,
            max_steps=100,
            train_loss=4.25,
            learning_rate=1e-4,
            tokens_per_second=700.0,
            eta_seconds=125.0,
            width=10,
        )
        self.assertIn("[#####-----]", rendered)
        self.assertIn("50.00%", rendered)
        self.assertIn("700 tok/s", rendered)
        self.assertIn("ETA 2m05s", rendered)

    def test_learning_rate_warmup_and_cosine_endpoints(self):
        values = [
            learning_rate_for_step(
                step,
                max_steps=6,
                warmup_steps=2,
                max_lr=1.0,
                min_lr=0.1,
            )
            for step in range(6)
        ]
        self.assertEqual(values[0], 0.5)
        self.assertEqual(values[1], 1.0)
        self.assertEqual(values[2], 1.0)
        self.assertAlmostEqual(values[-1], 0.1)

    def test_packing_preserves_next_token_boundary(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "documents.jsonl"
            rows = [
                {"split": "train", "text": "0 1 2 3"},
                {"split": "validation", "text": "9 9 9 9"},
                {"split": "train", "text": "4 5 6 7"},
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            dataset = build_packed_dataset(
                path,
                _NumericTokenizer(),
                "train",
                context_length=4,
            )

            self.assertEqual(dataset.document_count, 2)
            self.assertEqual(dataset.token_count, 12)
            self.assertEqual(len(dataset), 2)
            first_inputs, first_labels = dataset[0]
            second_inputs, _ = dataset[1]
            self.assertEqual(first_labels[-1].item(), second_inputs[0].item())
            self.assertNotIn(19, first_inputs.tolist() + first_labels.tolist())

    def test_batch_sampler_state_resumes_exactly(self):
        sampler = DeterministicBatchSampler(11, 3, seed=77)
        sampler.next_indices()
        state = sampler.state_dict()
        expected = [sampler.next_indices(), sampler.next_indices()]

        resumed = DeterministicBatchSampler(11, 3, seed=999)
        resumed.load_state_dict(state)
        actual = [resumed.next_indices(), resumed.next_indices()]

        for expected_indices, actual_indices in zip(expected, actual):
            self.assertTrue(torch.equal(expected_indices, actual_indices))

    def test_documents_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, model_config = _write_training_fixture(root)
            with (dataset_dir / "documents.jsonl").open(
                "a",
                encoding="utf-8",
            ) as handle:
                handle.write("{}\n")

            with self.assertRaisesRegex(
                ContractError,
                "does not match its manifest",
            ):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    model_config,
                )

    def test_interrupted_training_resumes_byte_identically(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, model_config = _write_training_fixture(root)
            settings = _tiny_settings()
            device = torch.device("cpu")

            uninterrupted_dir = root / "uninterrupted"
            uninterrupted = run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=uninterrupted_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
            )

            resumed_dir = root / "resumed"
            interrupted = run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
                stop_after_step=1,
            )
            resumed = run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
                resume="latest",
            )

            self.assertEqual(uninterrupted["completed_steps"], 2)
            self.assertEqual(interrupted["completed_steps"], 1)
            self.assertEqual(resumed["completed_steps"], 2)

            full_checkpoint = torch.load(
                uninterrupted_dir / "step_00000002.pt",
                map_location="cpu",
                weights_only=False,
            )
            resumed_checkpoint = torch.load(
                resumed_dir / "step_00000002.pt",
                map_location="cpu",
                weights_only=False,
            )
            for name, expected in full_checkpoint["model_state"].items():
                actual = resumed_checkpoint["model_state"][name]
                self.assertTrue(torch.equal(expected, actual), name)
            self.assertEqual(
                full_checkpoint["last_metrics"]["train_loss"],
                resumed_checkpoint["last_metrics"]["train_loss"],
            )
            self.assertEqual(
                full_checkpoint["last_metrics"]["validation_loss"],
                resumed_checkpoint["last_metrics"]["validation_loss"],
            )

    def test_new_phase_initialises_from_verified_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, model_config = _write_training_fixture(root)
            device = torch.device("cpu")
            source_dir = root / "source"
            run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=source_dir,
                settings=_tiny_settings(max_steps=1),
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
                progress_every=1,
            )

            phase_two_dir = root / "phase_two"
            result = run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=phase_two_dir,
                settings=_tiny_settings(
                    max_steps=1,
                    seed=456,
                    max_lr=5e-4,
                    min_lr=5e-5,
                ),
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
                progress_every=1,
                init_from=source_dir,
            )

            self.assertEqual(
                result["initialization"]["source_completed_steps"],
                1,
            )
            checkpoint = torch.load(
                phase_two_dir / "step_00000001.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(
                checkpoint["contract"]["initialization"]["kind"],
                "checkpoint",
            )
            self.assertEqual(
                checkpoint["contract"]["initialization"]["source_completed_steps"],
                1,
            )

    def test_checkpoint_initialised_phase_resumes_its_original_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, model_config = _write_training_fixture(root)
            device = torch.device("cpu")
            source_dir = root / "source"
            run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=source_dir,
                settings=_tiny_settings(max_steps=1),
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
                progress_every=1,
            )

            phase_two_dir = root / "phase_two"
            phase_two_settings = _tiny_settings(
                max_steps=2,
                seed=456,
                max_lr=5e-4,
                min_lr=5e-5,
            )
            interrupted = run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=phase_two_dir,
                settings=phase_two_settings,
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
                progress_every=1,
                init_from=source_dir,
                stop_after_step=1,
            )
            resumed = run_training(
                model_config=model_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=phase_two_dir,
                settings=phase_two_settings,
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
                progress_every=1,
                resume="latest",
            )

            self.assertEqual(interrupted["completed_steps"], 1)
            self.assertEqual(resumed["completed_steps"], 2)
            self.assertEqual(
                resumed["initialization"]["kind"],
                "checkpoint",
            )
            self.assertEqual(
                resumed["initialization"]["source_completed_steps"],
                1,
            )

    def test_state_mix_schedule_is_exact_20_80(self):
        flags = [
            is_stateful_microstep(step, DEFAULT_STATE_MIX_RATIO) for step in range(25)
        ]
        self.assertEqual(sum(flags), 5)
        self.assertEqual(flags[:5], [False, False, False, False, True])

    def test_shuffled_state_indices_derange_distinct_states(self):
        keys = ["alpha", "alpha", "beta", "beta", "gamma"]
        first = build_shuffled_state_indices(keys, seed=42)
        second = build_shuffled_state_indices(keys, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), list(range(len(keys))))
        for idx, mapped in enumerate(first):
            self.assertNotEqual(keys[idx], keys[mapped])

    def test_state_conditioned_mix_requires_passing_readiness_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                report_path,
            ) = _write_state_conditioned_fixture(root)
            mix_settings = _tiny_settings(
                training_mode=STATE_CONDITIONED_MIX_MODE,
                state_mix_ratio=DEFAULT_STATE_MIX_RATIO,
            )

            with self.assertRaisesRegex(
                ContractError,
                "requires a passing readiness gate report",
            ):
                run_training(
                    model_config=conditioned_config,
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    run_dir=root / "no_report",
                    settings=mix_settings,
                    device=torch.device("cpu"),
                    eval_every=1,
                    eval_batches=2,
                    checkpoint_every=1,
                )

            blocked_report = json.loads(report_path.read_text(encoding="utf-8"))
            blocked_report["gate_1"]["status"] = "PENDING"
            blocked_report["decision"]["status"] = "BLOCKED"
            blocked_report["decision"]["state_conditioned_training_authorised"] = False
            blocked_path = root / "blocked_readiness.json"
            _write_json(blocked_path, blocked_report)

            with self.assertRaisesRegex(ContractError, "Gate 1 is not PASS"):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    conditioned_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=blocked_path,
                )

            with self.assertRaisesRegex(ContractError, "Gate 1 is not PASS"):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    conditioned_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=blocked_path,
                    allow_not_ready_gate1=True,
                )

            not_ready_report = json.loads(report_path.read_text(encoding="utf-8"))
            not_ready_report["gate_1"]["status"] = "NOT_READY"
            not_ready_report["decision"]["status"] = "BLOCKED"
            not_ready_report["decision"]["state_conditioned_training_authorised"] = (
                False
            )
            not_ready_report["decision"]["state_ablation_authorised"] = False
            not_ready_path = root / "not_ready_gate1.json"
            _write_json(not_ready_path, not_ready_report)

            with self.assertRaisesRegex(ContractError, "Gate 1 is not PASS"):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    conditioned_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=not_ready_path,
                )

            _, override_contracts = load_training_contracts(
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                readiness_report_path=not_ready_path,
                allow_not_ready_gate1=True,
            )
            self.assertEqual(
                override_contracts.readiness_report_sha256,
                _descriptor(not_ready_path)["sha256"],
            )

            above_ceiling_root = root / "above_ceiling"
            (
                bad_dataset_dir,
                bad_tok_dir,
                _,
                _,
            ) = _write_state_conditioned_fixture(
                above_ceiling_root,
                override_emotion_value=ACTIVATION_CEILING + 0.01,
                build_report=False,
            )
            tokenizer = AuroraTokenizer.load(bad_tok_dir)
            with self.assertRaisesRegex(
                ContractError,
                "violates state or calibration contract",
            ):
                build_stateful_dataset(
                    bad_dataset_dir / "stateful_turns.jsonl",
                    tokenizer,
                    "train",
                    context_length=conditioned_config.context_length,
                )

    def test_state_conditioned_mix_step_zero_parity_and_reproducible_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                report_path,
            ) = _write_state_conditioned_fixture(root)
            settings = _tiny_settings(
                max_steps=5,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                state_mix_ratio=DEFAULT_STATE_MIX_RATIO,
            )
            device = torch.device("cpu")

            run_a_dir = root / "run_a"
            run_a = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=run_a_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                readiness_report_path=report_path,
            )

            initial_ablation = run_a["initial_val_log_ppl"]
            self.assertEqual(
                initial_ablation["no_state"],
                initial_ablation["correct_state"],
            )
            self.assertEqual(
                initial_ablation["correct_state"],
                initial_ablation["shuffled_state"],
            )

            run_b_dir = root / "run_b"
            run_b = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=run_b_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                readiness_report_path=report_path,
            )
            self.assertEqual(
                run_a["last_metrics"]["val_log_ppl"],
                run_b["last_metrics"]["val_log_ppl"],
            )

            resumed_dir = root / "resumed"
            run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                stop_after_step=3,
                readiness_report_path=report_path,
            )
            resumed = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                resume="latest",
                readiness_report_path=report_path,
            )

            self.assertEqual(resumed["completed_steps"], 5)
            self.assertEqual(
                run_a["last_metrics"]["val_log_ppl"],
                resumed["last_metrics"]["val_log_ppl"],
            )
            ckpt_a = torch.load(
                run_a_dir / "step_00000005.pt",
                map_location="cpu",
                weights_only=False,
            )
            ckpt_resumed = torch.load(
                resumed_dir / "step_00000005.pt",
                map_location="cpu",
                weights_only=False,
            )
            for name, expected in ckpt_a["model_state"].items():
                self.assertTrue(
                    torch.equal(expected, ckpt_resumed["model_state"][name]),
                    name,
                )

            latest_payload = json.loads(
                (run_a_dir / "latest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                set(latest_payload["val_log_ppl"]),
                {"no_state", "correct_state", "shuffled_state"},
            )

    def test_state_conditioned_mix_learns_state_signal_and_control_ignores_state(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                report_path,
            ) = _write_state_conditioned_fixture(root)
            device = torch.device("cpu")

            base_dir = root / "dense_base"
            run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=base_dir,
                settings=_tiny_settings(max_steps=1),
                device=device,
                eval_every=1,
                eval_batches=2,
                checkpoint_every=1,
            )

            pilot_settings = _tiny_settings(
                max_steps=16,
                max_lr=1e-2,
                min_lr=5e-3,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                state_mix_ratio=0.50,
            )
            pilot_result = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=root / "pilot_mix",
                settings=pilot_settings,
                device=device,
                eval_every=16,
                eval_batches=4,
                checkpoint_every=16,
                init_from=base_dir,
                readiness_report_path=report_path,
            )
            pilot_ablation = pilot_result["last_metrics"]["val_log_ppl"]
            self.assertLess(
                pilot_ablation["correct_state"],
                pilot_ablation["no_state"],
            )
            self.assertLess(
                pilot_ablation["correct_state"],
                pilot_ablation["shuffled_state"],
            )

            control_config = replace(
                conditioned_config,
                name="test_control_tiny",
                state_size=0,
                state_hidden_dim=0,
            )
            control_result = run_training(
                model_config=control_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=root / "control_mix",
                settings=pilot_settings,
                device=device,
                eval_every=16,
                eval_batches=4,
                checkpoint_every=16,
                readiness_report_path=report_path,
            )
            control_ablation = control_result["last_metrics"]["val_log_ppl"]
            self.assertEqual(
                control_ablation["no_state"],
                control_ablation["correct_state"],
            )
            self.assertEqual(
                control_ablation["correct_state"],
                control_ablation["shuffled_state"],
            )

    def test_moe_pilot_preset_and_cli_arguments(self):
        self.assertIs(MODEL_CONFIG_PRESETS["moe_pilot"], MOE_PILOT)
        parsed = _build_parser().parse_args(
            [
                "--run-dir",
                "runs/test_moe_cli",
                "--model-config",
                "moe_pilot",
                "--aux-loss-weight",
                "0.02",
                "--router-z-loss-weight",
                "0.005",
                "--state-prior-scale",
                "0.15",
                "--dense-ablation-receipt",
                "runs/dense_pilot",
            ]
        )
        self.assertEqual(parsed.model_config, "moe_pilot")
        self.assertEqual(parsed.aux_loss_weight, 0.02)
        self.assertEqual(parsed.router_z_loss_weight, 0.005)
        self.assertEqual(parsed.state_prior_scale, 0.15)
        self.assertEqual(parsed.dense_ablation_receipt, Path("runs/dense_pilot"))

    def test_stage_g4_small_presets_cli_and_pinned_8k_tokenizer_contract(self) -> None:
        from auroralm.train import _UPCYCLE_SHARED_MODEL_KEYS, validate_model_config

        expected = {
            "small": SMALL,
            "control_small": CONTROL_SMALL,
            "moe_small": MOE_SMALL,
            "small_8k": SMALL_8K,
            "control_small_8k": CONTROL_SMALL_8K,
            "moe_small_8k": MOE_SMALL_8K,
        }
        for preset_name, preset_cfg in expected.items():
            self.assertIs(MODEL_CONFIG_PRESETS[preset_name], preset_cfg)
            validate_model_config(preset_cfg)
            parsed = _build_parser().parse_args(
                ["--run-dir", f"runs/{preset_name}", "--model-config", preset_name]
            )
            self.assertEqual(parsed.model_config, preset_name)

        pinned_tokenizer = AuroraTokenizer.load(Path("artifacts/aurora_bpe_8192_v1"))
        for cfg_8k in (SMALL_8K, CONTROL_SMALL_8K, MOE_SMALL_8K):
            pinned_tokenizer.validate_config(cfg_8k)

        for key in _UPCYCLE_SHARED_MODEL_KEYS:
            self.assertEqual(getattr(SMALL_8K, key), getattr(MOE_SMALL_8K, key))
            self.assertEqual(getattr(SMALL, key), getattr(MOE_SMALL, key))

    def test_moe_training_reduces_loss_updates_experts_and_keeps_pure_ce_eval(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                report_path,
            ) = _write_state_conditioned_fixture(root)
            moe_config = replace(
                conditioned_config,
                name="test_moe_tiny",
                num_layers=2,
                num_experts=4,
                top_k_experts=2,
                aux_loss_weight=0.05,
                router_z_loss_weight=0.005,
                state_prior_scale=0.0,
            )
            settings = _tiny_settings(
                max_steps=8,
                max_lr=1e-2,
                min_lr=2e-3,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                state_mix_ratio=0.50,
            )
            device = torch.device("cpu")

            run_dir = root / "moe_mix"
            result = run_training(
                model_config=moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=run_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                readiness_report_path=report_path,
            )
            self.assertEqual(result["completed_steps"], 8)

            metrics_rows = [
                json.loads(line)
                for line in (run_dir / "metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            self.assertEqual(len(metrics_rows), 8)
            first_row = metrics_rows[0]
            last_row = metrics_rows[-1]
            self.assertLess(last_row["train_loss"], first_row["train_loss"])
            self.assertLess(last_row["train_ce_loss"], first_row["train_ce_loss"])

            for row in metrics_rows:
                for key in (
                    "train_ce_loss",
                    "load_balancing_loss",
                    "router_z_loss",
                    "mean_router_entropy",
                    "min_layer_router_entropy",
                    "expert_load_min_ratio",
                    "expert_load_max_ratio",
                    "expert_load_cv",
                    "val_routing",
                ):
                    self.assertIn(key, row)
                self.assertGreater(row["mean_router_entropy"], 0.0)
                self.assertLessEqual(
                    row["min_layer_router_entropy"],
                    row["mean_router_entropy"] + 1e-9,
                )
                self.assertGreaterEqual(row["expert_load_min_ratio"], 0.0)
                self.assertLessEqual(row["expert_load_min_ratio"], 0.25 + 1e-9)
                self.assertGreaterEqual(row["expert_load_max_ratio"], 0.25 - 1e-9)
                self.assertLessEqual(row["expert_load_max_ratio"], 1.0 + 1e-9)

            step1_ckpt = torch.load(
                run_dir / "step_00000001.pt",
                map_location="cpu",
                weights_only=False,
            )
            step8_ckpt = torch.load(
                run_dir / "step_00000008.pt",
                map_location="cpu",
                weights_only=False,
            )
            router_deltas = [
                float((step8_ckpt["model_state"][name] - tensor).abs().sum().item())
                for name, tensor in step1_ckpt["model_state"].items()
                if "token_router.weight" in name
            ]
            self.assertEqual(len(router_deltas), moe_config.num_layers)
            self.assertTrue(all(delta > 0.0 for delta in router_deltas))

            expert_deltas = [
                float((step8_ckpt["model_state"][name] - tensor).abs().sum().item())
                for name, tensor in step1_ckpt["model_state"].items()
                if "expert_pool.experts" in name
            ]
            self.assertTrue(expert_deltas)
            self.assertGreater(sum(expert_deltas), 0.0)

            # Verify validation_loss and val_log_ppl are strictly pure token CE.
            tokenizer = AuroraTokenizer.load(tokenizer_dir)
            val_packed = build_packed_dataset(
                dataset_dir / "documents.jsonl",
                tokenizer,
                "validation",
                context_length=moe_config.context_length,
            )
            val_stateful = build_stateful_dataset(
                dataset_dir / "stateful_turns.jsonl",
                tokenizer,
                "validation",
                context_length=moe_config.context_length,
            )
            heavy_reg_config = replace(
                moe_config,
                aux_loss_weight=500.0,
                router_z_loss_weight=500.0,
            )
            eval_model = AuroraLM(heavy_reg_config).eval()
            eval_model.load_state_dict(step8_ckpt["model_state"], strict=True)
            pure_val_loss = evaluate(
                eval_model,
                val_packed,
                batch_size=min(settings.batch_size, len(val_packed)),
                max_batches=4,
                device=device,
                amp="none",
            )
            pure_val_ablations = evaluate_state_ablations(
                eval_model,
                val_stateful,
                batch_size=min(settings.batch_size, len(val_stateful)),
                max_batches=4,
                device=device,
                amp="none",
                permutation_seed=settings.seed + 10_000,
            )
            self.assertEqual(last_row["validation_loss"], pure_val_loss)
            self.assertEqual(last_row["val_log_ppl"], pure_val_ablations)

            latest_payload = json.loads(
                (run_dir / "latest.json").read_text(encoding="utf-8")
            )
            self.assertIn("val_routing", latest_payload)

            # Verify MoE checkpoint resume remains byte-identical.
            resumed_dir = root / "moe_resumed"
            run_training(
                model_config=moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                stop_after_step=4,
                readiness_report_path=report_path,
            )
            resumed = run_training(
                model_config=moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                resume="latest",
                readiness_report_path=report_path,
            )
            self.assertEqual(resumed["completed_steps"], 8)
            resumed_ckpt = torch.load(
                resumed_dir / "step_00000008.pt",
                map_location="cpu",
                weights_only=False,
            )
            for name, expected in step8_ckpt["model_state"].items():
                self.assertTrue(
                    torch.equal(expected, resumed_ckpt["model_state"][name]),
                    name,
                )

    def test_state_prior_scale_gate_enforces_readiness_and_dense_ablation_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                report_path,
            ) = _write_state_conditioned_fixture(root)
            device = torch.device("cpu")
            mix_settings = _tiny_settings(
                max_steps=3,
                max_lr=1e-2,
                min_lr=5e-3,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                state_mix_ratio=0.50,
            )
            gated_moe_config = replace(
                conditioned_config,
                name="test_gated_moe_tiny",
                num_layers=2,
                num_experts=4,
                top_k_experts=2,
                state_prior_scale=0.25,
            )

            # 1. Rejected on dense model (num_experts == 0).
            with self.assertRaisesRegex(ContractError, "requires an MoE model"):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    replace(conditioned_config, state_prior_scale=0.1),
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=report_path,
                )

            # 2. Rejected in dense_neutral_state mode.
            with self.assertRaisesRegex(
                ContractError,
                "requires state_conditioned_mix mode",
            ):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    gated_moe_config,
                )

            # 3. Rejected when readiness report is missing.
            with self.assertRaisesRegex(
                ContractError,
                "requires a passing readiness gate report",
            ):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    gated_moe_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                )

            # 4. Rejected when dense ablation receipt is missing.
            with self.assertRaisesRegex(
                ContractError,
                "requires a verified dense ablation receipt",
            ):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    gated_moe_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=report_path,
                )

            # Produce a real qualifying dense state-conditioned run directory.
            dense_pilot_dir = root / "dense_pilot_qualified"
            dense_result = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=dense_pilot_dir,
                settings=_tiny_settings(
                    max_steps=16,
                    max_lr=1e-2,
                    min_lr=5e-3,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    state_mix_ratio=0.50,
                ),
                device=device,
                eval_every=16,
                eval_batches=4,
                checkpoint_every=16,
                readiness_report_path=report_path,
            )
            dense_ablation = dense_result["last_metrics"]["val_log_ppl"]
            self.assertLess(dense_ablation["correct_state"], dense_ablation["no_state"])
            self.assertLess(
                dense_ablation["correct_state"],
                dense_ablation["shuffled_state"],
            )

            # 5. Rejected when receipt shows correct_state failed to beat controls.
            failing_receipt_path = root / "failing_dense_receipt.json"
            dense_run_config = json.loads(
                (dense_pilot_dir / "run_config.json").read_text(encoding="utf-8")
            )
            _write_json(
                failing_receipt_path,
                {
                    "model_config": dense_run_config["model_config"],
                    "contracts": dense_run_config["contracts"],
                    "val_log_ppl": {
                        "no_state": 3.10,
                        "correct_state": 3.15,
                        "shuffled_state": 3.20,
                    },
                },
            )
            with self.assertRaisesRegex(
                ContractError,
                "must beat both no_state",
            ):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    gated_moe_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=report_path,
                    dense_ablation_receipt_path=failing_receipt_path,
                )

            # 6. Rejected when receipt originates from a non-dense model.
            non_dense_receipt_path = root / "non_dense_receipt.json"
            _write_json(
                non_dense_receipt_path,
                {
                    "model_config": {
                        **dense_run_config["model_config"],
                        "num_experts": 4,
                    },
                    "contracts": dense_run_config["contracts"],
                    "val_log_ppl": dense_ablation,
                },
            )
            with self.assertRaisesRegex(
                ContractError,
                "dense state-conditioned model",
            ):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    gated_moe_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=report_path,
                    dense_ablation_receipt_path=non_dense_receipt_path,
                )

            # 7. Authorised run succeeds when both readiness + dense ablation pass.
            authorised_dir = root / "authorised_moe"
            authorised = run_training(
                model_config=gated_moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=authorised_dir,
                settings=mix_settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                readiness_report_path=report_path,
                dense_ablation_receipt_path=dense_pilot_dir,
            )
            self.assertEqual(authorised["completed_steps"], 3)
            self.assertIsNotNone(
                authorised["contracts"]["dense_ablation_receipt_sha256"]
            )
            ckpt1 = torch.load(
                authorised_dir / "step_00000001.pt",
                map_location="cpu",
                weights_only=False,
            )
            ckpt3 = torch.load(
                authorised_dir / "step_00000003.pt",
                map_location="cpu",
                weights_only=False,
            )
            routing_head_delta = float(
                (
                    ckpt3["model_state"]["state_encoder.routing_head.weight"]
                    - ckpt1["model_state"]["state_encoder.routing_head.weight"]
                )
                .abs()
                .sum()
                .item()
            )
            self.assertGreater(routing_head_delta, 0.0)

            # 8. Gate 1 NOT_READY override unlocks state_prior_scale > 0.0 only when
            # Gate 2 is PASS AND a qualifying dense ablation receipt is supplied.
            not_ready_report = json.loads(report_path.read_text(encoding="utf-8"))
            not_ready_report["gate_1"]["status"] = "NOT_READY"
            not_ready_report["decision"]["status"] = "BLOCKED"
            not_ready_report["decision"]["state_conditioned_training_authorised"] = (
                False
            )
            not_ready_report["decision"]["state_ablation_authorised"] = False
            not_ready_path = root / "not_ready_for_moe.json"
            _write_json(not_ready_path, not_ready_report)

            with self.assertRaisesRegex(ContractError, "Gate 1 is not PASS"):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    gated_moe_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=not_ready_path,
                    dense_ablation_receipt_path=dense_pilot_dir,
                )
            with self.assertRaisesRegex(
                ContractError,
                "requires a verified dense ablation receipt",
            ):
                load_training_contracts(
                    dataset_dir,
                    tokenizer_dir,
                    gated_moe_config,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    readiness_report_path=not_ready_path,
                    allow_not_ready_gate1=True,
                )
            _, override_moe_contracts = load_training_contracts(
                dataset_dir,
                tokenizer_dir,
                gated_moe_config,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                readiness_report_path=not_ready_path,
                dense_ablation_receipt_path=dense_pilot_dir,
                allow_not_ready_gate1=True,
            )
            self.assertIsNotNone(override_moe_contracts.dense_ablation_receipt_sha256)

    def test_distill_mix_ratio_schedules_synthetic_rollouts_and_resumes_cleanly(
        self,
    ) -> None:
        sources = [select_microstep_source(step, 0.20, 0.20) for step in range(20)]
        self.assertEqual(sources.count("general"), 12)
        self.assertEqual(sources.count("stateful"), 4)
        self.assertEqual(sources.count("synthetic"), 4)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                report_path,
            ) = _write_state_conditioned_fixture(root)

            # Without synthetic_rollouts.jsonl in manifest, distill_mix_ratio > 0 fails closed.
            distill_settings = replace(
                _tiny_settings(
                    max_steps=6,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    state_mix_ratio=0.25,
                ),
                distill_mix_ratio=0.25,
            )
            with self.assertRaisesRegex(ContractError, "synthetic_rollouts.jsonl"):
                run_training(
                    model_config=conditioned_config,
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    run_dir=root / "missing_rollouts",
                    settings=distill_settings,
                    device=torch.device("cpu"),
                    eval_every=3,
                    eval_batches=2,
                    checkpoint_every=3,
                    readiness_report_path=report_path,
                )

            # Add calibrated synthetic teacher rollouts and update manifest.json.
            synth_rows = []
            for idx in range(2):
                base_row = _state_conditioned_row(
                    split="train",
                    session_id=f"synth-train-{idx}",
                    turn=1,
                    timestamp=f"2026-12-06T00:00:0{idx + 1}+00:00",
                    variant=idx,
                )
                base_row["source"] = SYNTHETIC_ROLLOUT_SOURCE
                base_row["alignment_quality"] = SYNTHETIC_ALIGNMENT_QUALITY
                base_row["aurora_state"]["source"] = SYNTHETIC_ROLLOUT_SOURCE
                synth_rows.append(base_row)
            synth_path = dataset_dir / SYNTHETIC_ROLLOUTS_FILENAME
            synth_path.write_text(
                "".join(json.dumps(row, sort_keys=True) + "\n" for row in synth_rows),
                encoding="utf-8",
            )
            manifest = json.loads(
                (dataset_dir / "manifest.json").read_text(encoding="utf-8")
            )
            manifest["outputs"][SYNTHETIC_ROLLOUTS_FILENAME] = _descriptor(synth_path)
            _write_json(dataset_dir / "manifest.json", manifest)

            full_dir = root / "distill_full"
            full_result = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=full_dir,
                settings=distill_settings,
                device=torch.device("cpu"),
                eval_every=2,
                eval_batches=2,
                checkpoint_every=2,
                readiness_report_path=report_path,
            )
            self.assertEqual(full_result["completed_steps"], 6)
            self.assertIsNotNone(full_result["contracts"]["synthetic_rollouts_sha256"])
            self.assertIn("synthetic_rollouts_train_stats", full_result)

            # Verify --resume latest restores distill_sampler_state identically.
            resumed_dir = root / "distill_resumed"
            run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=distill_settings,
                device=torch.device("cpu"),
                eval_every=2,
                eval_batches=2,
                checkpoint_every=2,
                stop_after_step=4,
                readiness_report_path=report_path,
            )
            resumed_result = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=distill_settings,
                device=torch.device("cpu"),
                eval_every=2,
                eval_batches=2,
                checkpoint_every=2,
                resume="latest",
                readiness_report_path=report_path,
            )
            self.assertEqual(
                full_result["last_metrics"]["val_log_ppl"],
                resumed_result["last_metrics"]["val_log_ppl"],
            )

    def test_state_conditioning_dropout_and_full_eval_on_checkpoint(self):
        self.assertFalse(
            any(
                should_drop_state_conditioning(step, 0.0, seed=99) for step in range(50)
            )
        )
        draws_a = [
            should_drop_state_conditioning(step, 0.30, seed=20260728)
            for step in range(500)
        ]
        draws_b = [
            should_drop_state_conditioning(step, 0.30, seed=20260728)
            for step in range(500)
        ]
        self.assertEqual(draws_a, draws_b)
        self.assertTrue(100 <= sum(draws_a) <= 200)

        with self.assertRaisesRegex(
            ValueError,
            "state_conditioning_dropout must be 0.0",
        ):
            validate_settings(_tiny_settings(state_conditioning_dropout=0.2))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                _,
            ) = _write_state_conditioned_fixture(root, build_report=False)
            extra_val = _state_conditioned_row(
                split="validation",
                session_id="session-val-c",
                turn=1,
                timestamp="2026-11-15T00:00:05+00:00",
                variant=0,
            )
            stateful_path = dataset_dir / "stateful_turns.jsonl"
            with stateful_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(extra_val, sort_keys=True) + "\n")
            _write_json(
                dataset_dir / "manifest.json",
                {
                    "outputs": {
                        "documents.jsonl": _descriptor(dataset_dir / "documents.jsonl"),
                        "stateful_turns.jsonl": _descriptor(stateful_path),
                    }
                },
            )
            gate_2 = evaluate_state_material_gate(
                dataset_dir=dataset_dir,
                activation_ceiling=ACTIVATION_CEILING,
            )
            report_path = root / "readiness_report_3val.json"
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

            dropout_settings = _tiny_settings(
                max_steps=6,
                batch_size=1,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                state_mix_ratio=0.50,
                state_conditioning_dropout=0.50,
            )
            device = torch.device("cpu")

            full_dir = root / "dropout_full"
            full_run = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=full_dir,
                settings=dropout_settings,
                device=device,
                eval_every=6,
                eval_batches=2,
                checkpoint_every=6,
                readiness_report_path=report_path,
                full_eval_on_checkpoint=True,
            )

            resumed_dir = root / "dropout_resumed"
            run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=dropout_settings,
                device=device,
                eval_every=6,
                eval_batches=2,
                checkpoint_every=6,
                stop_after_step=3,
                readiness_report_path=report_path,
                full_eval_on_checkpoint=True,
            )
            resumed_run = run_training(
                model_config=conditioned_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=dropout_settings,
                device=device,
                eval_every=6,
                eval_batches=2,
                checkpoint_every=6,
                resume="latest",
                readiness_report_path=report_path,
                full_eval_on_checkpoint=True,
            )

            self.assertEqual(
                full_run["last_metrics"]["val_log_ppl"],
                resumed_run["last_metrics"]["val_log_ppl"],
            )
            ckpt_full = torch.load(
                full_dir / "step_00000006.pt",
                map_location="cpu",
                weights_only=False,
            )
            ckpt_resumed = torch.load(
                resumed_dir / "step_00000006.pt",
                map_location="cpu",
                weights_only=False,
            )
            for name, expected in ckpt_full["model_state"].items():
                self.assertTrue(
                    torch.equal(expected, ckpt_resumed["model_state"][name]),
                    name,
                )

            tokenizer = AuroraTokenizer.load(tokenizer_dir)
            val_stateful = build_stateful_dataset(
                dataset_dir / "stateful_turns.jsonl",
                tokenizer,
                "validation",
                context_length=conditioned_config.context_length,
            )
            model = AuroraLM(conditioned_config)
            model.load_state_dict(ckpt_full["model_state"])
            expected_full_ablation = evaluate_state_ablations(
                model,
                val_stateful,
                batch_size=1,
                max_batches=len(val_stateful),
                device=device,
                amp="none",
                permutation_seed=dropout_settings.seed + 10_000,
            )
            self.assertEqual(
                full_run["last_metrics"]["val_log_ppl"],
                expected_full_ablation,
            )

    def test_sm75_t4_selects_float16_amp_instead_of_emulated_bfloat16(self):
        self.assertEqual(resolve_amp("auto", torch.device("cpu")), "none")
        with self.assertRaisesRegex(TrainingError, "supported only on CUDA"):
            resolve_amp("float16", torch.device("cpu"))

        parsed = _build_parser().parse_args(
            ["--run-dir", "runs/tmp", "--save-every", "500"]
        )
        self.assertEqual(parsed.checkpoint_every, 500)

        def emulated_bf16(including_emulation: bool = True) -> bool:
            return including_emulation

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.is_bf16_supported", side_effect=emulated_bf16),
        ):
            self.assertEqual(resolve_amp("auto", torch.device("cuda")), "float16")

        # Even if a legacy signature ignores including_emulation and returns True,
        # Turing sm_75 (major < 8) must still resolve to native Tensor-Core float16.
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.is_bf16_supported", return_value=True),
        ):
            self.assertEqual(resolve_amp("auto", torch.device("cuda:0")), "float16")

        # Colab Pro A100 (Ampere sm_80) and L4 (Ada sm_89) select native bfloat16.
        for capability in ((8, 0), (8, 9)):
            with (
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.get_device_capability", return_value=capability),
                patch("torch.cuda.is_bf16_supported", return_value=True),
            ):
                self.assertEqual(resolve_amp("auto", torch.device("cuda")), "bfloat16")

        with patch("torch.amp.GradScaler") as mock_scaler:
            _create_grad_scaler("float16")
            mock_scaler.assert_called_once_with("cuda", enabled=True)
        with patch("torch.amp.GradScaler") as mock_scaler:
            _create_grad_scaler("bfloat16")
            mock_scaler.assert_called_once_with("cuda", enabled=False)

    def test_cuda13_deterministic_cublas_env_and_cuda_rng_restore(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            set_reproducible_seed(42, deterministic=True)
            self.assertEqual(os.environ.get("CUBLAS_WORKSPACE_CONFIG"), ":4096:8")

        with patch.dict(
            os.environ,
            {"CUBLAS_WORKSPACE_CONFIG": ":16:8"},
            clear=False,
        ):
            set_reproducible_seed(42, deterministic=True)
            self.assertEqual(os.environ.get("CUBLAS_WORKSPACE_CONFIG"), ":16:8")

        captured_cuda_states: list[list[torch.Tensor]] = []
        fake_cuda_rng = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch(
                "torch.cuda.set_rng_state_all",
                side_effect=lambda states: captured_cuda_states.append(list(states)),
            ),
        ):
            _restore_rng_state(
                {
                    "python": random.getstate(),
                    "torch_cpu": torch.get_rng_state(),
                    "torch_cuda": [fake_cuda_rng],
                }
            )
            self.assertEqual(len(captured_cuda_states), 1)
            self.assertEqual(captured_cuda_states[0][0].device.type, "cpu")
            self.assertEqual(captured_cuda_states[0][0].dtype, torch.uint8)

            with self.assertRaisesRegex(ContractError, "CUDA RNG state is invalid"):
                _restore_rng_state(
                    {
                        "python": random.getstate(),
                        "torch_cpu": torch.get_rng_state(),
                        "torch_cuda": "invalid",
                    }
                )

    def test_dense_to_moe_upcycle_preserves_step0_breaks_symmetry_and_resumes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (
                dataset_dir,
                tokenizer_dir,
                conditioned_config,
                report_path,
            ) = _write_state_conditioned_fixture(root)
            dense_config = replace(
                conditioned_config,
                name="test_dense_upcycle_src",
                num_layers=2,
                num_experts=0,
            )
            device = torch.device("cpu")

            dense_dir = root / "dense_converged"
            dense_result = run_training(
                model_config=dense_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=dense_dir,
                settings=_tiny_settings(
                    max_steps=16,
                    max_lr=1e-2,
                    min_lr=5e-3,
                    training_mode=STATE_CONDITIONED_MIX_MODE,
                    state_mix_ratio=0.50,
                ),
                device=device,
                eval_every=16,
                eval_batches=4,
                checkpoint_every=16,
                readiness_report_path=report_path,
            )
            dense_ablation = dense_result["last_metrics"]["val_log_ppl"]
            self.assertLess(dense_ablation["correct_state"], dense_ablation["no_state"])
            self.assertLess(
                dense_ablation["correct_state"],
                dense_ablation["shuffled_state"],
            )

            moe_config = replace(
                dense_config,
                name="test_moe_upcycled",
                num_experts=4,
                top_k_experts=2,
                aux_loss_weight=0.05,
                router_z_loss_weight=0.005,
                state_prior_scale=0.15,
            )
            upcycle_settings = _tiny_settings(
                max_steps=4,
                seed=777,
                max_lr=1e-2,
                min_lr=2e-3,
                training_mode=STATE_CONDITIONED_MIX_MODE,
                state_mix_ratio=0.50,
            )

            # Evaluate the dense checkpoint with the exact permutation_seed used by
            # the upcycled run's step-0 initial_val_log_ppl check.
            tokenizer = AuroraTokenizer.load(tokenizer_dir)
            val_stateful = build_stateful_dataset(
                dataset_dir / "stateful_turns.jsonl",
                tokenizer,
                "validation",
                context_length=dense_config.context_length,
            )
            dense_ckpt = torch.load(
                dense_dir / "step_00000016.pt",
                map_location="cpu",
                weights_only=False,
            )
            dense_eval_model = AuroraLM(dense_config).eval()
            dense_eval_model.load_state_dict(dense_ckpt["model_state"], strict=True)
            expected_step0_ablation = evaluate_state_ablations(
                dense_eval_model,
                val_stateful,
                batch_size=min(upcycle_settings.batch_size, len(val_stateful)),
                max_batches=4,
                device=device,
                amp="none",
                permutation_seed=upcycle_settings.seed + 10_000,
            )

            upcycled_dir = root / "moe_upcycled_full"
            upcycled = run_training(
                model_config=moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=upcycled_dir,
                settings=upcycle_settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                init_from=dense_dir,
                upcycle_dense_to_moe=True,
                readiness_report_path=report_path,
                dense_ablation_receipt_path=dense_dir,
            )
            self.assertEqual(upcycled["completed_steps"], 4)
            self.assertEqual(
                upcycled["initialization"]["kind"],
                "dense_to_moe_upcycle",
            )
            self.assertEqual(upcycled["initialization"]["source_completed_steps"], 16)
            self.assertEqual(upcycled["initialization"]["target_num_experts"], 4)

            run_config = json.loads(
                (upcycled_dir / "run_config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(run_config["initialization"], upcycled["initialization"])

            for arm_key in ("no_state", "correct_state", "shuffled_state"):
                self.assertAlmostEqual(
                    upcycled["initial_val_log_ppl"][arm_key],
                    expected_step0_ablation[arm_key],
                    places=5,
                )

            step1_ckpt = torch.load(
                upcycled_dir / "step_00000001.pt",
                map_location="cpu",
                weights_only=False,
            )
            step4_ckpt = torch.load(
                upcycled_dir / "step_00000004.pt",
                map_location="cpu",
                weights_only=False,
            )
            expert0_gate = step4_ckpt["model_state"][
                "blocks.0.ffn.expert_pool.experts.0.gate.weight"
            ]
            expert1_gate = step4_ckpt["model_state"][
                "blocks.0.ffn.expert_pool.experts.1.gate.weight"
            ]
            self.assertFalse(torch.allclose(expert0_gate, expert1_gate, atol=1e-7))

            router_delta = float(
                (
                    step4_ckpt["model_state"]["blocks.0.ffn.router.token_router.weight"]
                    - step1_ckpt["model_state"][
                        "blocks.0.ffn.router.token_router.weight"
                    ]
                )
                .abs()
                .sum()
                .item()
            )
            routing_head_delta = float(
                (
                    step4_ckpt["model_state"]["state_encoder.routing_head.weight"]
                    - step1_ckpt["model_state"]["state_encoder.routing_head.weight"]
                )
                .abs()
                .sum()
                .item()
            )
            self.assertGreater(router_delta, 0.0)
            self.assertGreater(routing_head_delta, 0.0)

            # Interrupted upcycled run resumes byte-identically with --resume latest.
            resumed_dir = root / "moe_upcycled_resumed"
            run_training(
                model_config=moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=upcycle_settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                init_from=dense_dir,
                upcycle_dense_to_moe=True,
                stop_after_step=2,
                readiness_report_path=report_path,
                dense_ablation_receipt_path=dense_dir,
            )
            resumed = run_training(
                model_config=moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=resumed_dir,
                settings=upcycle_settings,
                device=device,
                eval_every=1,
                eval_batches=4,
                checkpoint_every=1,
                resume="latest",
                readiness_report_path=report_path,
                dense_ablation_receipt_path=dense_dir,
            )
            self.assertEqual(resumed["completed_steps"], 4)
            self.assertEqual(
                resumed["initialization"]["kind"],
                "dense_to_moe_upcycle",
            )
            resumed_ckpt = torch.load(
                resumed_dir / "step_00000004.pt",
                map_location="cpu",
                weights_only=False,
            )
            for name, expected in step4_ckpt["model_state"].items():
                self.assertTrue(
                    torch.equal(expected, resumed_ckpt["model_state"][name]),
                    name,
                )

    def test_dense_to_moe_upcycle_rejects_invalid_cli_and_mismatched_contracts(self):
        default_parsed = _build_parser().parse_args(["--run-dir", "runs/tmp"])
        self.assertFalse(default_parsed.upcycle_dense_to_moe)
        upcycle_parsed = _build_parser().parse_args(
            [
                "--run-dir",
                "runs/tmp",
                "--model-config",
                "moe_pilot",
                "--init-from",
                "runs/dense_base",
                "--upcycle-dense-to-moe",
            ]
        )
        self.assertTrue(upcycle_parsed.upcycle_dense_to_moe)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset_dir, tokenizer_dir, dense_config = _write_training_fixture(root)
            dense_config = replace(dense_config, state_size=4, state_hidden_dim=8)
            moe_config = replace(
                dense_config,
                name="test_moe_contract",
                num_experts=4,
                top_k_experts=2,
            )
            device = torch.device("cpu")

            dense_dir = root / "dense_source"
            run_training(
                model_config=dense_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=dense_dir,
                settings=_tiny_settings(max_steps=1),
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
            )

            moe_source_dir = root / "moe_source"
            run_training(
                model_config=moe_config,
                dataset_dir=dataset_dir,
                tokenizer_dir=tokenizer_dir,
                run_dir=moe_source_dir,
                settings=_tiny_settings(max_steps=1),
                device=device,
                eval_every=1,
                eval_batches=1,
                checkpoint_every=1,
            )

            # Without --upcycle-dense-to-moe, strict model_config equality holds.
            with self.assertRaisesRegex(
                ContractError,
                "model configuration has drifted",
            ):
                run_training(
                    model_config=moe_config,
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    run_dir=root / "missing_flag",
                    settings=_tiny_settings(max_steps=1),
                    device=device,
                    eval_every=1,
                    eval_batches=1,
                    checkpoint_every=1,
                    init_from=dense_dir,
                )

            # Requires --init-from and forbids --resume.
            with self.assertRaisesRegex(ValueError, "requires --init-from"):
                run_training(
                    model_config=moe_config,
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    run_dir=root / "no_init_from",
                    settings=_tiny_settings(max_steps=1),
                    device=device,
                    eval_every=1,
                    eval_batches=1,
                    checkpoint_every=1,
                    upcycle_dense_to_moe=True,
                )
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                run_training(
                    model_config=moe_config,
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    run_dir=moe_source_dir,
                    settings=_tiny_settings(max_steps=2),
                    device=device,
                    eval_every=1,
                    eval_batches=1,
                    checkpoint_every=1,
                    resume="latest",
                    upcycle_dense_to_moe=True,
                )

            # Fails closed if target is dense (num_experts == 0).
            with self.assertRaisesRegex(ContractError, "requires an MoE target model"):
                run_training(
                    model_config=dense_config,
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    run_dir=root / "dense_target",
                    settings=_tiny_settings(max_steps=1),
                    device=device,
                    eval_every=1,
                    eval_batches=1,
                    checkpoint_every=1,
                    init_from=dense_dir,
                    upcycle_dense_to_moe=True,
                )

            # Fails closed if source is already MoE.
            with self.assertRaisesRegex(
                ContractError,
                "requires a dense source checkpoint",
            ):
                run_training(
                    model_config=moe_config,
                    dataset_dir=dataset_dir,
                    tokenizer_dir=tokenizer_dir,
                    run_dir=root / "moe_to_moe",
                    settings=_tiny_settings(max_steps=1),
                    device=device,
                    eval_every=1,
                    eval_batches=1,
                    checkpoint_every=1,
                    init_from=moe_source_dir,
                    upcycle_dense_to_moe=True,
                )

            # Fails closed if hidden_size or state_size differs.
            for idx, bad_target in enumerate(
                (
                    replace(moe_config, hidden_size=32),
                    replace(moe_config, state_size=8),
                )
            ):
                with self.assertRaisesRegex(
                    ContractError,
                    "backbone/state configuration does not match",
                ):
                    run_training(
                        model_config=bad_target,
                        dataset_dir=dataset_dir,
                        tokenizer_dir=tokenizer_dir,
                        run_dir=root / f"bad_dim_{idx}",
                        settings=_tiny_settings(max_steps=1),
                        device=device,
                        eval_every=1,
                        eval_batches=1,
                        checkpoint_every=1,
                        init_from=dense_dir,
                        upcycle_dense_to_moe=True,
                    )


def _state_conditioned_row(
    *,
    split: str,
    session_id: str,
    turn: int,
    timestamp: str,
    variant: int,
    override_emotion_value: float | None = None,
) -> dict:
    values = [0.0] * EMOTION_COUNT
    magnitude = (
        override_emotion_value
        if override_emotion_value is not None
        else ACTIVATION_CEILING * 0.85
    )
    if variant == 0:
        values[0] = magnitude
        regulators = {name: 0.1 for name in REGULATOR_NAMES}
        regulators["coherence"] = 0.9
        regulators["dominant_valence"] = 0.6
        output_text = "The garden is quiet."
    else:
        values[1] = magnitude
        regulators = {name: 0.2 for name in REGULATOR_NAMES}
        regulators["tension"] = 0.9
        regulators["dominant_valence"] = -0.6
        output_text = "Stars ✨ shine bright."

    return {
        "format_version": 1,
        "record_id": f"{split}-{session_id}-{turn}",
        "split": split,
        "source": "aurora_session_logger",
        "session_id": session_id,
        "turn": turn,
        "timestamp": timestamp,
        "input_text": "Report status.",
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


def _write_state_conditioned_fixture(
    root: Path,
    *,
    override_emotion_value: float | None = None,
    build_report: bool = True,
) -> tuple[Path, Path, AuroraLMConfig, Path]:
    dataset_dir, tokenizer_dir, base_config = _write_training_fixture(root)
    conditioned_config = replace(
        base_config,
        name="test_conditioned_tiny",
        context_length=16,
        state_size=8,
        state_hidden_dim=16,
    )

    stateful_rows = [
        _state_conditioned_row(
            split="train",
            session_id="session-train-a",
            turn=1,
            timestamp="2026-11-15T00:00:01+00:00",
            variant=0,
            override_emotion_value=override_emotion_value,
        ),
        _state_conditioned_row(
            split="train",
            session_id="session-train-b",
            turn=1,
            timestamp="2026-11-15T00:00:02+00:00",
            variant=1,
        ),
        _state_conditioned_row(
            split="validation",
            session_id="session-val-a",
            turn=1,
            timestamp="2026-11-15T00:00:03+00:00",
            variant=0,
        ),
        _state_conditioned_row(
            split="validation",
            session_id="session-val-b",
            turn=1,
            timestamp="2026-11-15T00:00:04+00:00",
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
                "documents.jsonl": _descriptor(dataset_dir / "documents.jsonl"),
                "stateful_turns.jsonl": _descriptor(stateful_path),
            }
        },
    )

    report_path = root / "readiness_report.json"
    if build_report:
        gate_2 = evaluate_state_material_gate(
            dataset_dir=dataset_dir,
            activation_ceiling=ACTIVATION_CEILING,
        )
        assert gate_2["status"] == "PASS", gate_2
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
    return dataset_dir, tokenizer_dir, conditioned_config, report_path


if __name__ == "__main__":
    unittest.main()
