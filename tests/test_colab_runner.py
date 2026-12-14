from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from auroralm.config import ACTIVATION_CEILING, REGULATOR_NAMES
from auroralm.state_schema import (
    EMOTION_COUNT,
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    STATE_SOURCE,
)
from scripts import colab_runner
from scripts.colab_runner import (
    FROZEN_V4_STATEFUL_SHA256,
    PROJECT_ROOT,
    ColabRunnerError,
    bootstrap_repo,
    build_train_command,
    parse_version_triple,
    prepare_resumable_run_dir,
    stage_dataset_to_scratch,
    verify_repo_pins,
    verify_torch_and_gpu,
)


def _descriptor(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _valid_stateful_line(*, split: str, session_id: str, variant: int) -> str:
    values = [0.0] * EMOTION_COUNT
    values[variant] = ACTIVATION_CEILING * 0.5
    regulators = {name: 0.25 for name in REGULATOR_NAMES}
    regulators["dominant_valence"] = 0.1
    timestamp = f"2026-11-14T00:00:0{variant + 1}+00:00"
    row = {
        "format_version": 1,
        "record_id": f"rec-{split}-{variant}",
        "split": split,
        "source": "omi",
        "session_id": session_id,
        "turn": 1,
        "timestamp": timestamp,
        "input_text": "Status check.",
        "output_text": "All systems steady.",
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
    return json.dumps(row, sort_keys=True) + "\n"


class TestColabRunner(unittest.TestCase):
    def test_parse_version_triple_handles_cuda_and_dev_suffixes(self) -> None:
        self.assertEqual(parse_version_triple("2.15.0+cu124"), (2, 15, 0))
        self.assertEqual(parse_version_triple("2.14.1"), (2, 14, 1))
        self.assertEqual(parse_version_triple("2.15"), (2, 15, 0))
        with self.assertRaises(ColabRunnerError):
            parse_version_triple("invalid")

    def test_verify_torch_and_gpu_validates_t4_sm75_and_rejects_old_sm(self) -> None:
        fake_props = MagicMock()
        fake_props.total_memory = 16 * (1024**3)

        def emulated_bf16(including_emulation: bool = True) -> bool:
            return including_emulation

        with (
            patch("torch.__version__", "2.15.0+cu124"),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_name", return_value="Tesla T4"),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.get_device_properties", return_value=fake_props),
            patch("torch.cuda.is_bf16_supported", side_effect=emulated_bf16),
        ):
            info = verify_torch_and_gpu(require_t4=True)
            self.assertEqual(info["compute_capability"], "7.5")
            self.assertEqual(info["resolved_amp"], "float16")
            self.assertTrue(info["grad_scaler_enabled"])
            self.assertEqual(info["vram_gib"], 16.0)

        with (
            patch("torch.__version__", "2.15.0+cu124"),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_name", return_value="Tesla K80"),
            patch("torch.cuda.get_device_capability", return_value=(3, 7)),
        ):
            with self.assertRaisesRegex(ColabRunnerError, "below minimum 7.5"):
                verify_torch_and_gpu()

        with (
            patch("torch.__version__", "2.1.0+cu121"),
            patch("torch.cuda.is_available", return_value=True),
        ):
            with self.assertRaisesRegex(ColabRunnerError, "requires >=2.14.1,<3"):
                verify_torch_and_gpu()

    def test_verify_repo_pins_matches_frozen_artefacts(self) -> None:
        pins = verify_repo_pins(PROJECT_ROOT)
        self.assertEqual(
            pins["tokenizer_fingerprint"],
            colab_runner.FROZEN_TOKENIZER_FINGERPRINT,
        )
        self.assertEqual(
            pins["activation_ceiling"],
            colab_runner.FROZEN_ACTIVATION_CEILING,
        )

    def test_bootstrap_repo_clones_and_installs_no_deps_editable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "LLM_Development"
            recorded: list[tuple[list[str], Path | None]] = []

            def fake_run(cmd: list[str], *, cwd: Path | None = None) -> int:
                recorded.append((list(cmd), cwd))
                return 0

            bootstrap_repo(
                repo_dir=target,
                branch="staging",
                python_executable="/usr/bin/python3",
                run_cmd=fake_run,
            )
            self.assertEqual(
                recorded[0][0][:4], ["git", "clone", "--branch", "staging"]
            )
            self.assertIn("--no-deps", recorded[-1][0])
            self.assertIn("-e", recorded[-1][0])

    def test_stage_dataset_to_scratch_verifies_hashes_reuses_files_and_checks_gate2(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            drive_dir = root / "drive_dataset"
            local_dir = root / "nvme_dataset"
            drive_dir.mkdir()

            docs_path = drive_dir / "documents.jsonl"
            docs_path.write_text(
                json.dumps({"split": "train", "text": "Aurora observes calm."}) + "\n",
                encoding="utf-8",
            )
            stateful_path = drive_dir / "stateful_turns.jsonl"
            stateful_path.write_text(
                _valid_stateful_line(split="train", session_id="s-train", variant=0)
                + _valid_stateful_line(
                    split="validation", session_id="s-val", variant=1
                ),
                encoding="utf-8",
            )
            expected_stateful_sha = str(_descriptor(stateful_path)["sha256"])
            manifest = {
                "outputs": {
                    "documents.jsonl": _descriptor(docs_path),
                    "stateful_turns.jsonl": _descriptor(stateful_path),
                }
            }
            (drive_dir / "manifest.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ColabRunnerError,
                "does not match frozen v4 pin",
            ):
                stage_dataset_to_scratch(
                    drive_dataset_dir=drive_dir,
                    local_dataset_dir=local_dir,
                    expected_stateful_sha256=FROZEN_V4_STATEFUL_SHA256,
                )

            first = stage_dataset_to_scratch(
                drive_dataset_dir=drive_dir,
                local_dataset_dir=local_dir,
                expected_stateful_sha256=expected_stateful_sha,
            )
            self.assertEqual(
                first["copied_files"],
                ["documents.jsonl", "stateful_turns.jsonl"],
            )
            self.assertEqual(first["reused_files"], [])

            second = stage_dataset_to_scratch(
                drive_dataset_dir=drive_dir,
                local_dataset_dir=local_dir,
                expected_stateful_sha256=expected_stateful_sha,
            )
            self.assertEqual(second["copied_files"], [])
            self.assertEqual(
                second["reused_files"],
                ["documents.jsonl", "stateful_turns.jsonl"],
            )

    def test_prepare_resumable_run_dir_handles_start_stub_resume_and_complete(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary) / "drive_run"

            # 1. Missing directory -> start
            action, step = build_train_command(
                run_dir=run_dir,
                max_steps=1000,
                extra_train_args=["--", "--model-config", "pilot"],
                python_executable="python3",
            )[:2]
            self.assertEqual((action, step), ("start", 0))

            # 2. Pre-first-checkpoint disconnect stub -> cleaned & start
            run_dir.mkdir()
            (run_dir / "run_config.json").write_text("{}", encoding="utf-8")
            (run_dir / "metrics.jsonl").write_text("", encoding="utf-8")
            action, step, cmd = build_train_command(
                run_dir=run_dir,
                max_steps=1000,
                extra_train_args=[
                    "--",
                    "--init-from",
                    "/content/drive/base",
                    "--model-config",
                    "pilot",
                ],
                python_executable="python3",
            )
            self.assertEqual((action, step), ("start", 0))
            self.assertIn("--init-from", cmd)
            self.assertNotIn("--resume", cmd)
            self.assertFalse((run_dir / "run_config.json").exists())

            # 3. Verified partial checkpoint -> seamless --resume latest (and strips --init-from)
            ckpt = run_dir / "step_00000500.pt"
            ckpt.write_bytes(b"fake-checkpoint-bytes")
            ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            (run_dir / "latest.json").write_text(
                json.dumps(
                    {
                        "checkpoint": ckpt.name,
                        "completed_steps": 500,
                        "sha256": ckpt_sha,
                    }
                ),
                encoding="utf-8",
            )
            action, step, cmd = build_train_command(
                run_dir=run_dir,
                max_steps=1000,
                extra_train_args=[
                    "--",
                    "--init-from",
                    "/content/drive/base",
                    "--model-config",
                    "pilot",
                ],
                python_executable="python3",
            )
            self.assertEqual((action, step), ("resume", 500))
            self.assertNotIn("--init-from", cmd)
            self.assertNotIn("/content/drive/base", cmd)
            self.assertEqual(cmd[-2:], ["--resume", "latest"])

            # 4. Already completed run -> complete (skip)
            action, step, cmd = build_train_command(
                run_dir=run_dir,
                max_steps=500,
                extra_train_args=["--", "--model-config", "pilot"],
                python_executable="python3",
            )
            self.assertEqual((action, step), ("complete", 500))
            self.assertEqual(cmd, [])

            # 5. Corrupted checkpoint hash on Drive -> fail closed
            ckpt.write_bytes(b"corrupted-write")
            with self.assertRaisesRegex(ColabRunnerError, "SHA-256 mismatch"):
                prepare_resumable_run_dir(run_dir, target_max_steps=1000)


if __name__ == "__main__":
    unittest.main()
