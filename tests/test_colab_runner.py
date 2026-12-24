from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import tempfile
import unittest
from collections.abc import Iterator, Sequence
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
    FROZEN_SMOLLM_REVISION,
    FROZEN_V4_STATEFUL_SHA256,
    PROJECT_ROOT,
    ColabRunnerError,
    bootstrap_repo,
    build_train_command,
    hydrate_smollm_shards,
    parse_version_triple,
    prepare_resumable_run_dir,
    query_nvidia_smi,
    run_stage_g0_smoke,
    stage_dataset_to_scratch,
    verify_drive_mount,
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
    def test_parse_version_triple_handles_cuda13_and_dev_suffixes(self) -> None:
        self.assertEqual(parse_version_triple("2.15.0+cu130"), (2, 15, 0))
        self.assertEqual(parse_version_triple("2.15.0+cu124"), (2, 15, 0))
        self.assertEqual(parse_version_triple("2.14.1"), (2, 14, 1))
        self.assertEqual(parse_version_triple("2.15"), (2, 15, 0))
        with self.assertRaises(ColabRunnerError):
            parse_version_triple("invalid")

    def test_query_nvidia_smi_parses_colab_pro_t4_driver_metadata(self) -> None:
        fake_completed = subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="Tesla T4, 580.82.07, 15360 MiB\n",
            stderr="",
        )
        with (
            patch("shutil.which", return_value="/usr/bin/nvidia-smi"),
            patch("subprocess.run", return_value=fake_completed),
        ):
            smi = query_nvidia_smi()
            assert smi is not None
            self.assertEqual(smi["gpu_name"], "Tesla T4")
            self.assertEqual(smi["driver_version"], "580.82.07")
            self.assertEqual(smi["memory_total"], "15360 MiB")

    def test_verify_drive_mount_checks_writability_and_fails_when_unmounted(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            mounted = Path(temporary) / "MyDrive"
            mounted.mkdir()
            info = verify_drive_mount(mounted)
            self.assertTrue(info["writable"])
            self.assertEqual(list(mounted.iterdir()), [])

            missing = Path(temporary) / "UnmountedDrive"
            with self.assertRaisesRegex(
                ColabRunnerError,
                "Google Drive mount directory not found",
            ):
                verify_drive_mount(missing)

    def test_verify_torch_and_gpu_validates_t4_sm75_l4_sm89_and_rejects_old_sm(
        self,
    ) -> None:
        t4_props = MagicMock()
        t4_props.total_memory = 16 * (1024**3)

        def emulated_bf16(including_emulation: bool = True) -> bool:
            return including_emulation

        with (
            patch("torch.__version__", "2.15.0+cu130"),
            patch("torch.version.cuda", "13.0"),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_name", return_value="Tesla T4"),
            patch("torch.cuda.get_device_capability", return_value=(7, 5)),
            patch("torch.cuda.get_device_properties", return_value=t4_props),
            patch("torch.cuda.is_bf16_supported", side_effect=emulated_bf16),
            patch(
                "scripts.colab_runner.query_nvidia_smi",
                return_value={
                    "gpu_name": "Tesla T4",
                    "driver_version": "580.82.07",
                    "memory_total": "15360 MiB",
                },
            ),
        ):
            info = verify_torch_and_gpu(require_t4=True)
            self.assertEqual(info["cuda_version"], "13.0")
            self.assertEqual(info["compute_capability"], "7.5")
            self.assertEqual(info["resolved_amp"], "float16")
            self.assertTrue(info["grad_scaler_enabled"])
            self.assertEqual(info["vram_gib"], 16.0)
            self.assertEqual(info["nvidia_smi"]["driver_version"], "580.82.07")

        l4_props = MagicMock()
        l4_props.total_memory = 24 * (1024**3)
        with (
            patch("torch.__version__", "2.15.0+cu130"),
            patch("torch.version.cuda", "13.0"),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_name", return_value="NVIDIA L4"),
            patch("torch.cuda.get_device_capability", return_value=(8, 9)),
            patch("torch.cuda.get_device_properties", return_value=l4_props),
            patch("torch.cuda.is_bf16_supported", return_value=True),
            patch("scripts.colab_runner.query_nvidia_smi", return_value=None),
        ):
            l4_info = verify_torch_and_gpu(require_t4=False)
            self.assertEqual(l4_info["compute_capability"], "8.9")
            self.assertEqual(l4_info["resolved_amp"], "bfloat16")
            self.assertFalse(l4_info["grad_scaler_enabled"])

        with (
            patch("torch.__version__", "2.15.0+cu130"),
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
            target = Path(temporary) / "AuroraLM"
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
            self.assertIn("AuroraLM.git", recorded[0][0][4])
            self.assertIn("--no-deps", recorded[-1][0])
            self.assertIn("-e", recorded[-1][0])

    def test_stage_dataset_and_stage_g0_smoke_check_end_to_end(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            drive_dir = root / "drive_dataset"
            local_dir = root / "nvme_dataset"
            drive_dir.mkdir()

            long_text = (
                "Aurora observes tension, coherence, salience, and steady context. "
                * 40
            )
            docs_lines = [
                json.dumps(
                    {
                        "format_version": 1,
                        "record_id": f"{split}-{idx}",
                        "split": split,
                        "text": long_text,
                    }
                )
                + "\n"
                for split, count in (("train", 4), ("validation", 2))
                for idx in range(count)
            ]
            docs_path = drive_dir / "documents.jsonl"
            docs_path.write_text("".join(docs_lines), encoding="utf-8")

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

            smoke = run_stage_g0_smoke(
                dataset_dir=local_dir,
                tokenizer_dir=PROJECT_ROOT / "artifacts" / "aurora_bpe_8192_v1",
                device_name="cpu",
                amp="none",
                expected_stateful_sha256=expected_stateful_sha,
            )
            self.assertEqual(smoke["status"], "PASS")
            self.assertEqual(smoke["resumed_steps_verified"], 2)

    def test_prepare_resumable_run_dir_handles_start_stub_resume_amp_lock_and_complete(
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
                    "--upcycle-dense-to-moe",
                    "--model-config",
                    "moe_pilot",
                    "--amp",
                    "auto",
                ],
                python_executable="python3",
            )
            self.assertEqual((action, step), ("start", 0))
            self.assertIn("--init-from", cmd)
            self.assertIn("--upcycle-dense-to-moe", cmd)
            self.assertNotIn("--resume", cmd)
            self.assertFalse((run_dir / "run_config.json").exists())

            # 3. Verified partial checkpoint -> seamless --resume latest, strips --init-from
            # and --upcycle-dense-to-moe, and preserves locked settings.amp.
            (run_dir / "run_config.json").write_text(
                json.dumps({"settings": {"amp": "float16"}}),
                encoding="utf-8",
            )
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
                    "--upcycle-dense-to-moe",
                    "--model-config",
                    "moe_pilot",
                    "--amp",
                    "auto",
                ],
                python_executable="python3",
            )
            self.assertEqual((action, step), ("resume", 500))
            self.assertNotIn("--init-from", cmd)
            self.assertNotIn("/content/drive/base", cmd)
            self.assertNotIn("--upcycle-dense-to-moe", cmd)
            amp_idx = cmd.index("--amp")
            self.assertEqual(cmd[amp_idx + 1], "float16")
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

    def test_hydrate_smollm_shards_filters_hydrates_swh_and_reuses_receipts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out_dir = root / "drive_shards"
            scratch_dir = root / "nvme_scratch"
            download_calls: list[str] = []

            def fake_download(url: str, destination: Path) -> None:
                self.assertIn(FROZEN_SMOLLM_REVISION, url)
                download_calls.append(url)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(url, encoding="utf-8")

            def fake_iter_parquet(
                parquet_path: Path,
                _columns: Sequence[str] | None = None,
            ) -> Iterator[dict[str, object]]:
                url = parquet_path.read_text(encoding="utf-8")
                if "fineweb-edu-dedup" in url:
                    yield {
                        "id": "fw-low",
                        "text": "Low score document.",
                        "metadata": {
                            "int_score": 2,
                            "language": "en",
                            "token_count": 20,
                        },
                    }
                    yield {
                        "id": "fw-ok",
                        "text": "High quality educational prose.",
                        "metadata": {
                            "int_score": 4,
                            "language": "en",
                            "language_score": 0.99,
                            "token_count": 25,
                        },
                    }
                elif "cosmopedia-v2" in url:
                    yield {
                        "text": "Cosmopedia textbook chapter.",
                        "token_length": 18,
                        "audience": "general",
                        "format": "textbook",
                        "seed_data": "openstax",
                    }
                elif "python-edu" in url:
                    yield {
                        "blob_id": "missing-404",
                        "int_score": 5,
                        "repo_name": "org/missing",
                    }
                    yield {
                        "blob_id": "low-score-blob",
                        "int_score": 2,
                        "repo_name": "org/low",
                    }
                    yield {
                        "blob_id": "valid-py-blob",
                        "int_score": 5,
                        "repo_name": "org/math",
                        "src_encoding": "utf-8",
                    }

            swh_blobs = {
                "valid-py-blob": gzip.compress(
                    b"def compute_area(radius):\r\n    return 3.14159 * radius * radius\r\n"
                ),
            }

            def fake_fetch_swh(blob_id: str) -> bytes | None:
                raw = swh_blobs.get(blob_id)
                if raw is None:
                    return None
                return gzip.decompress(raw)

            first = hydrate_smollm_shards(
                output_dir=out_dir,
                scratch_dir=scratch_dir,
                tokenizer_dir=PROJECT_ROOT / "artifacts" / "aurora_bpe_8192_v1",
                fineweb_target_tokens=20,
                cosmopedia_target_tokens=15,
                python_edu_target_tokens=5,
                swh_workers=2,
                shard_counts={
                    "fineweb-edu-dedup": 1,
                    "cosmopedia-v2": 1,
                    "python-edu": 1,
                },
                download_file_fn=fake_download,
                iter_parquet_rows_fn=fake_iter_parquet,
                fetch_swh_blob_fn=fake_fetch_swh,
            )
            self.assertEqual(len(download_calls), 3)
            self.assertEqual(
                first["shards"]["fineweb-edu-dedup"]["status"],
                "hydrated",
            )
            self.assertEqual(first["shards"]["cosmopedia-v2"]["status"], "hydrated")
            self.assertEqual(first["shards"]["python-edu"]["status"], "hydrated")
            self.assertEqual(first["shards"]["python-edu"]["skipped_blobs"], 1)

            py_row = json.loads(
                (out_dir / "python_edu_hydrated.jsonl")
                .read_text(encoding="utf-8")
                .strip()
            )
            self.assertEqual(
                py_row["text"],
                "def compute_area(radius):\n    return 3.14159 * radius * radius",
            )
            self.assertGreaterEqual(py_row["token_count"], 5)

            # Second invocation reuses verified receipts without re-downloading.
            second = hydrate_smollm_shards(
                output_dir=out_dir,
                scratch_dir=scratch_dir,
                tokenizer_dir=PROJECT_ROOT / "artifacts" / "aurora_bpe_8192_v1",
                fineweb_target_tokens=20,
                cosmopedia_target_tokens=15,
                python_edu_target_tokens=5,
                swh_workers=2,
                shard_counts={
                    "fineweb-edu-dedup": 1,
                    "cosmopedia-v2": 1,
                    "python-edu": 1,
                },
                download_file_fn=fake_download,
                iter_parquet_rows_fn=fake_iter_parquet,
                fetch_swh_blob_fn=fake_fetch_swh,
            )
            self.assertEqual(len(download_calls), 3)
            for key in ("fineweb-edu-dedup", "cosmopedia-v2", "python-edu"):
                self.assertEqual(second["shards"][key]["status"], "reused")


if __name__ == "__main__":
    unittest.main()
