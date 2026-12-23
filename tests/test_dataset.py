import json
import re
import tempfile
import unittest
from pathlib import Path

from auroralm import dataset as dataset_module
from auroralm.config import ACTIVATION_CEILING, REGULATOR_NAMES
from auroralm.dataset import (
    SYNTHETIC_ALIGNMENT_QUALITY,
    SYNTHETIC_ROLLOUT_SOURCE,
    SYNTHETIC_ROLLOUTS_FILENAME,
    DatasetError,
    prepare_dataset,
    write_dataset,
)
from auroralm.readiness_gate import evaluate_state_material_gate
from auroralm.state_schema import (
    EMOTION_COUNT,
    SCHEMA_FINGERPRINT,
    SCHEMA_VERSION,
    STATE_SOURCE,
)


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def valid_state_record():
    return {
        "schema_version": SCHEMA_VERSION,
        "schema_fingerprint": SCHEMA_FINGERPRINT,
        "captured_at": "2026-07-27T12:00:00+00:00",
        "source": STATE_SOURCE,
        "values": [0.0] * EMOTION_COUNT,
    }


def valid_regulators():
    values = {name: 0.5 for name in REGULATOR_NAMES}
    values["dominant_valence"] = -0.25
    return values


class DatasetFixture:
    def __init__(self, root):
        self.root = Path(root)
        self.journal = self.root / "journal.json"
        self.memories = self.root / "memories.json"
        self.sessions = self.root / "sessions"
        self.sessions.mkdir()

        write_json(
            self.journal,
            [
                {
                    "timestamp": "2026-07-01T10:00:00+00:00",
                    "trigger": "settling",
                    "entry": "  Aurora   notices a signal. ",
                    "tension_at_writing": 0.1,
                    "coherence_at_writing": 0.8,
                    "bias_at_writing": 0.0,
                    "pfc_state": "express",
                    "raw_fragments": ["must never enter output"],
                    "context": {
                        "last_input": "What did you notice?",
                        "last_response": "A quiet signal.",
                        "private_metadata": "excluded",
                    },
                },
                {
                    "timestamp": "2026-07-01T10:01:00+00:00",
                    "trigger": "settled",
                    "entry": "aurora notices a signal.",
                    "tension_at_writing": 0.0,
                    "bias_at_writing": 0.0,
                    "context": {},
                },
            ],
        )
        write_json(
            self.memories,
            {
                "prediction_bias": 0.0,
                "memories": [
                    {
                        "summary": "A remembered garden.",
                        "memory_type": "self",
                        "weight": 0.8,
                        "embedding": [0.1, 0.2, 0.3],
                        "metadata": {
                            "encoding_emotion": "calm",
                            "secret": "excluded",
                        },
                    }
                ],
            },
        )

        session = {
            "format_version": 1,
            "session_id": "session-1",
            "timestamp": "2026-07-27T12:00:00+00:00",
            "turn": 1,
            "source": "omi",
            "input_text": "Are you there?",
            "output_text": "I am listening.",
            "expressed": True,
            "aurora_state": valid_state_record(),
            "cognitive_regulators": valid_regulators(),
            "events": {
                "dominant_emotion": "calm",
                "unapproved": "excluded",
            },
        }
        (self.sessions / "aurora_training_session-1.jsonl").write_text(
            json.dumps(session) + "\n",
            encoding="utf-8",
        )

    def prepare(self, **overrides):
        options = {
            "journal_path": self.journal,
            "memories_path": self.memories,
            "sessions_dir": self.sessions,
            "seed": "test-seed",
            "validation_fraction": 0.25,
            "min_chars": 3,
        }
        options.update(overrides)
        return prepare_dataset(**options)


class TestDatasetBuilder(unittest.TestCase):
    def test_allowlist_excludes_embeddings_fragments_and_private_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = DatasetFixture(temporary)
            prepared = fixture.prepare()
            serialised = json.dumps(prepared, sort_keys=True)

            self.assertNotIn("embedding", serialised)
            self.assertNotIn("must never enter output", serialised)
            self.assertNotIn("private_metadata", serialised)
            self.assertNotIn('"secret"', serialised)
            self.assertNotIn('"unapproved"', serialised)

    def test_documents_are_deduplicated_after_text_normalisation(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = DatasetFixture(temporary)
            prepared = fixture.prepare()

            self.assertEqual(len(prepared["documents"]), 2)
            self.assertEqual(
                prepared["summary"]["documents"]["duplicates_removed"],
                1,
            )

    def test_legacy_and_stateful_turns_are_kept_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = DatasetFixture(temporary)
            prepared = fixture.prepare()

            self.assertEqual(len(prepared["legacy_turns"]), 1)
            self.assertEqual(
                prepared["legacy_turns"][0]["alignment_quality"],
                "legacy_unverified",
            )
            self.assertIsNone(prepared["legacy_turns"][0]["aurora_state"])

            self.assertEqual(len(prepared["stateful_turns"]), 1)
            self.assertEqual(
                prepared["stateful_turns"][0]["alignment_quality"],
                "exact_turn_capture",
            )
            self.assertEqual(
                len(prepared["stateful_turns"][0]["aurora_state"]["values"]),
                EMOTION_COUNT,
            )
            self.assertEqual(
                tuple(prepared["stateful_turns"][0]["regulators"]),
                REGULATOR_NAMES,
            )

    def test_splits_and_data_outputs_are_deterministic(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = DatasetFixture(temporary)
            first = fixture.prepare()
            second = fixture.prepare()

            for key in (
                "documents",
                "legacy_turns",
                "stateful_turns",
                "tokenizer_texts",
            ):
                self.assertEqual(first[key], second[key])

            output_one = Path(temporary) / "out-one"
            output_two = Path(temporary) / "out-two"
            write_dataset(first, output_one)
            write_dataset(second, output_two)
            for name in (
                "documents.jsonl",
                "legacy_turns.jsonl",
                "stateful_turns.jsonl",
                "tokenizer_corpus.txt",
            ):
                self.assertEqual(
                    (output_one / name).read_bytes(),
                    (output_two / name).read_bytes(),
                )

    def test_invalid_stateful_record_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = DatasetFixture(temporary)
            session_path = fixture.sessions / "aurora_training_session-1.jsonl"
            record = json.loads(session_path.read_text(encoding="utf-8"))
            record["aurora_state"]["values"] = [0.0] * 170
            session_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(DatasetError, "invalid Aurora state"):
                fixture.prepare()

            record["aurora_state"] = valid_state_record()
            record["cognitive_regulators"]["confidence"] = 1.1
            session_path.write_text(
                json.dumps(record) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetError, "regulator 'confidence'"):
                fixture.prepare()

    def test_regulators_under_the_superseded_v1_key_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = DatasetFixture(temporary)
            session_path = fixture.sessions / "aurora_training_session-1.jsonl"
            record = json.loads(session_path.read_text(encoding="utf-8"))
            record["regulators"] = record.pop("cognitive_regulators")
            session_path.write_text(json.dumps(record) + "\n", encoding="utf-8")

            with self.assertRaisesRegex(DatasetError, "no regulator mapping"):
                fixture.prepare()

    def test_synthetic_teacher_rollouts_stay_isolated_and_cannot_spoof_gate_2(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rollouts_path = root / "teacher_rollouts.jsonl"
            values = [0.0] * EMOTION_COUNT
            values[0] = 0.35
            values[18] = ACTIVATION_CEILING
            rollout_row = {
                "source": SYNTHETIC_ROLLOUT_SOURCE,
                "alignment_quality": SYNTHETIC_ALIGNMENT_QUALITY,
                "rollout_group": "soup-batch-01",
                "turn": 1,
                "timestamp": "2026-12-06T12:00:00+00:00",
                "input_text": "Summarise bounded curiosity in Aurora's column.",
                "output_text": "Curiosity values novel opportunities without altering comparator inference.",
                "expressed": True,
                "teacher_model": "soup-9b-teacher-v1",
                "aurora_state": {
                    "schema_version": SCHEMA_VERSION,
                    "schema_fingerprint": SCHEMA_FINGERPRINT,
                    "captured_at": "2026-12-06T12:00:00+00:00",
                    "source": SYNTHETIC_ROLLOUT_SOURCE,
                    "values": values,
                },
                "cognitive_regulators": valid_regulators(),
            }
            rollouts_path.write_text(
                json.dumps(rollout_row) + "\n",
                encoding="utf-8",
            )

            out_dir = root / "built"
            rc = dataset_module.main(
                [
                    "build",
                    "--synthetic-rollouts",
                    str(rollouts_path),
                    "--output",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)

            manifest = json.loads(
                (out_dir / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["summary"]["stateful_turns"]["total"], 0)
            self.assertEqual(manifest["summary"]["synthetic_rollouts"]["total"], 1)
            self.assertIn(SYNTHETIC_ROLLOUTS_FILENAME, manifest["outputs"])
            self.assertEqual((out_dir / "stateful_turns.jsonl").read_bytes(), b"")
            self.assertEqual((out_dir / "tokenizer_corpus.txt").read_bytes(), b"")

            written = json.loads(
                (out_dir / SYNTHETIC_ROLLOUTS_FILENAME).read_text(encoding="utf-8")
            )
            self.assertEqual(written["source"], SYNTHETIC_ROLLOUT_SOURCE)
            self.assertEqual(
                written["aurora_state"]["source"],
                SYNTHETIC_ROLLOUT_SOURCE,
            )
            self.assertEqual(
                written["alignment_quality"],
                SYNTHETIC_ALIGNMENT_QUALITY,
            )

            # Gate 2 stays BLOCKED when only synthetic rollouts exist.
            gate_2 = evaluate_state_material_gate(dataset_dir=out_dir)
            self.assertEqual(gate_2["status"], "BLOCKED")

            # Spoofing STATE_SOURCE, exceeding ACTIVATION_CEILING, or bad regulators fail closed.
            spoofed = dict(
                rollout_row,
                aurora_state={**rollout_row["aurora_state"], "source": STATE_SOURCE},
            )
            rollouts_path.write_text(json.dumps(spoofed) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetError, "aurora_state.source"):
                prepare_dataset(synthetic_rollout_paths=[rollouts_path])

            above_ceiling = dict(
                rollout_row,
                aurora_state={
                    **rollout_row["aurora_state"],
                    "values": [ACTIVATION_CEILING + 1e-4] + [0.0] * (EMOTION_COUNT - 1),
                },
            )
            rollouts_path.write_text(json.dumps(above_ceiling) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetError, "calibration ceiling"):
                prepare_dataset(synthetic_rollout_paths=[rollouts_path])

            bad_regs = dict(
                rollout_row,
                cognitive_regulators={**valid_regulators(), "arousal": -0.1},
            )
            rollouts_path.write_text(json.dumps(bad_regs) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(DatasetError, "regulator 'arousal'"):
                prepare_dataset(synthetic_rollout_paths=[rollouts_path])

    def test_code_jsonl_preserves_newlines_and_indentation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code_path = root / "python_edu.jsonl"
            snippet = "def add_numbers(a, b):\r\n    result = a + b  \r\n\r\n    return result\n"
            code_path.write_text(
                json.dumps({"text": snippet}) + "\n",
                encoding="utf-8",
            )
            out_dir = root / "code_built"
            rc = dataset_module.main(
                [
                    "build",
                    "--code-jsonl",
                    str(code_path),
                    "--output",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            doc = json.loads(
                (out_dir / "documents.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertEqual(
                doc["text"],
                "def add_numbers(a, b):\n    result = a + b\n\n    return result",
            )

    def test_prebuilt_stateful_turns_preserves_exact_sha256_and_rejects_tampering(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = DatasetFixture(root)
            for idx, emotion_val in enumerate((0.25, 0.40, 0.55), start=2):
                extra_state = valid_state_record()
                ts = f"2026-07-2{idx}T12:00:00+00:00"
                extra_state["captured_at"] = ts
                extra_state["values"][idx] = emotion_val
                extra_session = {
                    "format_version": 1,
                    "session_id": f"session-extra-{idx}",
                    "timestamp": ts,
                    "turn": 1,
                    "source": "omi",
                    "input_text": f"Status check {idx}.",
                    "output_text": f"Signal steady {idx}.",
                    "expressed": True,
                    "aurora_state": extra_state,
                    "cognitive_regulators": valid_regulators(),
                    "events": {"dominant_emotion": "curiosity"},
                }
                (fixture.sessions / f"aurora_training_session-{idx}.jsonl").write_text(
                    json.dumps(extra_session) + "\n",
                    encoding="utf-8",
                )
            first_out = root / "v1_dataset"
            first_manifest = write_dataset(fixture.prepare(), first_out)
            prebuilt_stateful = first_out / "stateful_turns.jsonl"

            new_general = root / "general_250m.txt"
            new_general.write_text(
                "Educational prose paragraph one.\n\nEducational prose paragraph two.\n",
                encoding="utf-8",
            )
            new_code = root / "python_edu.jsonl"
            new_code.write_text(
                json.dumps({"text": "def square(x):\n    return x * x\n"}) + "\n",
                encoding="utf-8",
            )

            second_out = root / "v2_dataset"
            rc = dataset_module.main(
                [
                    "build",
                    "--general-text",
                    str(new_general),
                    "--code-jsonl",
                    str(new_code),
                    "--prebuilt-stateful-turns",
                    str(prebuilt_stateful),
                    "--output",
                    str(second_out),
                ]
            )
            self.assertEqual(rc, 0)

            self.assertEqual(
                (second_out / "stateful_turns.jsonl").read_bytes(),
                prebuilt_stateful.read_bytes(),
            )
            second_manifest = json.loads(
                (second_out / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                second_manifest["outputs"]["stateful_turns.jsonl"],
                first_manifest["outputs"]["stateful_turns.jsonl"],
            )
            self.assertEqual(
                second_manifest["summary"]["stateful_turns"],
                first_manifest["summary"]["stateful_turns"],
            )
            self.assertTrue(
                any(
                    src["kind"] == "prebuilt_stateful_turns_jsonl"
                    for src in second_manifest["sources"]
                )
            )
            gate_2 = evaluate_state_material_gate(dataset_dir=second_out)
            self.assertEqual(gate_2["status"], "PASS")

            # Mutually exclusive with --sessions-dir.
            with self.assertRaisesRegex(DatasetError, "Cannot combine"):
                prepare_dataset(
                    sessions_dir=fixture.sessions,
                    prebuilt_stateful_turns_path=prebuilt_stateful,
                )

            # Rejects unallowlisted extra keys, synthetic rollout spoofing, and above-ceiling values.
            base_row = json.loads(
                prebuilt_stateful.read_text(encoding="utf-8").splitlines()[0]
            )
            tampered_extra = root / "tampered_extra.jsonl"
            tampered_extra.write_text(
                json.dumps({**base_row, "raw_fragments": ["forbidden"]}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetError, "violate allowlist"):
                prepare_dataset(prebuilt_stateful_turns_path=tampered_extra)

            tampered_synth = root / "tampered_synth.jsonl"
            tampered_synth.write_text(
                json.dumps(
                    {
                        **base_row,
                        "aurora_state": {
                            **base_row["aurora_state"],
                            "source": SYNTHETIC_ROLLOUT_SOURCE,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetError, "state source must be"):
                prepare_dataset(prebuilt_stateful_turns_path=tampered_synth)

            tampered_ceiling = root / "tampered_ceiling.jsonl"
            tampered_ceiling.write_text(
                json.dumps(
                    {
                        **base_row,
                        "aurora_state": {
                            **base_row["aurora_state"],
                            "values": [ACTIVATION_CEILING + 1e-4]
                            + [0.0] * (EMOTION_COUNT - 1),
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetError, "calibration contract"):
                prepare_dataset(prebuilt_stateful_turns_path=tampered_ceiling)

    def test_streaming_paragraph_reader_and_writer_match_reference_bytes(
        self,
    ) -> None:
        cases = (
            "",
            "\n",
            "\n\n",
            "Alpha paragraph.",
            "Alpha line 1\nAlpha line 2",
            "\n\nLeading blank lines.\n \t \n\nSecond 🐍 paragraph 𝕏.\n\n",
            "Windows CRLF one\r\n\r\nWindows CRLF two\r\n   \r\nThree   ",
            "Single newline trailing spaces\n   ",
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for idx, sample in enumerate(cases):
                path = root / f"case_{idx}.txt"
                path.write_bytes(sample.encode("utf-8"))
                expected = re.split(r"\n\s*\n+", path.read_text(encoding="utf-8"))
                actual = list(dataset_module._iter_general_paragraphs(path))
                self.assertEqual(actual, expected, msg=f"case {idx}: {sample!r}")

            general_path = root / "ucs4_general.txt"
            general_path.write_text(
                "\n\nFirst UCS-4 paragraph 🐍 with math 𝕏.\n\n"
                "Second paragraph — em-dash and spaces.\n\n",
                encoding="utf-8",
            )
            code_path = root / "single_line_code.jsonl"
            code_path.write_text(
                json.dumps({"text": "value =   42"}) + "\n",
                encoding="utf-8",
            )
            fixture = DatasetFixture(root)
            prepared = fixture.prepare(
                general_text_paths=[general_path],
                code_jsonl_paths=[code_path],
                validation_fraction=0.01,
            )
            out_dir = root / "stream_out"
            manifest = write_dataset(prepared, out_dir)

            self.assertEqual(
                (out_dir / "documents.jsonl").read_bytes(),
                dataset_module._jsonl_bytes(prepared["documents"]),
            )
            self.assertEqual(
                (out_dir / "stateful_turns.jsonl").read_bytes(),
                dataset_module._jsonl_bytes(prepared["stateful_turns"]),
            )
            expected_tok_bytes = ("\n".join(prepared["tokenizer_texts"]) + "\n").encode(
                "utf-8"
            )
            self.assertEqual(
                (out_dir / "tokenizer_corpus.txt").read_bytes(),
                expected_tok_bytes,
            )
            self.assertEqual(
                manifest["outputs"]["tokenizer_corpus.txt"]["bytes"],
                len(expected_tok_bytes),
            )
            self.assertIn("value = 42", prepared["tokenizer_texts"])
            self.assertNotIn("value =   42", prepared["tokenizer_texts"])


if __name__ == "__main__":
    unittest.main()
