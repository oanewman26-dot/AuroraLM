import json
import tempfile
import unittest
from pathlib import Path

from auroralm import smollm_sampler
from auroralm.smollm_sampler import (
    SamplerError,
    SourceSpec,
    deterministic_page_indices,
    sample_source,
)


class FakeRows:
    def __init__(self, rows_by_config):
        self.rows_by_config = rows_by_config

    def __call__(self, config, offset, length):
        rows = self.rows_by_config[config]
        wrappers = [
            {"row_idx": index, "row": rows[index]}
            for index in range(offset, min(offset + length, len(rows)))
        ]
        return {"rows": wrappers, "num_rows_total": len(rows)}


class TestSmolLMSampler(unittest.TestCase):
    def test_page_order_is_deterministic_and_complete(self):
        first = deterministic_page_indices(
            total_rows=250,
            page_size=100,
            seed="same",
        )
        second = deterministic_page_indices(
            total_rows=250,
            page_size=100,
            seed="same",
        )
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), [0, 1, 2])

    def test_fineweb_quality_filter_and_token_budget(self):
        rows = [
            {
                "text": f"Document {index}",
                "id": f"id-{index}",
                "metadata": {
                    "int_score": 3 if index == 0 else 5,
                    "language": "en",
                    "language_score": 0.99,
                    "token_count": 10,
                },
            }
            for index in range(8)
        ]
        sample = sample_source(
            SourceSpec(
                config="fineweb-edu-dedup",
                output_name="fineweb.txt",
                token_budget=30,
                minimum_score=4,
            ),
            seed="test",
            page_size=8,
            fetcher=FakeRows({"fineweb-edu-dedup": rows}),
            progress=None,
        )

        self.assertGreaterEqual(sample["token_count"], 30)
        self.assertEqual(sample["document_count"], 3)
        self.assertEqual(sample["filtered_rows"], 1)

    def test_cosmopedia_duplicate_text_is_removed(self):
        rows = [
            {
                "text": "Repeated document",
                "token_length": 10,
                "audience": "general",
                "format": "story",
                "seed_data": "test",
            },
            {
                "text": " repeated   document ",
                "token_length": 10,
                "audience": "general",
                "format": "story",
                "seed_data": "test",
            },
            {
                "text": "Unique document",
                "token_length": 10,
                "audience": "general",
                "format": "textbook",
                "seed_data": "test",
            },
        ]
        sample = sample_source(
            SourceSpec(
                config="cosmopedia-v2",
                output_name="cosmopedia.txt",
                token_budget=20,
            ),
            seed="test",
            page_size=3,
            fetcher=FakeRows({"cosmopedia-v2": rows}),
            progress=None,
        )

        self.assertEqual(sample["document_count"], 2)
        self.assertEqual(sample["duplicate_rows"], 1)

    def test_python_edu_preserves_indentation_and_rejects_unhydrated_blobs(self):
        unhydrated = [{"blob_id": "abc", "int_score": 5, "token_count": 12}]
        with self.assertRaisesRegex(SamplerError, "hydrate Software Heritage"):
            sample_source(
                SourceSpec(
                    config="python-edu",
                    output_name="python_edu.jsonl",
                    token_budget=10,
                    minimum_score=4,
                ),
                seed="test",
                page_size=4,
                fetcher=FakeRows({"python-edu": unhydrated}),
                progress=None,
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shard = root / "py_shard.jsonl"
            rows = [
                {
                    "text": "x = 1",
                    "int_score": 2,
                    "token_count": 10,
                    "blob_id": "low",
                },
                {
                    "text": "def add_numbers(a, b):\n    return a + b\n",
                    "int_score": 5,
                    "token_count": 15,
                    "blob_id": "ok-1",
                    "repo_name": "demo/math",
                },
            ]
            shard.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            out_dir = root / "sampled"
            rc = smollm_sampler.main(
                [
                    "--output-dir",
                    str(out_dir),
                    "--fineweb-tokens",
                    "0",
                    "--cosmopedia-tokens",
                    "0",
                    "--python-edu-tokens",
                    "10",
                    "--python-edu-min-score",
                    "4",
                    "--local-jsonl",
                    f"python-edu={shard}",
                    "--offline-revision-sha",
                    "3ba9d605774198c5868892d7a8deda78031a781f",
                ]
            )
            self.assertEqual(rc, 0)
            exported = json.loads(
                (out_dir / "python_edu.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertEqual(
                exported["text"],
                "def add_numbers(a, b):\n    return a + b",
            )


if __name__ == "__main__":
    unittest.main()
