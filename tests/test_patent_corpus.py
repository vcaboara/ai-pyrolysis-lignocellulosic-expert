import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from pyrolysis_lignocellulosic_ai_training import patent_corpus


class PatentCorpusTests(unittest.TestCase):
    def test_read_json_records_returns_empty_for_missing_file_and_validates_shape(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "records.json"
            self.assertEqual(patent_corpus._read_json_records(path), [])

            path.write_text(json.dumps([{"patent_code": "US1234567B2"}]), encoding="utf-8")
            self.assertEqual(
                patent_corpus._read_json_records(path),
                [{"patent_code": "US1234567B2"}],
            )

            path.write_text(json.dumps(["not an object"]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "array of objects"):
                patent_corpus._read_json_records(path)

    def test_read_jsonl_records_ignores_blank_lines_and_validates_each_record(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "records.jsonl"
            path.write_text('{"id":"pat_00001"}\n\n{"id":"pat_00002"}\n', encoding="utf-8")
            self.assertEqual(
                patent_corpus._read_jsonl_records(path),
                [{"id": "pat_00001"}, {"id": "pat_00002"}],
            )

            path.write_text('{"id":"pat_00001"}\n[]\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"records\.jsonl:2"):
                patent_corpus._read_jsonl_records(path)

    def test_merge_records_by_key_replaces_matches_and_retains_unfetched_records(self):
        existing: list[dict[str, object]] = [
            {"query_url": "https://example.test/old", "result": "retain"},
            {"query_url": "https://example.test/update", "result": "old"},
        ]
        incoming: list[dict[str, object]] = [
            {"query_url": "https://example.test/update", "result": "new"},
            {"query_url": "https://example.test/new", "result": "added"},
        ]

        merged = patent_corpus._merge_records_by_key(existing, incoming, "query_url")

        self.assertEqual(
            merged,
            [
                {"query_url": "https://example.test/old", "result": "retain"},
                {"query_url": "https://example.test/update", "result": "new"},
                {"query_url": "https://example.test/new", "result": "added"},
            ],
        )

    def test_merge_patent_chunks_updates_by_patent_and_preserves_unique_ids(self):
        existing = [
            {
                "id": "pat_00001",
                "patent_code": "US1111111B2",
                "chunk_index": 1,
                "text": "Old text",
            },
            {
                "id": "pat_00002",
                "patent_code": "US2222222B2",
                "chunk_index": 1,
                "text": "Keep this patent",
            },
        ]
        incoming = [
            {
                "id": "pat_00001",
                "patent_code": "US1111111B2",
                "chunk_index": 1,
                "text": "Updated text",
            },
            {
                "id": "pat_00002",
                "patent_code": "US3333333B2",
                "chunk_index": 1,
                "text": "New patent",
            },
        ]

        merged = patent_corpus._merge_patent_chunks(existing, incoming)

        self.assertEqual(
            [(row["patent_code"], row["id"], row["text"]) for row in merged],
            [
                ("US1111111B2", "pat_00001", "Updated text"),
                ("US2222222B2", "pat_00002", "Keep this patent"),
                ("US3333333B2", "pat_00003", "New patent"),
            ],
        )

    def test_write_corpus_update_decline_preserves_files_and_saves_proposal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            existing = output_dir / "patent_chunks.jsonl"
            existing.write_text("old corpus\n", encoding="utf-8")
            with mock.patch("builtins.input", return_value="n"), redirect_stdout(io.StringIO()):
                applied = patent_corpus._write_corpus_update(
                    output_dir,
                    {"patent_chunks.jsonl": "new corpus\n"},
                    ["US1234567B2"],
                    [],
                    [],
                )

            self.assertFalse(applied)
            self.assertEqual(existing.read_text(encoding="utf-8"), "old corpus\n")
            history_dir = output_dir / patent_corpus.CORPUS_HISTORY_DIR
            self.assertEqual(len(list((history_dir / "proposals").glob("*.diff"))), 1)
            self.assertEqual(
                [path.name for path in history_dir.iterdir() if path.is_dir()],
                ["proposals"],
            )

    def test_write_corpus_update_skips_prompt_when_outputs_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "patent_pages.json").write_text("[]", encoding="utf-8")
            with mock.patch("builtins.input") as confirmation, redirect_stdout(io.StringIO()):
                applied = patent_corpus._write_corpus_update(
                    output_dir,
                    {"patent_pages.json": "[]"},
                    [],
                    [],
                    [],
                )

        self.assertTrue(applied)
        confirmation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
