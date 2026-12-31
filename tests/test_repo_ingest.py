import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from pyrolysis_lignocellulosic_ai_training import repo_ingest


class RepoIngestTests(unittest.TestCase):
    def test_chunk_text_respects_size_and_overlap(self):
        chunks = repo_ingest.chunk_text("0123456789abcdefghij", chunk_chars=10, overlap_chars=3)

        self.assertEqual(chunks, ["0123456789", "789abcdefg", "efghij"])
        self.assertTrue(all(len(chunk) <= 10 for chunk in chunks))

    def test_chunk_text_rejects_invalid_size_and_overlap(self):
        invalid_options = [
            {"chunk_chars": 0, "overlap_chars": 0},
            {"chunk_chars": -1, "overlap_chars": 0},
            {"chunk_chars": 5, "overlap_chars": -1},
            {"chunk_chars": 5, "overlap_chars": 5},
        ]

        for options in invalid_options:
            with self.subTest(options=options), self.assertRaises(ValueError):
                repo_ingest.chunk_text("longer than one chunk", **options)

    def test_parse_args_rejects_invalid_chunk_settings(self):
        invalid_arguments = [
            ("--chunk-chars", "0"),
            ("--overlap-chars", "-1"),
            ("--chunk-chars", "10", "--overlap-chars", "10"),
            ("--max-file-kb", "0"),
        ]

        for arguments in invalid_arguments:
            with self.subTest(arguments=arguments):
                stderr = io.StringIO()
                with (
                    mock.patch.object(sys, "argv", ["repo_ingest.py", *arguments]),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as raised,
                ):
                    repo_ingest.parse_args()

                self.assertEqual(raised.exception.code, 2)
                self.assertIn("error:", stderr.getvalue())

    def test_parse_args_rejects_nonexistent_repo_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_root = Path(tmpdir) / "missing"
            stderr = io.StringIO()
            with (
                mock.patch.object(sys, "argv", ["repo_ingest.py", "--repo-root", str(repo_root)]),
                redirect_stderr(stderr),
                self.assertRaises(SystemExit) as raised,
            ):
                repo_ingest.parse_args()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("--repo-root must be an existing directory", stderr.getvalue())

    def test_build_repo_corpus_writes_chunk_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo_root = root / "repo"
            repo_root.mkdir()
            (repo_root / "notes.md").write_text("0123456789abcdefghij", encoding="utf-8")
            output = root / "repo_chunks.jsonl"

            file_count, chunk_count = repo_ingest.build_repo_corpus(
                repo_root=repo_root,
                output_jsonl=output,
                chunk_chars=10,
                overlap_chars=3,
                max_file_kb=1,
                include_hidden=False,
            )

            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual((file_count, chunk_count), (1, 3))
        self.assertEqual([record["path"] for record in records], ["notes.md"] * 3)
        self.assertEqual([record["id"] for record in records], [f"repo:notes.md:{i}" for i in range(1, 4)])
        self.assertEqual([record["title"] for record in records], ["repo::notes.md"] * 3)
        self.assertEqual([record["url"] for record in records], ["repo://notes.md"] * 3)
        self.assertEqual([record["text"] for record in records], ["0123456789", "789abcdefg", "efghij"])

    def test_build_repo_corpus_filters_paths_relative_to_repo_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo_root = root / "build" / "repo"
            (repo_root / ".hidden").mkdir(parents=True)
            (repo_root / "node_modules").mkdir()
            (repo_root / "notes.md").write_text("visible", encoding="utf-8")
            (repo_root / ".secret.md").write_text("hidden file", encoding="utf-8")
            (repo_root / ".hidden" / "notes.md").write_text("hidden directory", encoding="utf-8")
            (repo_root / "node_modules" / "notes.md").write_text("dependency", encoding="utf-8")
            (repo_root / "image.png").write_bytes(b"not text")
            (repo_root / "large.md").write_text("x" * 1025, encoding="utf-8")

            visible_output = root / "visible.jsonl"
            visible_counts = repo_ingest.build_repo_corpus(
                repo_root=repo_root,
                output_jsonl=visible_output,
                chunk_chars=100,
                overlap_chars=0,
                max_file_kb=1,
                include_hidden=False,
            )

            hidden_output = root / "hidden.jsonl"
            hidden_counts = repo_ingest.build_repo_corpus(
                repo_root=repo_root,
                output_jsonl=hidden_output,
                chunk_chars=100,
                overlap_chars=0,
                max_file_kb=1,
                include_hidden=True,
            )
            visible_records = [json.loads(line) for line in visible_output.read_text(encoding="utf-8").splitlines()]
            hidden_records = [json.loads(line) for line in hidden_output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(visible_counts, (1, 1))
        self.assertEqual([record["path"] for record in visible_records], ["notes.md"])
        self.assertEqual(hidden_counts, (3, 3))
        self.assertEqual(
            {record["path"] for record in hidden_records},
            {"notes.md", ".secret.md", ".hidden/notes.md"},
        )

    def test_build_repo_corpus_rejects_invalid_options_before_opening_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            repo_root = root / "repo"
            repo_root.mkdir()
            output = root / "repo_chunks.jsonl"
            output.write_text("existing output\n", encoding="utf-8")

            invalid_options = [
                {"chunk_chars": 0, "overlap_chars": 0, "max_file_kb": 1},
                {"chunk_chars": 10, "overlap_chars": 10, "max_file_kb": 1},
                {"chunk_chars": 10, "overlap_chars": 0, "max_file_kb": 0},
            ]
            for options in invalid_options:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    repo_ingest.build_repo_corpus(
                        repo_root=repo_root,
                        output_jsonl=output,
                        include_hidden=False,
                        **options,
                    )

            self.assertEqual(output.read_text(encoding="utf-8"), "existing output\n")

    def test_build_repo_corpus_rejects_invalid_roots_before_opening_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            output = root / "repo_chunks.jsonl"
            output.write_text("existing output\n", encoding="utf-8")
            missing_root = root / "missing"
            file_root = root / "not-a-directory"
            file_root.write_text("not a directory", encoding="utf-8")

            for repo_root, exception in (
                (missing_root, FileNotFoundError),
                (file_root, NotADirectoryError),
            ):
                with self.subTest(repo_root=repo_root), self.assertRaises(exception):
                    repo_ingest.build_repo_corpus(
                        repo_root=repo_root,
                        output_jsonl=output,
                        chunk_chars=10,
                        overlap_chars=0,
                        max_file_kb=1,
                        include_hidden=False,
                    )

            self.assertEqual(output.read_text(encoding="utf-8"), "existing output\n")
