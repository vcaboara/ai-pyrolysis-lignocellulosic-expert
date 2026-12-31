import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "pyrolysis_lignocellulosic_ai_training"
sys.path.insert(0, str(PACKAGE_DIR))
try:
    shell = importlib.import_module("pyrolysis_lignocellulosic_ai_training.interactive_shell")
    local_rag = importlib.import_module("pyrolysis_lignocellulosic_ai_training.local_rag")
finally:
    sys.path.pop(0)

ChunkRecord = local_rag.ChunkRecord
build_index = local_rag.build_index
load_index = local_rag.load_index


def write_corpus(path: Path, text: str = "Lignocellulosic biomass pyrolysis produces biochar and syngas.") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "id": "chunk-1",
        "url": "repo://notes.md",
        "title": "Pyrolysis notes",
        "text": text,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")


class InteractiveShellTests(unittest.TestCase):
    def test_ensure_index_builds_index_from_corpus(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            corpus_path = root / "repo_chunks.jsonl"
            index_dir = root / "index"
            write_corpus(corpus_path)

            shell.ensure_index(index_dir, [corpus_path])

            _, _, records = load_index(index_dir)

        self.assertEqual([record.chunk_id for record in records], ["chunk-1"])

    def test_ensure_index_rebuilds_incomplete_index(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            corpus_path = root / "repo_chunks.jsonl"
            index_dir = root / "index"
            index_dir.mkdir()
            (index_dir / "vectorizer.joblib").write_bytes(b"incomplete")
            write_corpus(corpus_path)

            shell.ensure_index(index_dir, [corpus_path])

            _, _, records = load_index(index_dir)

        self.assertEqual([record.chunk_id for record in records], ["chunk-1"])

    def test_ensure_index_keeps_complete_index_without_corpora(self):
        record = ChunkRecord("existing", "repo", "repo://existing", "Existing", "Saved index content.")
        with tempfile.TemporaryDirectory() as temp_dir:
            index_dir = Path(temp_dir) / "index"
            build_index([record], index_dir)

            shell.ensure_index(index_dir, [])

            _, _, records = load_index(index_dir)

        self.assertEqual([item.chunk_id for item in records], ["existing"])

    def test_ensure_index_rejects_missing_corpus_records(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(SystemExit, "No corpus records found"):
                shell.ensure_index(Path(temp_dir) / "index", [])

    def test_rebuild_index_handles_empty_and_nonempty_corpora(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index_dir = root / "index"
            corpus_path = root / "repo_chunks.jsonl"

            self.assertEqual(shell.rebuild_index(index_dir, []), "No corpus records found.")

            write_corpus(corpus_path)
            message = shell.rebuild_index(index_dir, [corpus_path])
            _, _, records = load_index(index_dir)

        self.assertIn("Index rebuilt with 1 chunks", message)
        self.assertEqual([record.chunk_id for record in records], ["chunk-1"])

    def test_run_query_uses_retrieved_evidence_for_each_mode(self):
        record = ChunkRecord(
            "chunk-1",
            "repo",
            "repo://notes.md",
            "Pyrolysis notes",
            "Lignocellulosic biomass pyrolysis produces biochar and syngas.",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            index_dir = Path(temp_dir) / "index"
            build_index([record], index_dir)

            answer = shell.run_query(
                "What does biomass pyrolysis produce?",
                shell.SessionConfig(use_llm=False, source_filter="repo"),
                index_dir,
            )
            feasibility = shell.run_query(
                "What does biomass pyrolysis produce?",
                shell.SessionConfig(mode="feasibility", use_llm=False, source_filter="repo"),
                index_dir,
            )

        self.assertIn("biochar and syngas", answer)
        self.assertIn("[S1]", answer)
        self.assertIn("## Facts", feasibility)
        self.assertIn("## Recommended Next Validation Steps", feasibility)

    def test_print_help_lists_supported_commands(self):
        output = io.StringIO()
        with redirect_stdout(output):
            shell.print_help()

        self.assertIn("/repo-sync", output.getvalue())
        self.assertIn("/dedupe on|off", output.getvalue())

    def test_show_config_prints_active_settings(self):
        cfg = shell.SessionConfig(
            mode="feasibility",
            top_k=3,
            model="test-model",
            use_llm=False,
            source_filter="repo",
            external_boost=0.5,
            dedupe_sources=False,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            shell.show_config(cfg, Path("test-index"))

        self.assertIn("- mode: feasibility", output.getvalue())
        self.assertIn("- top_k: 3", output.getvalue())
        self.assertIn("- model: test-model", output.getvalue())
        self.assertIn("- llm: off", output.getvalue())
        self.assertIn("- source_filter: repo", output.getvalue())
        self.assertIn("- external_boost: 0.5", output.getvalue())
        self.assertIn("- dedupe_sources: off", output.getvalue())

    def test_parse_args_reads_cli_overrides(self):
        with mock.patch(
            "sys.argv",
            [
                "interactive_shell.py",
                "--index-dir",
                "test-index",
                "--repo-root",
                "test-repo",
                "--repo-output",
                "test.jsonl",
                "--mode",
                "feasibility",
                "--top-k",
                "4",
                "--model",
                "test-model",
                "--no-llm",
                "--source-filter",
                "repo",
            ],
        ):
            args = shell.parse_args()

        self.assertEqual(args.index_dir, "test-index")
        self.assertEqual(args.repo_root, "test-repo")
        self.assertEqual(args.repo_output, "test.jsonl")
        self.assertEqual(args.mode, "feasibility")
        self.assertEqual(args.top_k, 4)
        self.assertEqual(args.model, "test-model")
        self.assertTrue(args.no_llm)
        self.assertEqual(args.source_filter, "repo")

    def test_main_runs_commands_and_repo_sync_without_external_services(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            repo_root = root / "source"
            repo_root.mkdir()
            (repo_root / "notes.md").write_text(
                "Lignocellulosic biomass pyrolysis produces biochar and syngas.",
                encoding="utf-8",
            )
            repo_output = root / "repo_corpus" / "repo_chunks.jsonl"
            write_corpus(repo_output, "Initial biomass pyrolysis notes.")
            index_dir = root / "index"
            arguments = [
                "interactive_shell.py",
                "--index-dir",
                str(index_dir),
                "--repo-root",
                str(repo_root),
                "--repo-output",
                str(repo_output),
                "--no-llm",
            ]
            commands = [
                "/help",
                "/mode feasibility",
                "/topk 2",
                "/model test-model",
                "/llm off",
                "/filter repo",
                "/boost 0.25",
                "/dedupe off",
                "/show",
                "/reindex",
                "/repo-sync",
                "What does biomass pyrolysis produce?",
                "/quit",
            ]
            output = io.StringIO()
            with (
                mock.patch("sys.argv", arguments),
                mock.patch.object(shell, "DEFAULT_CORPORA", [repo_output]),
                mock.patch("builtins.input", side_effect=commands),
                redirect_stdout(output),
            ):
                shell.main()

        result = output.getvalue()
        self.assertIn("mode set to feasibility", result)
        self.assertIn("top_k set to 2", result)
        self.assertIn("model set to test-model", result)
        self.assertIn("llm disabled", result)
        self.assertIn("source_filter set to repo", result)
        self.assertIn("external_boost set to 0.25", result)
        self.assertIn("dedupe disabled", result)
        self.assertIn("Index rebuilt with 1 chunks", result)
        self.assertIn("repo corpus updated:", result)
        self.assertIn("## Facts", result)
        self.assertIn("Exiting.", result)

    def test_main_exits_on_end_of_input_or_keyboard_interrupt(self):
        for input_exception in (EOFError, KeyboardInterrupt):
            with self.subTest(input_exception=input_exception):
                output = io.StringIO()
                with (
                    mock.patch("sys.argv", ["interactive_shell.py", "--no-llm"]),
                    mock.patch.object(shell, "ensure_index"),
                    mock.patch("builtins.input", side_effect=input_exception),
                    redirect_stdout(output),
                ):
                    shell.main()

                self.assertIn("Exiting.", output.getvalue())
