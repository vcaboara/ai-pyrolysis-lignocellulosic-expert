import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import requests

from pyrolysis_lignocellulosic_ai_training import local_rag as rag
from pyrolysis_lignocellulosic_ai_training.local_rag import (
    ChunkRecord,
    _chunk_records_from_rows,
    _is_ip_query,
    _is_repo_query,
    _source_type_for_path,
    answer_mode,
    build_context,
    build_index,
    call_ollama,
    fallback_answer,
    feasibility_mode,
    load_corpora,
    load_index,
    retrieve,
)


class LocalRagHelperTests(unittest.TestCase):
    def test_source_type_for_path_uses_filename_hints(self):
        self.assertEqual(_source_type_for_path(Path("/tmp/patent_alpha.jsonl")), "patent")
        self.assertEqual(_source_type_for_path(Path("/tmp/repo_beta.jsonl")), "repo")
        self.assertEqual(_source_type_for_path(Path("/tmp/other_data.jsonl")), "external")

    def test_chunk_records_from_rows_maps_fields(self):
        rows = [{"id": "1", "url": "https://example.com/a", "title": "Alpha", "text": "Pyrolysis text"}]

        records = _chunk_records_from_rows(rows, "patent")

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].chunk_id, "1")
        self.assertEqual(records[0].source_type, "patent")
        self.assertEqual(records[0].source_url, "https://example.com/a")
        self.assertEqual(records[0].title, "Alpha")
        self.assertEqual(records[0].text, "Pyrolysis text")

    def test_load_corpora_uses_path_type_and_ignores_missing_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            patent_path = root / "patent_chunks.jsonl"
            repo_path = root / "repo_chunks.jsonl"
            other_path = root / "misc_chunks.jsonl"

            patent_path.write_text(
                json.dumps(
                    {"id": "p1", "url": "https://patent.example/1", "title": "Patent", "text": "Biomass pyrolysis"}
                )
                + "\n"
                + json.dumps(
                    {
                        "id": "p1-duplicate",
                        "url": "https://patent.example/1",
                        "title": "Patent",
                        "text": "Biomass pyrolysis",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            repo_path.write_text(
                json.dumps({"id": "r1", "url": "https://repo.example/1", "title": "Repo", "text": "Gas cleanup"})
                + "\n",
                encoding="utf-8",
            )
            other_path.write_text(
                json.dumps(
                    {"id": "e1", "url": "https://external.example/1", "title": "External", "text": "Thermal conversion"}
                )
                + "\n",
                encoding="utf-8",
            )

            records = load_corpora([patent_path, repo_path, other_path, root / "missing.jsonl"])

        self.assertEqual(len(records), 3)
        self.assertEqual([r.source_type for r in records], ["patent", "repo", "external"])
        self.assertEqual([r.chunk_id for r in records], ["p1", "r1", "e1"])

    def test_build_and_load_index_roundtrip(self):
        records = [
            ChunkRecord("1", "patent", "https://a", "Pyrolysis reactor", "Pyrolysis of biomass improves conversion."),
            ChunkRecord("2", "repo", "https://b", "Reactor notes", "Heat recovery and gas cleaning."),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "index"
            build_index(records, index_dir)
            vectorizer, matrix, loaded = load_index(index_dir)

        self.assertIsNotNone(vectorizer)
        self.assertIsNotNone(matrix)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(loaded[0].chunk_id, "1")
        self.assertEqual(loaded[1].source_type, "repo")

    def test_retrieve_filters_by_source_and_dedupes_urls(self):
        records = [
            ChunkRecord("1", "patent", "https://a", "Pyrolysis reactor", "Biomass pyrolysis is efficient."),
            ChunkRecord("2", "patent", "https://a", "Duplicate patent", "This is the same source URL."),
            ChunkRecord("3", "repo", "https://b", "Repo addendum", "Biochar and gas cleanup details."),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "index"
            build_index(records, index_dir)
            vectorizer, matrix, _ = load_index(index_dir)
            hits = retrieve(
                query="pyrolysis biomass",
                vectorizer=vectorizer,
                matrix=matrix,
                records=records,
                top_k=3,
                external_boost=0.0,
                dedupe_sources=True,
                mode="answer",
                source_filter="patent",
            )

        self.assertTrue(all(item[1].source_type == "patent" for item in hits))
        self.assertEqual(len({item[1].source_url for item in hits}), len(hits))
        self.assertEqual(len(hits), 1)
        self.assertEqual({item[1].source_url for item in hits}, {"https://a"})

    def test_retrieve_returns_top_k_unique_sources_when_available(self):
        records = [
            ChunkRecord("1", "patent", "https://a", "Alpha", "Pyrolysis process detail."),
            ChunkRecord("2", "patent", "https://a", "Duplicate alpha", "Same source URL."),
            ChunkRecord("3", "patent", "https://b", "Bravo", "Biochar gas cleanup detail."),
            ChunkRecord("4", "patent", "https://c", "Charlie", "Conversion reactor design."),
            ChunkRecord("5", "patent", "https://d", "Delta", "Feedstock pretreatment."),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "index"
            build_index(records, index_dir)
            vectorizer, matrix, _ = load_index(index_dir)
            hits = retrieve(
                query="pyrolysis biomass",
                vectorizer=vectorizer,
                matrix=matrix,
                records=records,
                top_k=4,
                external_boost=0.0,
                dedupe_sources=True,
                mode="answer",
                source_filter="patent",
            )

        self.assertEqual(len(hits), 4)
        self.assertEqual(len({item[1].source_url for item in hits}), 4)

    def test_retrieve_dedupe_collapses_to_single_hit_when_same_url_repeats(self):
        records = [
            ChunkRecord("1", "patent", "https://same-source", "Primary", "Pyrolysis process detail."),
            ChunkRecord("2", "patent", "https://same-source", "Duplicate", "Same source URL."),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "index"
            build_index(records, index_dir)
            vectorizer, matrix, _ = load_index(index_dir)
            hits = retrieve(
                query="pyrolysis biomass",
                vectorizer=vectorizer,
                matrix=matrix,
                records=records,
                top_k=2,
                external_boost=0.0,
                dedupe_sources=True,
                mode="answer",
                source_filter="patent",
            )

        self.assertEqual(len(hits), 1)
        self.assertEqual({item[1].source_url for item in hits}, {"https://same-source"})

    def test_retrieve_keeps_source_filter_during_feasibility_patent_boost(self):
        records = [
            ChunkRecord(f"p{i}", "patent", f"patent://{i}", "Pyrolysis patent", "Novelty prior art claims.")
            for i in range(2)
        ] + [
            ChunkRecord(f"r{i}", "repo", f"repo://{i}", "Pyrolysis repo", "Lignocellulosic implementation notes.")
            for i in range(4)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "index"
            build_index(records, index_dir)
            vectorizer, matrix, _ = load_index(index_dir)
            hits = retrieve(
                query="assess novelty for lignocellulosic pyrolysis",
                vectorizer=vectorizer,
                matrix=matrix,
                records=records,
                top_k=4,
                external_boost=0.0,
                dedupe_sources=True,
                mode="feasibility",
                source_filter="repo",
            )

        self.assertEqual(len(hits), 4)
        self.assertTrue(all(record.source_type == "repo" for _, record in hits))

    def test_feasibility_retrieval_includes_patents_when_unfiltered(self):
        records = [
            ChunkRecord(
                f"r{i}",
                "repo",
                f"repo://{i}",
                "Biomass pyrolysis",
                f"Biomass pyrolysis process design detail {i}.",
            )
            for i in range(4)
        ] + [
            ChunkRecord(
                f"p{i}",
                "patent",
                f"patent://{i}",
                "Optical sensor",
                f"Optical sensor instrumentation claim {i}.",
            )
            for i in range(2)
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "index"
            build_index(records, index_dir)
            vectorizer, matrix, _ = load_index(index_dir)
            hits = retrieve(
                query="biomass pyrolysis process",
                vectorizer=vectorizer,
                matrix=matrix,
                records=records,
                top_k=4,
                external_boost=0.0,
                dedupe_sources=True,
                mode="feasibility",
                source_filter="all",
            )

        self.assertEqual(len(hits), 4)
        self.assertGreaterEqual(sum(record.source_type == "patent" for _, record in hits), 2)

    def test_retrieve_rejects_non_positive_top_k_and_ignores_blank_queries(self):
        records = [ChunkRecord("1", "repo", "repo://1", "Pyrolysis", "Biomass conversion notes.")]
        with tempfile.TemporaryDirectory() as tmpdir:
            index_dir = Path(tmpdir) / "index"
            build_index(records, index_dir)
            vectorizer, matrix, _ = load_index(index_dir)

            for top_k in (0, -1):
                with self.subTest(top_k=top_k), self.assertRaisesRegex(ValueError, "top_k"):
                    retrieve("pyrolysis", vectorizer, matrix, records, top_k, 0.0, True, "answer", "all")

            self.assertEqual(retrieve("  \t ", vectorizer, matrix, records, 1, 0.0, True, "answer", "all"), [])

    def test_query_intent_heuristics_match_words_not_substrings(self):
        self.assertFalse(_is_ip_query("shipping biomass"))
        self.assertTrue(_is_ip_query("IP prior art"))
        self.assertFalse(_is_repo_query("encode biomass"))
        self.assertTrue(_is_repo_query("repository code"))

    def test_build_context_and_answer_fallback_include_citations(self):
        hits = [(0.9, ChunkRecord("1", "patent", "https://a", "Patent title", "A long pyrolysis description."))]

        context, refs = build_context(hits)
        self.assertIn("[S1]", context)
        self.assertEqual(refs[0]["ref"], "S1")
        self.assertEqual(refs[0]["url"], "https://a")

        fallback = fallback_answer("What is pyrolysis?", refs, hits)
        self.assertIn("What is pyrolysis?", fallback)
        self.assertIn("[S1]", fallback)

        response = answer_mode(
            question="What is pyrolysis?",
            context=context,
            refs=refs,
            model="dummy",
            use_llm=False,
            hits=hits,
        )
        self.assertIn("Most relevant evidence:", response)
        self.assertIn("Citations:", response)

    def test_feasibility_mode_uses_structured_citation_backed_fallback(self):
        hits = [(0.9, ChunkRecord("1", "patent", "https://a", "Patent title", "A long pyrolysis description."))]
        context, refs = build_context(hits)

        response = feasibility_mode(
            question="Assess the process",
            context=context,
            refs=refs,
            model="dummy",
            use_llm=False,
            hits=hits,
        )

        self.assertIn("## Facts", response)
        self.assertIn("A long pyrolysis description. [S1]", response)
        self.assertIn("## Assumptions", response)
        self.assertIn("## Unknowns", response)
        self.assertIn("## Recommended Next Validation Steps", response)
        self.assertIn("https://a", response)

    def test_call_ollama_parses_successful_response(self):
        response = mock.Mock(status_code=200)
        response.json.return_value = {"response": "  Local answer  "}

        with mock.patch(
            "pyrolysis_lignocellulosic_ai_training.local_rag.requests.post",
            return_value=response,
        ) as post:
            result = call_ollama("prompt", "test-model")

        self.assertEqual(result, "Local answer")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "test-model")
        self.assertEqual(post.call_args.args[0], "http://localhost:11434/api/generate")

    def test_call_ollama_uses_configured_remote_server(self):
        response = mock.Mock(status_code=200)
        response.json.return_value = {"response": "Desktop answer"}

        with mock.patch(
            "pyrolysis_lignocellulosic_ai_training.local_rag.requests.post",
            return_value=response,
        ) as post:
            result = call_ollama("prompt", "test-model", base_url="http://desktop:11434/")

        self.assertEqual(result, "Desktop answer")
        self.assertEqual(post.call_args.args[0], "http://desktop:11434/api/generate")

    def test_call_ollama_logs_http_error_and_uses_long_inference_timeout(self):
        response = mock.Mock(
            status_code=404,
            text="model 'llama3.1:8b' not found",
        )

        with mock.patch(
            "pyrolysis_lignocellulosic_ai_training.local_rag.requests.post",
            return_value=response,
        ) as post:
            with self.assertLogs(
                "pyrolysis_lignocellulosic_ai_training.local_rag",
                level="WARNING",
            ) as captured:
                result = call_ollama("prompt", "llama3.1:8b")

        self.assertIsNone(result)
        self.assertIn("HTTP 404", captured.output[0])
        self.assertIn("model 'llama3.1:8b' not found", captured.output[0])
        self.assertEqual(post.call_args.kwargs["timeout"], 300)

    def test_call_ollama_logs_request_exceptions(self):
        with mock.patch(
            "pyrolysis_lignocellulosic_ai_training.local_rag.requests.post",
            side_effect=requests.Timeout("read timed out"),
        ):
            with self.assertLogs(
                "pyrolysis_lignocellulosic_ai_training.local_rag",
                level="WARNING",
            ) as captured:
                result = call_ollama("prompt", "llama3.1:8b")

        self.assertIsNone(result)
        self.assertIn("read timed out", captured.output[0])

    def test_parse_args_rejects_non_positive_top_k(self):
        stderr = io.StringIO()
        with (
            mock.patch("sys.argv", ["local_rag.py", "--top-k", "0"]),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            rag.parse_args()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("greater than zero", stderr.getvalue())

    def test_parse_args_rejects_invalid_ollama_url(self):
        stderr = io.StringIO()
        with (
            mock.patch("sys.argv", ["local_rag.py", "--ollama-url", "ftp://desktop:11434"]),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            rag.parse_args()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("must be an HTTP(S) base URL", stderr.getvalue())

    def test_main_passes_ollama_url_to_remote_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus_path = root / "repo_chunks.jsonl"
            corpus_path.write_text(
                json.dumps(
                    {
                        "id": "repo-1",
                        "url": "repo://notes",
                        "title": "Pyrolysis notes",
                        "text": "Lignocellulosic biomass pyrolysis produces biochar.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            index_dir = root / "index"
            ollama_url = "http://desktop:11434"
            stdout = io.StringIO()
            with (
                mock.patch(
                    "sys.argv",
                    [
                        "local_rag.py",
                        "--index-dir",
                        str(index_dir),
                        "--corpus",
                        str(corpus_path),
                        "--question",
                        "biomass pyrolysis",
                        "--ollama-url",
                        f"{ollama_url}/",
                    ],
                ),
                mock.patch.object(rag, "DEFAULT_CORPORA", []),
                mock.patch.object(rag, "call_ollama", return_value="Desktop answer") as call,
                redirect_stdout(stdout),
            ):
                rag.main()

        self.assertIn("Desktop answer", stdout.getvalue())
        self.assertEqual(call.call_args.kwargs["base_url"], ollama_url)

    def test_main_rebuilds_incomplete_index_before_querying(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            corpus_path = root / "repo_chunks.jsonl"
            corpus_path.write_text(
                json.dumps(
                    {
                        "id": "repo-1",
                        "url": "repo://notes",
                        "title": "Pyrolysis notes",
                        "text": "Lignocellulosic biomass pyrolysis produces biochar.",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            index_dir = root / "index"
            index_dir.mkdir()
            (index_dir / "vectorizer.joblib").write_bytes(b"incomplete")
            stdout = io.StringIO()
            with (
                mock.patch(
                    "sys.argv",
                    ["local_rag.py", "--index-dir", str(index_dir), "--question", "biomass pyrolysis", "--no-llm"],
                ),
                mock.patch.object(rag, "DEFAULT_CORPORA", [corpus_path]),
                redirect_stdout(stdout),
            ):
                rag.main()

            _, _, records = load_index(index_dir)

        self.assertEqual([record.chunk_id for record in records], ["repo-1"])
        self.assertIn("Lignocellulosic biomass pyrolysis produces biochar.", stdout.getvalue())


ROOT = Path(__file__).resolve().parents[1]
RUN_LOCAL_CI_PATH = ROOT / "run_local_ci.py"
RUN_LOCAL_CI_SPEC = importlib.util.spec_from_file_location("run_local_ci", RUN_LOCAL_CI_PATH)
assert RUN_LOCAL_CI_SPEC is not None
assert RUN_LOCAL_CI_SPEC.loader is not None
run_local_ci = importlib.util.module_from_spec(RUN_LOCAL_CI_SPEC)
RUN_LOCAL_CI_SPEC.loader.exec_module(run_local_ci)


class RunLocalCiCliTests(unittest.TestCase):
    def test_parse_args_supports_fix_format_flag(self):
        args = run_local_ci.parse_args(["--fix-format"])
        self.assertTrue(args.fix_format)
        self.assertFalse(args.format)

    def test_main_with_all_does_not_trigger_fix_format(self):
        check_modes = []
        dep_audit_called = False

        def fake_run_tests():
            return 0

        def fake_run_privacy():
            return 0

        def fake_run_format(check_only=True):
            check_modes.append(check_only)
            return 0

        def fake_run_lint():
            return 0

        def fake_run_mypy():
            return 0

        def fake_run_deps_audit():
            nonlocal dep_audit_called
            dep_audit_called = True
            return 0

        def fake_run_image_scan():
            return 0

        def fake_run_compose():
            return 0

        def fake_run_security():
            return 0

        with (
            mock.patch.object(run_local_ci, "run_tests", side_effect=fake_run_tests),
            mock.patch.object(run_local_ci, "run_security", side_effect=fake_run_security),
            mock.patch.object(run_local_ci, "run_privacy_scan", side_effect=fake_run_privacy),
            mock.patch.object(run_local_ci, "run_format", side_effect=fake_run_format),
            mock.patch.object(run_local_ci, "run_lint", side_effect=fake_run_lint),
            mock.patch.object(run_local_ci, "run_mypy", side_effect=fake_run_mypy),
            mock.patch.object(run_local_ci, "run_deps_audit", side_effect=fake_run_deps_audit),
            mock.patch.object(run_local_ci, "run_image_scan", side_effect=fake_run_image_scan),
            mock.patch.object(run_local_ci, "run_compose_check", side_effect=fake_run_compose),
        ):
            exit_code = run_local_ci.main_for_tests(["--all"])

        self.assertEqual(exit_code, 0)
        self.assertIn(True, check_modes)
        self.assertNotIn(False, check_modes)
        self.assertTrue(dep_audit_called)

    def test_parse_args_supports_deps_audit_flag(self):
        args = run_local_ci.parse_args(["--deps-audit"])
        self.assertTrue(args.deps_audit)


if __name__ == "__main__":
    unittest.main()
