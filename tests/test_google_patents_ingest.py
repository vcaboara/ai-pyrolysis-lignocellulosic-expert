import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

from pyrolysis_lignocellulosic_ai_training import google_patents_ingest as ingest


def response(text: str, status_code: int = 200, content_type: str = "text/html") -> mock.Mock:
    result = mock.Mock(status_code=status_code, text=text)
    result.headers = {"Content-Type": content_type}
    result.raise_for_status.return_value = None
    return result


def patent_html(body: str) -> str:
    return (
        "<html><head>"
        '<meta name="DC.title" content="Example patent">'
        '<meta name="DC.description" content="A patent abstract.">'
        "</head><body>"
        f"{body}"
        "</body></html>"
    )


class GooglePatentsIngestTests(unittest.TestCase):
    def test_normalize_whitespace_collapses_and_trims(self):
        self.assertEqual(ingest.normalize_whitespace(" \tAlpha \n  beta \r\n"), "Alpha beta")

    def test_collapse_repeated_token_spans_keeps_one_copy(self):
        span = " ".join(f"token{i}" for i in range(10))
        self.assertEqual(ingest.collapse_repeated_token_spans(f"{span} {span}"), span)

    def test_dedupe_consecutive_sentences_is_case_insensitive(self):
        text = "First sentence. first sentence. Another one! Another one!"
        self.assertEqual(
            ingest.dedupe_consecutive_sentences(text),
            "First sentence. Another one!",
        )

    def test_clean_patent_text_applies_whitespace_span_and_sentence_cleanup(self):
        text = "  Claim accepted. claim accepted. "
        self.assertEqual(
            ingest.clean_patent_text(text),
            "Claim accepted.",
        )

    def test_chunk_text_respects_size_and_overlap(self):
        chunks = ingest.chunk_text("0123456789abcdefghij", max_chars=10, overlap=3)

        self.assertEqual(chunks, ["0123456789", "789abcdefg", "efghij"])
        self.assertTrue(all(len(chunk) <= 10 for chunk in chunks))

    def test_chunk_text_rejects_invalid_size_and_overlap(self):
        invalid_options = [
            {"max_chars": 0, "overlap": 0},
            {"max_chars": -1, "overlap": 0},
            {"max_chars": 5, "overlap": -1},
            {"max_chars": 5, "overlap": 5},
        ]

        for options in invalid_options:
            with self.subTest(options=options), self.assertRaises(ValueError):
                ingest.chunk_text("longer than one chunk", **options)

    def test_extract_patent_codes_returns_unique_matches_in_order(self):
        text = "US1234567B2 WO2020123456A1 US1234567B2 US123"
        self.assertEqual(
            ingest.extract_patent_codes(text),
            ["US1234567B2", "WO2020123456A1"],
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

        merged = ingest._merge_patent_chunks(existing, incoming)

        self.assertEqual(
            [(row["patent_code"], row["id"], row["text"]) for row in merged],
            [
                ("US1111111B2", "pat_00001", "Updated text"),
                ("US2222222B2", "pat_00002", "Keep this patent"),
                ("US3333333B2", "pat_00003", "New patent"),
            ],
        )

    def test_query_to_download_url_encodes_the_query_string(self):
        query_url = "https://patents.google.com/?q=pyrolysis&country=US"
        download_url = ingest.query_to_download_url(query_url)

        self.assertEqual(
            parse_qs(urlparse(download_url).query)["url"][0],
            "q=pyrolysis&country=US",
        )

    def test_fetch_query_page_parses_patents_text_and_csv_response(self):
        query_url = "https://patents.google.com/?q=pyrolysis"
        html = (
            '<html><body><a href="/patent/US1234567B2/en">US1234567B2</a>'
            "<p>Pyrolysis search results</p></body></html>"
        )
        session = mock.Mock()
        session.get.side_effect = [
            response(html),
            response("patent,title\nUS1234567B2,Example\n", content_type="text/csv"),
        ]

        result = ingest.fetch_query_page(session, query_url, timeout=9)

        self.assertEqual(result["query_url"], query_url)
        self.assertEqual(result["top_patent_codes"], ["US1234567B2"])
        self.assertIn("Pyrolysis search results", result["query_text_excerpt"])
        self.assertEqual(result["csv_snapshot"], "patent,title\nUS1234567B2,Example\n")
        self.assertEqual(session.get.call_args_list[0].args, (query_url,))
        self.assertEqual(session.get.call_args_list[0].kwargs, {"timeout": 9})
        self.assertEqual(
            session.get.call_args_list[1].args,
            (result["download_url"],),
        )

    def test_fetch_query_page_logs_csv_request_failure_and_keeps_page_data(self):
        query_url = "https://patents.google.com/?q=pyrolysis"
        html = "<html><body>US1234567B2 Pyrolysis results</body></html>"
        session = mock.Mock()
        session.get.side_effect = [response(html), requests.Timeout("CSV timed out")]

        with self.assertLogs(ingest.__name__, level="WARNING") as captured:
            result = ingest.fetch_query_page(session, query_url, timeout=2)

        self.assertEqual(result["top_patent_codes"], ["US1234567B2"])
        self.assertEqual(result["csv_snapshot"], "")
        self.assertIn("CSV timed out", captured.output[0])

    def test_fetch_query_page_logs_and_reraises_page_request_failure(self):
        session = mock.Mock()
        session.get.side_effect = requests.Timeout("query timed out")

        with self.assertLogs(ingest.__name__, level="WARNING") as captured:
            with self.assertRaises(requests.Timeout):
                ingest.fetch_query_page(session, "https://patents.google.com/?q=test", timeout=2)

        self.assertIn("query timed out", captured.output[0])

    def test_get_meta_content_returns_trimmed_content_or_empty_string(self):
        soup = BeautifulSoup(
            '<meta name="DC.title" content="  Example title  ">',
            "html.parser",
        )

        self.assertEqual(ingest.get_meta_content(soup, "DC.title"), "Example title")
        self.assertEqual(ingest.get_meta_content(soup, "DC.description"), "")

    def test_fetch_patent_detail_parses_title_abstract_and_claims(self):
        claim = (
            "A process for converting lignocellulosic biomass by controlled pyrolysis "
            "comprising " + " ".join(f"operation{i}" for i in range(40)) + "."
        )
        html = patent_html(f'<claim-text num="0001">{claim}</claim-text>')
        session = mock.Mock()
        session.get.return_value = response(html)

        result = ingest.fetch_patent_detail(session, "US1234567B2", timeout=7)

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["patent_code"], "US1234567B2")
        self.assertEqual(
            result["url"],
            "https://patents.google.com/patent/US1234567B2/en",
        )
        self.assertEqual(result["title"], "Example patent")
        self.assertIn("A patent abstract.", result["text"])
        self.assertIn("controlled pyrolysis", result["text"])
        session.get.assert_called_once_with(
            "https://patents.google.com/patent/US1234567B2/en",
            timeout=7,
        )

    def test_fetch_patent_detail_returns_none_for_http_error_or_request_failure(self):
        session = mock.Mock()
        session.get.side_effect = [
            response("Not found", status_code=404),
            requests.Timeout("request timed out"),
        ]

        with self.assertLogs(ingest.__name__, level="WARNING") as captured:
            self.assertIsNone(ingest.fetch_patent_detail(session, "US1234567B2", timeout=1))
            self.assertIsNone(ingest.fetch_patent_detail(session, "US1234567B2", timeout=1))

        self.assertIn("HTTP 404", captured.output[0])
        self.assertIn("request timed out", captured.output[1])

    def test_main_rejects_invalid_timing_and_count_arguments(self):
        invalid_arguments = [
            ("--timeout", "0", "greater than zero"),
            ("--timeout", "-1", "greater than zero"),
            ("--max-patents", "-1", "non-negative"),
            ("--delay", "-0.1", "non-negative"),
            ("--delay", "nan", "finite"),
            ("--delay", "inf", "finite"),
        ]

        for option, value, message in invalid_arguments:
            with self.subTest(option=option, value=value):
                stderr = io.StringIO()
                with (
                    mock.patch.object(sys, "argv", ["google_patents_ingest.py", option, value]),
                    redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as raised,
                ):
                    ingest.main()

                self.assertEqual(raised.exception.code, 2)
                self.assertIn(message, stderr.getvalue())

    def test_main_manual_code_mode_deduplicates_and_writes_corpus_files(self):
        body = " ".join(f"token{i}" for i in range(700))
        session = mock.Mock()
        session.headers = {}
        session.get.return_value = response(patent_html(body))

        with tempfile.TemporaryDirectory() as temp_dir:
            args = [
                "google_patents_ingest.py",
                "--out-dir",
                temp_dir,
                "--patent-code",
                "US1234567B2",
                "--patent-code",
                "US1234567B2",
                "--delay",
                "0",
            ]
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch.object(ingest.requests, "Session", return_value=session),
                mock.patch.object(ingest.time, "sleep"),
                mock.patch("builtins.input", return_value="y"),
                redirect_stdout(io.StringIO()),
            ):
                ingest.main()

            output_dir = Path(temp_dir)
            pages = json.loads((output_dir / "patent_pages.json").read_text(encoding="utf-8"))
            chunks = [
                json.loads(line)
                for line in (output_dir / "patent_chunks.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            summary = (output_dir / "README.md").read_text(encoding="utf-8")

        session.get.assert_called_once()
        self.assertEqual(len(pages), 1)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["id"], "pat_00001")
        self.assertEqual(chunks[0]["chunk_index"], 1)
        self.assertEqual(chunks[1]["chunk_index"], 2)
        self.assertIn("- Unique patent codes identified: 1", summary)
        self.assertIn("- Chunks generated:", summary)

    def test_main_query_mode_persists_query_results(self):
        query_url = "https://patents.google.com/?q=pyrolysis"
        query_html = '<html><body><a href="/patent/US1234567B2/en">US1234567B2</a>' "<p>Query results</p></body></html>"
        detail_html = patent_html("A detailed patent text. " * 20)
        session = mock.Mock()
        session.headers = {}
        session.get.side_effect = [
            response(query_html),
            response("patent,title\n", content_type="text/csv"),
            response(detail_html),
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            args = [
                "google_patents_ingest.py",
                "--out-dir",
                temp_dir,
                "--query-url",
                query_url,
                "--delay",
                "0",
            ]
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch.object(ingest.requests, "Session", return_value=session),
                mock.patch.object(ingest.time, "sleep"),
                mock.patch("builtins.input", return_value="y"),
                redirect_stdout(io.StringIO()),
            ):
                ingest.main()

            query_results = json.loads((Path(temp_dir) / "patent_queries.json").read_text(encoding="utf-8"))

        self.assertEqual(len(query_results), 1)
        self.assertEqual(query_results[0]["top_patent_codes"], ["US1234567B2"])
        self.assertEqual(query_results[0]["csv_snapshot"], "patent,title\n")
        self.assertEqual(session.get.call_count, 3)

    def test_main_summarizes_failed_patent_detail_fetches(self):
        session = mock.Mock()
        session.headers = {}
        session.get.return_value = response("Not found", status_code=404)

        with tempfile.TemporaryDirectory() as temp_dir:
            args = [
                "google_patents_ingest.py",
                "--out-dir",
                temp_dir,
                "--patent-code",
                "US1234567B2",
                "--delay",
                "0",
            ]
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch.object(ingest.requests, "Session", return_value=session),
                mock.patch.object(ingest.time, "sleep"),
                mock.patch("builtins.input", return_value="y"),
                redirect_stdout(io.StringIO()),
                self.assertLogs(ingest.__name__, level="WARNING") as captured,
            ):
                ingest.main()

            summary = (Path(temp_dir) / "README.md").read_text(encoding="utf-8")

        self.assertIn("HTTP 404", captured.output[0])
        self.assertIn("- Patent detail pages failed: 1", summary)

    def test_main_upserts_fetched_patents_and_archives_previous_outputs(self):
        existing_pages = [
            {
                "patent_code": "US1111111B2",
                "url": "https://patents.google.com/patent/US1111111B2/en",
                "title": "Old title",
                "text": "Old text",
            },
            {
                "patent_code": "US2222222B2",
                "url": "https://patents.google.com/patent/US2222222B2/en",
                "title": "Preserved title",
                "text": "Preserved text",
            },
        ]
        existing_queries = [{"query_url": "https://patents.google.com/?q=old", "top_patent_codes": []}]
        existing_chunks = [
            {
                "id": "pat_00001",
                "patent_code": "US1111111B2",
                "url": existing_pages[0]["url"],
                "title": "Old title",
                "chunk_index": 1,
                "text": "Old chunk",
            },
            {
                "id": "pat_00002",
                "patent_code": "US2222222B2",
                "url": existing_pages[1]["url"],
                "title": "Preserved title",
                "chunk_index": 1,
                "text": "Preserved chunk",
            },
        ]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            (output_dir / "patent_pages.json").write_text(json.dumps(existing_pages), encoding="utf-8")
            (output_dir / "patent_queries.json").write_text(json.dumps(existing_queries), encoding="utf-8")
            (output_dir / "patent_chunks.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in existing_chunks),
                encoding="utf-8",
            )
            (output_dir / "README.md").write_text("Previous summary\n", encoding="utf-8")
            old_pages_content = (output_dir / "patent_pages.json").read_text(encoding="utf-8")
            session = mock.Mock()
            session.headers = {}
            session.get.side_effect = [
                response(patent_html("Updated patent details " * 20)),
                response(patent_html("New patent details " * 20)),
            ]
            args = [
                "google_patents_ingest.py",
                "--out-dir",
                temp_dir,
                "--patent-code",
                "US1111111B2",
                "--patent-code",
                "US3333333B2",
                "--delay",
                "0",
            ]
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch.object(ingest.requests, "Session", return_value=session),
                mock.patch.object(ingest.time, "sleep"),
                mock.patch("builtins.input", return_value="y"),
                redirect_stdout(io.StringIO()),
            ):
                ingest.main()

            pages = json.loads((output_dir / "patent_pages.json").read_text(encoding="utf-8"))
            queries = json.loads((output_dir / "patent_queries.json").read_text(encoding="utf-8"))
            chunks = [
                json.loads(line)
                for line in (output_dir / "patent_chunks.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            history_dir = output_dir / ingest.CORPUS_HISTORY_DIR
            archives = [path for path in history_dir.iterdir() if path.is_dir() and path.name != "proposals"]
            archived_pages_content = (archives[0] / "patent_pages.json").read_text(encoding="utf-8")
            archive_has_diff = (archives[0] / "changes.diff").is_file()
            archive_has_manifest = (archives[0] / "manifest.json").is_file()

        self.assertEqual([page["patent_code"] for page in pages], ["US1111111B2", "US2222222B2", "US3333333B2"])
        self.assertEqual(pages[0]["title"], "Example patent")
        self.assertEqual(queries, existing_queries)
        self.assertEqual(
            [chunk["patent_code"] for chunk in chunks],
            [
                "US1111111B2",
                "US2222222B2",
                "US3333333B2",
            ],
        )
        self.assertEqual([chunk["id"] for chunk in chunks], ["pat_00001", "pat_00002", "pat_00003"])
        self.assertEqual(len(archives), 1)
        self.assertEqual(archived_pages_content, old_pages_content)
        self.assertTrue(archive_has_diff)
        self.assertTrue(archive_has_manifest)

    def test_main_skips_confirmation_when_the_corpus_is_unchanged(self):
        session = mock.Mock()
        session.headers = {}
        session.get.return_value = response(patent_html("Stable patent details " * 20))
        with tempfile.TemporaryDirectory() as temp_dir:
            args = [
                "google_patents_ingest.py",
                "--out-dir",
                temp_dir,
                "--patent-code",
                "US1234567B2",
                "--delay",
                "0",
            ]
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch.object(ingest.requests, "Session", return_value=session),
                mock.patch.object(ingest.time, "sleep"),
                mock.patch("builtins.input", return_value="y"),
                redirect_stdout(io.StringIO()),
            ):
                ingest.main()
            contents = {path.name: path.read_bytes() for path in Path(temp_dir).iterdir() if path.is_file()}
            history_dirs_before = list((Path(temp_dir) / ingest.CORPUS_HISTORY_DIR).iterdir())

            confirmation = mock.Mock()
            with (
                mock.patch.object(sys, "argv", args),
                mock.patch.object(ingest.requests, "Session", return_value=session),
                mock.patch.object(ingest.time, "sleep"),
                mock.patch("builtins.input", confirmation),
                redirect_stdout(io.StringIO()),
            ):
                ingest.main()

            self.assertEqual(
                {path.name: path.read_bytes() for path in Path(temp_dir).iterdir() if path.is_file()},
                contents,
            )
            self.assertEqual(
                list((Path(temp_dir) / ingest.CORPUS_HISTORY_DIR).iterdir()),
                history_dirs_before,
            )
            confirmation.assert_not_called()

    def test_write_corpus_update_decline_preserves_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            existing = output_dir / "patent_chunks.jsonl"
            existing.write_text("old corpus\n", encoding="utf-8")
            with mock.patch("builtins.input", return_value="n"), redirect_stdout(io.StringIO()):
                applied = ingest._write_corpus_update(
                    output_dir,
                    {"patent_chunks.jsonl": "new corpus\n"},
                    ["US1234567B2"],
                    [],
                    [],
                )

            self.assertFalse(applied)
            self.assertEqual(existing.read_text(encoding="utf-8"), "old corpus\n")
            self.assertEqual(
                len(list((output_dir / ingest.CORPUS_HISTORY_DIR / "proposals").glob("*.diff"))),
                1,
            )
            self.assertEqual(
                [path for path in (output_dir / ingest.CORPUS_HISTORY_DIR).iterdir() if path.is_dir()],
                [output_dir / ingest.CORPUS_HISTORY_DIR / "proposals"],
            )


if __name__ == "__main__":
    unittest.main()
