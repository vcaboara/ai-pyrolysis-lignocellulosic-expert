import argparse
import difflib
import json
import logging
import math
import re
import shutil
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup, Tag

if __package__:
    from .cli_types import positive_int as _package_positive_int

    _positive_int: Callable[[str], int] = _package_positive_int
else:
    from cli_types import positive_int as _script_positive_int

    _positive_int = _script_positive_int

DEFAULT_QUERY_URLS = [
    "https://patents.google.com/?q=(pyrolysis)&oq=pyrolysis",
    "https://patents.google.com/?q=(pyrolysis;+lignocellulosic)&oq=pyrolysis;+lignocellulosic",
]
CORPUS_HISTORY_DIR = ".patent-corpus-history"

WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
PATENT_CODE_RE = re.compile(r"\b(?:US|WO|EP|CN|JP|KR|CA|RU|AU)\d{5,12}[A-Z]?\d?\b")
LOGGER = logging.getLogger(__name__)


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs and trim leading and trailing whitespace.

    Args:
        text: Text whose whitespace should be normalized.

    Returns:
        The normalized text.
    """
    text = WHITESPACE_RE.sub(" ", text)
    return text.strip()


def collapse_repeated_token_spans(text: str, min_span_tokens: int = 10, max_span_tokens: int = 60) -> str:
    """Collapse consecutive repetitions of token spans.

    Args:
        text: Text to scan for repeated token sequences.
        min_span_tokens: Shortest repeated span, in tokens, to consider.
        max_span_tokens: Longest repeated span, in tokens, to consider.

    Returns:
        Text with each detected repeated run replaced by one copy of its span.
    """
    tokens = text.split()
    if len(tokens) < min_span_tokens * 2:
        return text

    out: list[str] = []
    i = 0
    while i < len(tokens):
        best_span: list[str] | None = None
        best_repeat = 1
        best_length = 0

        window = min(max_span_tokens, max(2, min_span_tokens))
        while window <= max_span_tokens and i + window <= len(tokens):
            segment = tokens[i : i + window]
            repeat_count = 1
            j = i + window
            while j + window <= len(tokens) and tokens[j : j + window] == segment:
                repeat_count += 1
                j += window
            if repeat_count >= 2 and (window * repeat_count) > best_length:
                best_span = segment
                best_repeat = repeat_count
                best_length = window * repeat_count
            window += 1

        if best_span is None:
            out.append(tokens[i])
            i += 1
            continue

        out.extend(best_span)
        i += len(best_span) * best_repeat

    return " ".join(out)


def dedupe_consecutive_sentences(text: str) -> str:
    """Remove adjacent duplicate sentences, comparing them case-insensitively.

    Args:
        text: Text containing sentences separated by whitespace after punctuation.

    Returns:
        Text with consecutive duplicate sentences removed.
    """
    parts = SENTENCE_SPLIT_RE.split(text)
    cleaned: list[str] = []
    prev_norm = ""
    for part in parts:
        sentence = normalize_whitespace(part)
        if not sentence:
            continue
        norm = sentence.lower()
        if norm == prev_norm:
            continue
        cleaned.append(sentence)
        prev_norm = norm
    return " ".join(cleaned)


def clean_patent_text(text: str) -> str:
    """Normalize whitespace and remove repeated spans and adjacent sentences.

    Args:
        text: Raw patent text to clean.

    Returns:
        Cleaned patent text.
    """
    text = normalize_whitespace(text)
    text = collapse_repeated_token_spans(text)
    text = dedupe_consecutive_sentences(text)
    return normalize_whitespace(text)


def chunk_text(text: str, max_chars: int = 2200, overlap: int = 220) -> list[str]:
    """Split text into bounded chunks with a character overlap between chunks.

    Args:
        text: Text to split.
        max_chars: Maximum number of characters in each chunk; must be positive.
        overlap: Number of characters shared by adjacent chunks; must be
            non-negative and less than ``max_chars``.

    Returns:
        Text chunks no longer than ``max_chars``.

    Raises:
        ValueError: If ``max_chars`` is not positive or ``overlap`` is outside
            the range ``0 <= overlap < max_chars``.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be between 0 and max_chars - 1")

    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def extract_patent_codes(text: str) -> list[str]:
    """Extract distinct patent publication and grant codes in encounter order.

    Args:
        text: Text to search for supported country-code and number patterns.

    Returns:
        Unique matching patent codes in the order they first appear.
    """
    seen = set()
    out = []
    for m in PATENT_CODE_RE.findall(text):
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def query_to_download_url(query_url: str) -> str:
    """Build the Google Patents query-download endpoint URL.

    Args:
        query_url: Google Patents query page URL. Its query string is encoded
            into the download endpoint's ``url`` parameter.

    Returns:
        The corresponding Google Patents download URL.
    """
    encoded = quote(query_url.split("?", 1)[1] if "?" in query_url else "", safe="")
    return f"https://patents.google.com/xhr/query?url={encoded}&exp=&download=true"


def fetch_query_page(session: requests.Session, url: str, timeout: int) -> dict:
    """Fetch the Google Patents query page and extract relevant information.

    Args:
        session: The requests session to use for HTTP requests.
        url: The URL of the Google Patents query page.
        timeout: Timeout for the HTTP request in seconds.

    Returns:
        A dictionary containing the query URL, download URL, top patent codes, query text excerpt, and CSV snapshot.
    """
    try:
        resp = session.get(url, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as exc:
        LOGGER.warning("Failed to fetch Google Patents query page %s: %s", url, exc)
        raise
    html = resp.text
    soup = BeautifulSoup(html, "html.parser")

    patent_codes = extract_patent_codes(html)
    text = ""
    if not patent_codes:
        text = normalize_whitespace(soup.get_text(" ", strip=True))
        patent_codes = extract_patent_codes(text)

    # Keep the first N to focus on top-ranked results shown by Google Patents page.
    top_codes = patent_codes[:120]

    download_url = query_to_download_url(url)
    csv_text = ""
    try:
        csv_resp = session.get(download_url, timeout=timeout)
        content_type = csv_resp.headers.get("Content-Type", "")
        if csv_resp.status_code == 200 and "text" in content_type:
            csv_text = csv_resp.text
        else:
            LOGGER.warning(
                "Google Patents CSV download returned HTTP %s with Content-Type %r for %s",
                csv_resp.status_code,
                content_type,
                download_url,
            )
    except requests.RequestException as exc:
        LOGGER.warning("Failed to download Google Patents CSV %s: %s", download_url, exc)
        csv_text = ""

    if not text:
        text = normalize_whitespace(soup.get_text(" ", strip=True))

    return {
        "query_url": url,
        "download_url": download_url,
        "top_patent_codes": top_codes,
        "query_text_excerpt": text[:12000],
        "csv_snapshot": csv_text[:200000],
    }


def get_meta_content(soup: BeautifulSoup, meta_name: str) -> str:
    """Return trimmed content from a named meta tag.

    Args:
        soup: Parsed HTML document to search.
        meta_name: Value of the meta tag's ``name`` attribute.

    Returns:
        The trimmed content value, or an empty string if no string value exists.
    """
    tag = soup.find("meta", attrs={"name": meta_name})
    if not isinstance(tag, Tag):
        return ""

    value = tag.attrs.get("content", "")
    return value.strip() if isinstance(value, str) else ""


def fetch_patent_detail(session: requests.Session, patent_code: str, timeout: int) -> dict | None:
    """Fetch the detailed page for a specific patent code from Google Patents.

    Args:
        session: The requests session to use for HTTP requests.
        patent_code: The patent code to fetch (e.g., US7959765B2).
        timeout: Timeout for the HTTP request in seconds.

    Returns:
        A dictionary containing the patent code, URL, title, and full text, or None if the request fails.

    Notes:
        A non-200 response or a requests exception returns ``None``.
    """
    detail_url = f"https://patents.google.com/patent/{patent_code}/en"
    try:
        resp = session.get(detail_url, timeout=timeout)
        if resp.status_code != 200:
            LOGGER.warning(
                "Google Patents detail request for %s returned HTTP %s",
                detail_url,
                resp.status_code,
            )
            return None
        soup = BeautifulSoup(resp.text, "html.parser")

        title = get_meta_content(soup, "DC.title")
        abstract = get_meta_content(soup, "DC.description")

        claims_nodes = soup.find_all(["claim-text", "div"], attrs={"num": True})
        claims_text = " ".join(node.get_text(" ", strip=True) for node in claims_nodes[:80])

        title_abstract_claims = " ".join(part for part in [title, abstract, claims_text] if part)
        raw_text = soup.get_text(" ", strip=True)[:50000]
        full_text = clean_patent_text(title_abstract_claims[:20000])
        if len(full_text) < 200:
            full_text = clean_patent_text(raw_text)

        return {
            "patent_code": patent_code,
            "url": detail_url,
            "title": title,
            "text": full_text,
        }
    except requests.RequestException as exc:
        LOGGER.warning("Failed to fetch Google Patents detail %s: %s", detail_url, exc)
        return None


def non_negative_int(value: str) -> int:
    """Parse a non-negative integer for an argparse option.

    Args:
        value: Command-line value to parse.

    Returns:
        The parsed non-negative integer.

    Raises:
        argparse.ArgumentTypeError: If the value is not a non-negative integer.
    """
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def non_negative_float(value: str) -> float:
    """Parse a finite, non-negative float for an argparse option.

    Args:
        value: Command-line value to parse.

    Returns:
        The parsed finite, non-negative float.

    Raises:
        argparse.ArgumentTypeError: If the value is negative or not finite.
    """
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError("must be finite and non-negative")
    return parsed


def _read_json_records(path: Path) -> list[dict[str, object]]:
    """Read a JSON array of objects, returning an empty list if the file is absent.

    Raises:
        ValueError: If the JSON value is not an array of objects.
        json.JSONDecodeError: If the file does not contain valid JSON.
    """
    if not path.exists():
        return []
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError(f"{path} must contain a JSON array of objects")
    return records


def _read_jsonl_records(path: Path) -> list[dict[str, object]]:
    """Read JSONL objects, ignoring blank lines and returning empty if absent.

    Raises:
        ValueError: If a nonblank line does not contain a JSON object.
        json.JSONDecodeError: If a nonblank line does not contain valid JSON.
    """
    if not path.exists():
        return []
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object")
        records.append(record)
    return records


def _merge_records_by_key(
    existing: list[dict[str, object]],
    incoming: list[dict[str, object]],
    key: str,
) -> list[dict[str, object]]:
    """Upsert records by a nonempty string key while retaining unmatched records.

    Existing records with matching keys are replaced in place. Incoming records
    without a usable key are appended because they cannot be matched safely.
    """
    merged = list(existing)
    positions: dict[str, int] = {}
    for index, record in enumerate(merged):
        value = record.get(key)
        if isinstance(value, str) and value:
            positions[value] = index

    for record in incoming:
        value = record.get(key)
        if isinstance(value, str) and value in positions:
            merged[positions[value]] = record
        else:
            if isinstance(value, str) and value:
                positions[value] = len(merged)
            merged.append(record)
    return merged


def _chunks_match(existing: list[dict[str, object]], incoming: list[dict[str, object]]) -> bool:
    """Compare chunk payloads by chunk order while ignoring generated IDs."""

    def chunk_index(record: dict[str, object]) -> int:
        """Return the integer chunk index, using zero for malformed values."""
        value = record.get("chunk_index")
        return value if isinstance(value, int) else 0

    def payloads(records: list[dict[str, object]]) -> list[dict[str, object]]:
        """Order records by chunk index and remove IDs from their payloads."""
        ordered = sorted(records, key=chunk_index)
        return [{key: value for key, value in record.items() if key != "id"} for record in ordered]

    return payloads(existing) == payloads(incoming)


def _merge_patent_chunks(
    existing: list[dict[str, object]],
    incoming: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Replace fetched patents' chunks while retaining all other patents.

    Unchanged chunk payloads keep their existing IDs. Updated chunks reuse the
    previous ID for the same chunk index when available; otherwise a unique
    sequential ID is assigned.
    """
    existing_groups: dict[str, list[dict[str, object]]] = {}
    incoming_groups: dict[str, list[dict[str, object]]] = {}
    ungrouped: list[dict[str, object]] = []

    for record in existing:
        patent_code = record.get("patent_code")
        if isinstance(patent_code, str) and patent_code:
            existing_groups.setdefault(patent_code, []).append(record)
        else:
            ungrouped.append(record)

    for record in incoming:
        patent_code = record.get("patent_code")
        if isinstance(patent_code, str) and patent_code:
            incoming_groups.setdefault(patent_code, []).append(record)

    unchanged_codes = {
        patent_code
        for patent_code, records in incoming_groups.items()
        if patent_code in existing_groups and _chunks_match(existing_groups[patent_code], records)
    }
    used_ids = {
        record["id"]
        for patent_code, records in existing_groups.items()
        if patent_code not in incoming_groups or patent_code in unchanged_codes
        for record in records
        if isinstance(record.get("id"), str)
    }
    used_ids.update(record["id"] for record in ungrouped if isinstance(record.get("id"), str))

    numeric_ids = []
    for record in existing:
        record_id = record.get("id")
        if isinstance(record_id, str):
            match = re.fullmatch(r"pat_(\d+)", record_id)
            if match:
                numeric_ids.append(int(match.group(1)))
    next_id = max(numeric_ids, default=0) + 1

    def allocate_id() -> str:
        """Allocate the next corpus-wide unused ``pat_`` identifier."""
        nonlocal next_id
        while f"pat_{next_id:05d}" in used_ids:
            next_id += 1
        record_id = f"pat_{next_id:05d}"
        next_id += 1
        return record_id

    merged = list(ungrouped)
    patent_codes = list(existing_groups)
    patent_codes.extend(code for code in incoming_groups if code not in existing_groups)
    for patent_code in patent_codes:
        old_records = existing_groups.get(patent_code, [])
        new_records = incoming_groups.get(patent_code)
        if new_records is None or patent_code in unchanged_codes:
            merged.extend(old_records)
            continue

        old_ids = {
            record.get("chunk_index"): record.get("id") for record in old_records if isinstance(record.get("id"), str)
        }
        for record in new_records:
            updated = dict(record)
            old_id = old_ids.get(record.get("chunk_index"))
            if isinstance(old_id, str) and old_id not in used_ids:
                updated["id"] = old_id
            else:
                updated["id"] = allocate_id()
            used_ids.add(updated["id"])
            merged.append(updated)
    return merged


def _readme_content(
    query_results: list[dict[str, object]],
    patent_pages: list[dict[str, object]],
    chunks: list[dict[str, object]],
    detail_failures: int,
) -> str:
    """Build a summary README from merged query, patent, and chunk records."""
    patent_codes = list(
        dict.fromkeys(code for record in patent_pages if isinstance((code := record.get("patent_code")), str))
    )
    lines = [
        "# Patent Prior-Art Corpus Summary",
        "",
        f"- Query pages ingested: {len(query_results)}",
        f"- Unique patent codes identified: {len(patent_codes)}",
        f"- Patent detail pages captured: {len(patent_pages)}",
        f"- Patent detail pages failed: {detail_failures}",
        f"- Chunks generated: {len(chunks)}",
        "",
        "## Query sources",
    ]
    query_urls = list(
        dict.fromkeys(url for record in query_results if isinstance((url := record.get("query_url")), str))
    )
    if query_urls:
        lines.extend(f"- {url}" for url in query_urls)
    else:
        lines.append("- Manual patent code mode")
    lines.extend(["", "## Sample patent codes"])
    lines.extend(f"- {code}" for code in patent_codes[:30])
    return "\n".join(lines)


def _json_content(records: list[dict[str, object]]) -> str:
    """Serialize records as an indented UTF-8-compatible JSON array."""
    return json.dumps(records, indent=2, ensure_ascii=False)


def _jsonl_content(records: list[dict[str, object]]) -> str:
    """Serialize records as one UTF-8-compatible JSON object per line."""
    return "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def _write_corpus_update(
    out_dir: Path,
    outputs: dict[str, str],
    added_codes: list[str],
    updated_codes: list[str],
    changed_queries: list[str],
) -> bool:
    """Preview and optionally apply changed corpus outputs.

    A proposal diff is saved before prompting. Accepted updates archive prior
    versions of changed files and the diff before writing the new outputs.

    Returns:
        ``True`` if there were no changes or the update was approved;
        ``False`` if it was declined or approval was interrupted.
    """
    changes: dict[str, tuple[str | None, str]] = {}
    for filename, new_content in outputs.items():
        path = out_dir / filename
        old_content = path.read_text(encoding="utf-8") if path.is_file() else None
        if old_content != new_content:
            changes[filename] = (old_content, new_content)

    if not changes:
        print("No patent corpus changes detected; nothing to apply.")
        return True

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    history_dir = out_dir / CORPUS_HISTORY_DIR
    proposals_dir = history_dir / "proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)
    diff_lines: list[str] = []
    for filename, (old_content, new_content) in changes.items():
        diff_lines.extend(
            difflib.unified_diff(
                (old_content or "").splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"a/{filename}" if old_content is not None else "/dev/null",
                tofile=f"b/{filename}",
            )
        )
    proposal_path = proposals_dir / f"{timestamp}.diff"
    proposal_path.write_text("".join(diff_lines), encoding="utf-8")

    print("Proposed patent corpus update:")
    print(f"- New patent IDs: {len(added_codes)}")
    print(f"- Updated patent IDs: {len(updated_codes)}")
    print(f"- Changed query URLs: {len(changed_queries)}")
    print(f"- Changed output files: {', '.join(changes)}")
    if added_codes:
        print(f"- New patents: {', '.join(added_codes)}")
    if updated_codes:
        print(f"- Updated patents: {', '.join(updated_codes)}")
    if changed_queries:
        print(f"- Updated queries: {', '.join(changed_queries)}")
    print(f"Full diff: {proposal_path.resolve()}")

    try:
        answer = input("Apply these corpus changes? [y/N] ").strip().lower()
    except EOFError, KeyboardInterrupt:
        print("No approval received; the corpus was not changed.")
        return False
    if answer not in {"y", "yes"}:
        print("Update declined; the corpus was not changed.")
        return False

    archive_dir = history_dir / timestamp
    archive_dir.mkdir()
    archived_files = []
    for filename, (old_content, _) in changes.items():
        if old_content is not None:
            shutil.copy2(out_dir / filename, archive_dir / filename)
            archived_files.append(filename)
    (proposal_path).replace(archive_dir / "changes.diff")
    (archive_dir / "manifest.json").write_text(
        json.dumps(
            {
                "created_at": timestamp,
                "changed_files": list(changes),
                "archived_files": archived_files,
                "new_patent_codes": added_codes,
                "updated_patent_codes": updated_codes,
                "changed_queries": changed_queries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for filename, (_, new_content) in changes.items():
        (out_dir / filename).write_text(new_content, encoding="utf-8")

    print(f"Applied corpus update. Previous files and diff archived at {archive_dir.resolve()}")
    return True


def main() -> None:
    """Fetch patent data, propose corpus updates, and write them after confirmation.

    Command-line options:
        ``--out-dir`` selects the output directory (default: ``patents_corpus``).
        ``--timeout`` sets the positive request timeout in seconds (default: ``30``).
        ``--delay`` sets the finite, non-negative delay between requests
        (default: ``0.2``).
        ``--max-patents`` sets the non-negative limit for detail fetches
        (default: ``80``).
        Repeat ``--patent-code`` to fetch codes directly instead of running queries.
        Repeat ``--query-url`` to supply query pages (defaults to
        ``DEFAULT_QUERY_URLS`` when no patent codes are supplied).

    Returns:
        ``None``. Prints the output directory when ingestion completes.
    """
    parser = argparse.ArgumentParser(description="Ingest Google Patents prior art into a local corpus.")
    parser.add_argument("--out-dir", default="patents_corpus", help="Output directory")
    parser.add_argument("--timeout", type=_positive_int, default=30, help="Positive HTTP timeout in seconds")
    parser.add_argument("--delay", type=non_negative_float, default=0.2, help="Finite, non-negative delay in seconds")
    parser.add_argument(
        "--max-patents",
        type=non_negative_int,
        default=80,
        help="Non-negative maximum number of patent detail pages to fetch",
    )
    parser.add_argument(
        "--patent-code",
        action="append",
        dest="patent_codes",
        help="Patent code to fetch directly (e.g., US7959765B2). Can be used multiple times.",
    )
    parser.add_argument(
        "--query-url",
        action="append",
        dest="query_urls",
        help="Google Patents query URL. Can be provided multiple times.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_queries = _read_json_records(out_dir / "patent_queries.json")
    existing_pages = _read_json_records(out_dir / "patent_pages.json")
    existing_chunks = _read_jsonl_records(out_dir / "patent_chunks.jsonl")

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": "PriorArtIngest/1.0 (+local feasibility research)",
            "Accept": "text/html,application/xhtml+xml,text/plain,*/*",
        }
    )

    query_urls = args.query_urls if args.query_urls else DEFAULT_QUERY_URLS
    query_results = []
    all_codes = []

    if args.patent_codes:
        all_codes.extend(args.patent_codes)
    else:
        for q in query_urls:
            data = fetch_query_page(session, q, args.timeout)
            query_results.append(data)
            all_codes.extend(data["top_patent_codes"])
            time.sleep(args.delay)

    dedup_codes = []
    seen = set()
    for code in all_codes:
        if code not in seen:
            seen.add(code)
            dedup_codes.append(code)
    dedup_codes = dedup_codes[: args.max_patents]

    patent_pages = []
    detail_failures = 0
    for code in dedup_codes:
        row = fetch_patent_detail(session, code, args.timeout)
        if row:
            patent_pages.append(row)
        else:
            detail_failures += 1
        time.sleep(args.delay)

    chunks: list[dict[str, object]] = []
    for row in patent_pages:
        for i, ch in enumerate(chunk_text(row["text"]), start=1):
            chunks.append(
                {
                    "id": f"pat_{len(chunks)+1:05d}",
                    "patent_code": row["patent_code"],
                    "url": row["url"],
                    "title": row["title"],
                    "chunk_index": i,
                    "text": ch,
                }
            )

    merged_queries = _merge_records_by_key(existing_queries, query_results, "query_url")
    merged_pages = _merge_records_by_key(existing_pages, patent_pages, "patent_code")
    merged_chunks = _merge_patent_chunks(existing_chunks, chunks)

    existing_pages_by_code = {
        record["patent_code"]: record for record in existing_pages if isinstance(record.get("patent_code"), str)
    }
    existing_codes = set(existing_pages_by_code)
    existing_codes.update(
        record["patent_code"] for record in existing_chunks if isinstance(record.get("patent_code"), str)
    )
    added_codes = [
        record["patent_code"]
        for record in patent_pages
        if isinstance(record.get("patent_code"), str) and record["patent_code"] not in existing_codes
    ]
    updated_codes = [
        record["patent_code"]
        for record in patent_pages
        if isinstance(record.get("patent_code"), str)
        and record["patent_code"] in existing_pages_by_code
        and existing_pages_by_code[record["patent_code"]] != record
    ]
    existing_queries_by_url = {
        record["query_url"]: record for record in existing_queries if isinstance(record.get("query_url"), str)
    }
    changed_queries = [
        record["query_url"]
        for record in query_results
        if isinstance(record.get("query_url"), str) and existing_queries_by_url.get(record["query_url"]) != record
    ]
    outputs = {
        "patent_queries.json": _json_content(merged_queries),
        "patent_pages.json": _json_content(merged_pages),
        "patent_chunks.jsonl": _jsonl_content(merged_chunks),
        "README.md": _readme_content(merged_queries, merged_pages, merged_chunks, detail_failures),
    }
    if not _write_corpus_update(out_dir, outputs, added_codes, updated_codes, changed_queries):
        return

    LOGGER.info(
        "Ingestion complete: query pages=%d, unique patent codes=%d, details fetched=%d, "
        "details failed=%d, total chunks=%d, output=%s",
        len(query_results),
        len(dedup_codes),
        len(patent_pages),
        detail_failures,
        len(merged_chunks),
        out_dir.resolve(),
    )
    print(f"Done. Saved prior-art corpus to {out_dir.resolve()}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    main()
