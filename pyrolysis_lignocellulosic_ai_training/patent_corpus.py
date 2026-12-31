import difflib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

CORPUS_HISTORY_DIR = ".patent-corpus-history"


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
    proposal_path.replace(archive_dir / "changes.diff")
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
