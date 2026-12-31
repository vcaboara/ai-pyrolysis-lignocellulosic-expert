import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import cast

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
# Bandit intentionally targets the shipped Python package and repo-support scripts.
# Tests and generated data directories are excluded from the security baseline.
BANDIT_SCAN_PATHS = [
    "pyrolysis_lignocellulosic_ai_training",
    "scripts",
]
PYTHON_FILES = [
    "run_local_ci.py",
    "utils/docker_ollama.py",
    "tests/test_cli_types.py",
    "tests/test_docker_ollama.py",
    "tests/test_google_patents_ingest.py",
    "tests/test_interactive_shell.py",
    "tests/test_local_rag.py",
    "tests/test_patent_corpus.py",
    "tests/test_remote_rag.py",
    "tests/test_repo_ingest.py",
    "tests/test_review_feedback.py",
    "tests/test_run_local_ci.py",
    "pyrolysis_lignocellulosic_ai_training/interactive_shell.py",
    "pyrolysis_lignocellulosic_ai_training/cli_types.py",
    "pyrolysis_lignocellulosic_ai_training/repo_ingest.py",
    "pyrolysis_lignocellulosic_ai_training/local_rag.py",
    "pyrolysis_lignocellulosic_ai_training/remote_rag.py",
    "pyrolysis_lignocellulosic_ai_training/google_patents_ingest.py",
    "pyrolysis_lignocellulosic_ai_training/patent_corpus.py",
    "scripts/privacy_guard.py",
]


def run_step(
    label: str,
    command: list[str],
    report_results: list[dict[str, object]] | None = None,
) -> int:
    LOGGER.info("\n=== %s ===", label)
    if report_results is None:
        return_code = subprocess.run(command, cwd=str(ROOT)).returncode
    else:
        completed = subprocess.run(
            command,
            cwd=str(ROOT),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        output = completed.stdout or ""
        if output:
            LOGGER.info("%s", output.rstrip())
        report_results.append(
            {
                "name": label,
                "command": command,
                "exit_code": completed.returncode,
                "status": "passed" if completed.returncode == 0 else "failed",
                "output": output,
            }
        )
        return_code = completed.returncode
    LOGGER.info("Exit code: %s", return_code)
    return return_code


def _json_object(value: object, context: str) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be a JSON object with string keys")
    return cast(dict[str, object], value)


def bandit_json_to_sarif(report: dict[str, object]) -> dict[str, object]:
    raw_results = report.get("results", [])
    if not isinstance(raw_results, list):
        raise ValueError("Bandit report results must be a list")

    severity_mapping = {
        "HIGH": ("error", "8.0"),
        "MEDIUM": ("warning", "6.0"),
        "LOW": ("note", "3.0"),
    }
    rules: dict[str, dict[str, object]] = {}
    sarif_results: list[dict[str, object]] = []

    for index, raw_result in enumerate(raw_results):
        result = _json_object(raw_result, f"Bandit result {index}")
        rule_id = result.get("test_id")
        if not isinstance(rule_id, str) or not rule_id:
            raise ValueError(f"Bandit result {index} is missing a test_id")
        test_name = result.get("test_name")
        issue_text = result.get("issue_text")
        filename = result.get("filename")
        if not isinstance(test_name, str) or not isinstance(issue_text, str) or not isinstance(filename, str):
            raise ValueError(f"Bandit result {index} is missing issue details")
        severity = result.get("issue_severity")
        level, security_severity = severity_mapping.get(
            severity if isinstance(severity, str) else "",
            ("warning", "5.0"),
        )

        rule: dict[str, object] = {
            "id": rule_id,
            "shortDescription": {"text": test_name},
            "fullDescription": {"text": issue_text},
            "properties": {"tags": ["security"], "security-severity": security_severity},
        }
        cwe = result.get("issue_cwe")
        if isinstance(cwe, dict):
            cwe_id = cwe.get("id")
            cwe_link = cwe.get("link")
            if isinstance(cwe_id, int) and not isinstance(cwe_id, bool):
                rule["properties"] = {
                    "tags": ["security", f"CWE-{cwe_id}"],
                    "security-severity": security_severity,
                }
            if isinstance(cwe_link, str):
                rule["helpUri"] = cwe_link
        rules.setdefault(rule_id, rule)

        physical_location: dict[str, object] = {
            "artifactLocation": {"uri": Path(filename).as_posix()},
        }
        line_number = result.get("line_number")
        if isinstance(line_number, int) and not isinstance(line_number, bool) and line_number > 0:
            physical_location["region"] = {"startLine": line_number}
        sarif_results.append(
            {
                "ruleId": rule_id,
                "level": level,
                "message": {"text": issue_text},
                "locations": [{"physicalLocation": physical_location}],
                "properties": {
                    "issue_severity": severity,
                    "issue_confidence": result.get("issue_confidence"),
                },
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Bandit",
                        "informationUri": "https://bandit.readthedocs.io/",
                        "rules": list(rules.values()),
                    }
                },
                "results": sarif_results,
            }
        ],
    }


def add_common_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--format", action="store_true", help="Run Black formatting check")
    parser.add_argument("--fix-format", action="store_true", help="Auto-format Python files with Black")
    parser.add_argument("--lint", action="store_true", help="Run Ruff lint checks")
    parser.add_argument("--mypy", action="store_true", help="Run mypy static analysis")
    parser.add_argument("--security", action="store_true", help="Run Bandit security scan")
    parser.add_argument("--deps-audit", action="store_true", help="Run pip-audit dependency vulnerability scan")
    parser.add_argument("--image-scan", action="store_true", help="Run Grype container image security scan")
    parser.add_argument("--tests", action="store_true", help="Run unit tests")
    parser.add_argument("--privacy", action="store_true", help="Run privacy content/path scan")
    parser.add_argument("--compose", action="store_true", help="Validate Docker Compose config")
    parser.add_argument("--all", action="store_true", help="Run all quality checks")
    parser.add_argument(
        "--report-dir",
        type=Path,
        help="Write machine-readable check results and a Markdown summary to this directory",
    )
    parser.add_argument(
        "--defer-failure",
        action="store_true",
        help="Report check failures without failing this process; requires --report-dir",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local CI for the project quality gates")
    add_common_parser(parser)
    args = parser.parse_args(argv)
    if args.defer_failure and args.report_dir is None:
        parser.error("--defer-failure requires --report-dir")
    return args


def run_format(check_only: bool = True, report_results: list[dict[str, object]] | None = None) -> int:
    command = [sys.executable, "-m", "black"]
    if check_only:
        command.append("--check")
    command.extend(PYTHON_FILES)
    return run_step("Black format check" if check_only else "Black auto-format", command, report_results)


def run_lint(
    report_results: list[dict[str, object]] | None = None,
    report_dir: Path | None = None,
) -> int:
    command = [sys.executable, "-m", "ruff", "check"]
    if report_dir is not None:
        command.extend(["--output-format", "junit", "--output-file", str(report_dir / "ruff.xml")])
    command.extend(PYTHON_FILES)
    return run_step("Ruff lint", command, report_results)


def run_mypy(
    report_results: list[dict[str, object]] | None = None,
    report_dir: Path | None = None,
) -> int:
    command = [sys.executable, "-m", "mypy"]
    if report_dir is not None:
        command.append(f"--junit-xml={report_dir / 'mypy.xml'}")
    command.extend(PYTHON_FILES)
    return run_step("Mypy static analysis", command, report_results)


def run_security(
    report_results: list[dict[str, object]] | None = None,
    report_dir: Path | None = None,
) -> int:
    command = [sys.executable, "-m", "bandit", "-c", "pyproject.toml", "-r", *BANDIT_SCAN_PATHS]
    report_json: Path | None = None
    report_sarif: Path | None = None
    if report_dir is not None:
        report_json = report_dir / "bandit.json"
        report_sarif = report_dir / "bandit.sarif"
        command.extend(["-f", "json", "-o", str(report_json)])
    exit_code = run_step("Bandit security scan", command, report_results)
    if report_json is not None and report_sarif is not None:
        if report_json.is_file():
            report = _json_object(json.loads(report_json.read_text(encoding="utf-8")), "Bandit report")
            sarif = bandit_json_to_sarif(report)
            report_sarif.write_text(json.dumps(sarif, indent=2) + "\n", encoding="utf-8")
        else:
            message = "Bandit JSON report is missing; SARIF output was not generated."
            LOGGER.error("%s", message)
            exit_code = exit_code or 1
            if report_results:
                report_results[-1]["status"] = "failed"
                report_results[-1]["exit_code"] = exit_code
                report_results[-1]["output"] = f"{report_results[-1]['output']}\n{message}".strip()
    return exit_code


def run_deps_audit(
    report_results: list[dict[str, object]] | None = None,
    report_dir: Path | None = None,
) -> int:
    command = [
        sys.executable,
        "-m",
        "pip_audit",
        "-r",
        "pyrolysis_lignocellulosic_ai_training/requirements.txt",
        "--no-deps",
        "--progress-spinner",
        "off",
    ]
    if report_dir is not None:
        command.extend(["--format", "json", "--output", str(report_dir / "pip-audit.json")])
    return run_step("Dependency vulnerability scan (pip-audit)", command, report_results)


def run_tests(
    report_results: list[dict[str, object]] | None = None,
    report_dir: Path | None = None,
) -> int:
    if report_dir is None:
        command = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]
    else:
        junit_dir = report_dir / "junit"
        junit_dir.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "xmlrunner", "discover", "-s", "tests", "-v", "-o", str(junit_dir)]
    return run_step(
        "Unit tests",
        command,
        report_results,
    )


def run_privacy_scan(report_results: list[dict[str, object]] | None = None) -> int:
    return run_step("Privacy scan", [sys.executable, "scripts/privacy_guard.py", "--scan-all"], report_results)


def compose_command(*args: str) -> list[str]:
    compose_file = os.environ.get("COMPOSE_FILE")
    if not compose_file:
        compose_file = str((ROOT / "docker" / "docker-compose.yml").resolve())
    cmd = ["docker", "compose", "-f", compose_file, *args]
    return cmd


def run_compose_check(report_results: list[dict[str, object]] | None = None) -> int:
    docker_path = shutil.which("docker")
    if not docker_path:
        LOGGER.warning("Docker CLI not found; skipping compose validation.")
        return 0
    return run_step("Compose validation", compose_command("config"), report_results)


def run_image_scan(report_results: list[dict[str, object]] | None = None) -> int:
    docker_path = shutil.which("docker")
    if not docker_path:
        LOGGER.warning("Docker CLI not found; skipping image scan.")
        return 0
    return run_step(
        "Container image security scan (grype)",
        compose_command("--profile", "ci", "run", "--rm", "grype"),
        report_results,
    )


def write_ci_report(report_dir: Path, results: list[dict[str, object]]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    passed = sum(result["status"] == "passed" for result in results)
    failed = len(results) - passed
    report = {"passed": passed, "failed": failed, "checks": results}
    (report_dir / "ci-results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    lines = [
        "## CI check results",
        "",
        f"Passed: **{passed}** | Failed: **{failed}**",
        "",
        "| Check | Result | Exit code |",
        "| --- | --- | ---: |",
    ]
    for result in results:
        lines.append(f"| {result['name']} | {result['status']} | {result['exit_code']} |")
    for result in results:
        if result["status"] != "failed" or not result["output"]:
            continue
        output_lines = str(result["output"]).splitlines()
        excerpt = "\n".join(output_lines[:60])
        if len(output_lines) > 60:
            excerpt += f"\n... ({len(output_lines) - 60} more lines; see ci-results.json artifact)"
        excerpt = excerpt.replace("```", "'''")
        lines.extend(["", f"### {result['name']} output", "", "```text", excerpt, "```"])
    (report_dir / "ci-results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main_for_tests(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.report_dir is not None:
        args.report_dir.mkdir(parents=True, exist_ok=True)
    report_options = {"report_dir": args.report_dir} if args.report_dir is not None else {}
    report_results: list[dict[str, object]] | None = [] if args.report_dir else None
    first_failure = 0

    def run_check(check, *check_args, **check_kwargs):
        nonlocal first_failure
        if report_results is None:
            result = check(*check_args, **check_kwargs)
        else:
            result = check(*check_args, report_results=report_results, **check_kwargs)
        if result != 0 and first_failure == 0:
            first_failure = result
        return result

    run_all = args.all or not any(
        [
            args.format,
            args.fix_format,
            args.lint,
            args.mypy,
            args.security,
            args.deps_audit,
            args.image_scan,
            args.tests,
            args.privacy,
            args.compose,
        ]
    )

    if run_all or args.tests:
        exit_code = run_check(run_tests, **report_options)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.security:
        exit_code = run_check(run_security, **report_options)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.deps_audit:
        exit_code = run_check(run_deps_audit, **report_options)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.image_scan:
        exit_code = run_check(run_image_scan)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.privacy:
        exit_code = run_check(run_privacy_scan)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.format:
        exit_code = run_check(run_format, check_only=True)
        if exit_code != 0 and report_results is None:
            return exit_code

    if args.fix_format:
        exit_code = run_check(run_format, check_only=False)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.lint:
        exit_code = run_check(run_lint, **report_options)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.mypy:
        exit_code = run_check(run_mypy, **report_options)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.compose:
        exit_code = run_check(run_compose_check)
        if exit_code != 0 and report_results is None:
            return exit_code

    if report_results is not None and args.report_dir is not None:
        write_ci_report(args.report_dir, report_results)
        return 0 if args.defer_failure else first_failure
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return main_for_tests()


if __name__ == "__main__":
    raise SystemExit(main())
