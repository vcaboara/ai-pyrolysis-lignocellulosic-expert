import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Bandit intentionally targets the shipped Python package and repo-support scripts.
# Tests and generated data directories are excluded from the security baseline.
BANDIT_SCAN_PATHS = [
    "pyrolysis_lignocellulosic_ai_training",
    "scripts",
]
PYTHON_FILES = [
    "run_local_ci.py",
    "utils/docker_ollama.py",
    "tests/test_docker_ollama.py",
    "tests/test_local_rag.py",
    "tests/test_run_local_ci.py",
    "pyrolysis_lignocellulosic_ai_training/interactive_shell.py",
    "pyrolysis_lignocellulosic_ai_training/repo_ingest.py",
    "pyrolysis_lignocellulosic_ai_training/local_rag.py",
    "pyrolysis_lignocellulosic_ai_training/google_patents_ingest.py",
    "scripts/privacy_guard.py",
]


def run_step(label: str, command: list[str], report_results: list[dict[str, object]] | None = None) -> int:
    print(f"\n=== {label} ===")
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
        print(output, end="" if output.endswith("\n") or not output else "\n")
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
    print(f"Exit code: {return_code}")
    return return_code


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


def run_lint(report_results: list[dict[str, object]] | None = None) -> int:
    return run_step("Ruff lint", [sys.executable, "-m", "ruff", "check", *PYTHON_FILES], report_results)


def run_mypy(report_results: list[dict[str, object]] | None = None) -> int:
    return run_step("Mypy static analysis", [sys.executable, "-m", "mypy", *PYTHON_FILES], report_results)


def run_security(report_results: list[dict[str, object]] | None = None) -> int:
    command = [sys.executable, "-m", "bandit", "-c", "pyproject.toml", "-r", *BANDIT_SCAN_PATHS]
    return run_step("Bandit security scan", command, report_results)


def run_deps_audit(report_results: list[dict[str, object]] | None = None) -> int:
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
    return run_step("Dependency vulnerability scan (pip-audit)", command, report_results)


def run_tests(report_results: list[dict[str, object]] | None = None) -> int:
    return run_step(
        "Unit tests",
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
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
        print("\nDocker CLI not found; skipping compose validation.")
        return 0
    return run_step("Compose validation", compose_command("config"), report_results)


def run_image_scan(report_results: list[dict[str, object]] | None = None) -> int:
    docker_path = shutil.which("docker")
    if not docker_path:
        print("\nDocker CLI not found; skipping image scan.")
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
        exit_code = run_check(run_tests)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.security:
        exit_code = run_check(run_security)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.deps_audit:
        exit_code = run_check(run_deps_audit)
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
        exit_code = run_check(run_lint)
        if exit_code != 0 and report_results is None:
            return exit_code

    if run_all or args.mypy:
        exit_code = run_check(run_mypy)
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
    return main_for_tests()


if __name__ == "__main__":
    raise SystemExit(main())
