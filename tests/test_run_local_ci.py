import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
RUN_LOCAL_CI_PATH = ROOT / "run_local_ci.py"
RUN_LOCAL_CI_SPEC = importlib.util.spec_from_file_location("run_local_ci_reports", RUN_LOCAL_CI_PATH)
assert RUN_LOCAL_CI_SPEC is not None
assert RUN_LOCAL_CI_SPEC.loader is not None
run_local_ci = importlib.util.module_from_spec(RUN_LOCAL_CI_SPEC)
RUN_LOCAL_CI_SPEC.loader.exec_module(run_local_ci)


class RunLocalCiReportTests(unittest.TestCase):
    def test_run_step_captures_command_output(self):
        results: list[dict[str, object]] = []
        completed = run_local_ci.subprocess.CompletedProcess(args=["check"], returncode=1, stdout="failure detail\n")

        with (
            mock.patch.object(run_local_ci.subprocess, "run", return_value=completed),
            mock.patch("builtins.print"),
        ):
            exit_code = run_local_ci.run_step("Example check", ["check"], results)

        self.assertEqual(exit_code, 1)
        self.assertEqual(results[0]["status"], "failed")
        self.assertEqual(results[0]["output"], "failure detail\n")

    def test_report_mode_continues_after_a_failed_check(self):
        def fake_run_tests(report_results):
            report_results.append(
                {"name": "Unit tests", "command": ["tests"], "exit_code": 1, "status": "failed", "output": "failure"}
            )
            return 1

        def fake_run_security(report_results):
            report_results.append(
                {"name": "Bandit", "command": ["bandit"], "exit_code": 0, "status": "passed", "output": ""}
            )
            return 0

        with tempfile.TemporaryDirectory() as report_dir:
            with (
                mock.patch.object(run_local_ci, "run_tests", side_effect=fake_run_tests),
                mock.patch.object(run_local_ci, "run_security", side_effect=fake_run_security),
            ):
                exit_code = run_local_ci.main_for_tests(["--tests", "--security", "--report-dir", report_dir])

            report = json.loads((Path(report_dir) / "ci-results.json").read_text(encoding="utf-8"))
            summary = (Path(report_dir) / "ci-results.md").read_text(encoding="utf-8")

        self.assertEqual(exit_code, 1)
        self.assertEqual([check["status"] for check in report["checks"]], ["failed", "passed"])
        self.assertIn("failure", report["checks"][0]["output"])
        self.assertIn("Unit tests output", summary)

    def test_deferred_failure_is_recorded_but_returns_success(self):
        def fake_run_tests(report_results):
            report_results.append(
                {"name": "Unit tests", "command": ["tests"], "exit_code": 1, "status": "failed", "output": "failure"}
            )
            return 1

        with tempfile.TemporaryDirectory() as report_dir:
            with mock.patch.object(run_local_ci, "run_tests", side_effect=fake_run_tests):
                exit_code = run_local_ci.main_for_tests(["--tests", "--report-dir", report_dir, "--defer-failure"])

            report = json.loads((Path(report_dir) / "ci-results.json").read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["checks"][0]["status"], "failed")


if __name__ == "__main__":
    unittest.main()
