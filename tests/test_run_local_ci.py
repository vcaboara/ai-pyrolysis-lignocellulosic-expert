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
    def test_quality_checks_include_every_test_module(self):
        test_paths = {path.relative_to(ROOT).as_posix() for path in (ROOT / "tests").glob("test_*.py")}

        self.assertTrue(test_paths.issubset(set(run_local_ci.PYTHON_FILES)))

    def test_run_step_captures_command_output(self):
        results: list[dict[str, object]] = []
        completed = run_local_ci.subprocess.CompletedProcess(args=["check"], returncode=1, stdout="failure detail\n")

        with (
            mock.patch.object(run_local_ci.subprocess, "run", return_value=completed),
            self.assertLogs(run_local_ci.LOGGER, level="INFO") as logs,
        ):
            exit_code = run_local_ci.run_step("Example check", ["check"], results)

        self.assertEqual(exit_code, 1)
        self.assertEqual(results[0]["status"], "failed")
        self.assertEqual(results[0]["output"], "failure detail\n")
        self.assertIn("failure detail", "\n".join(logs.output))

    def test_run_tests_writes_junit_xml_when_report_dir_is_set(self):
        with tempfile.TemporaryDirectory() as report_dir:
            with mock.patch.object(run_local_ci, "run_step", return_value=0) as run_step:
                exit_code = run_local_ci.run_tests(report_dir=Path(report_dir))

        self.assertEqual(exit_code, 0)
        command = run_step.call_args.args[1]
        self.assertIn("xmlrunner", command)
        self.assertIn("-o", command)
        self.assertTrue(any(argument.endswith("junit") for argument in command))

    def test_bandit_json_is_converted_to_sarif_with_location_and_severity(self):
        sarif = run_local_ci.bandit_json_to_sarif(
            {
                "results": [
                    {
                        "test_id": "B307",
                        "test_name": "Use of eval",
                        "issue_text": "Use of possibly insecure function.",
                        "issue_severity": "HIGH",
                        "issue_confidence": "MEDIUM",
                        "filename": "scripts/example.py",
                        "line_number": 12,
                        "issue_cwe": {"id": 95, "link": "https://cwe.mitre.org/data/definitions/95.html"},
                    }
                ]
            }
        )

        run = sarif["runs"][0]
        result = run["results"][0]
        rule = run["tool"]["driver"]["rules"][0]
        self.assertEqual(result["ruleId"], "B307")
        self.assertEqual(result["level"], "error")
        self.assertEqual(result["locations"][0]["physicalLocation"]["region"]["startLine"], 12)
        self.assertEqual(rule["properties"]["security-severity"], "8.0")
        self.assertEqual(rule["helpUri"], "https://cwe.mitre.org/data/definitions/95.html")

    def test_bandit_json_with_no_findings_is_valid_sarif(self):
        sarif = run_local_ci.bandit_json_to_sarif({"results": []})

        self.assertEqual(sarif["version"], "2.1.0")
        self.assertEqual(sarif["runs"][0]["tool"]["driver"]["rules"], [])
        self.assertEqual(sarif["runs"][0]["results"], [])

    def test_missing_bandit_json_report_fails_the_check(self):
        results: list[dict[str, object]] = []
        completed = run_local_ci.subprocess.CompletedProcess(args=["bandit"], returncode=0, stdout="")

        with tempfile.TemporaryDirectory() as report_dir:
            with (
                mock.patch.object(run_local_ci.subprocess, "run", return_value=completed),
                self.assertLogs(run_local_ci.LOGGER, level="ERROR"),
            ):
                exit_code = run_local_ci.run_security(results, Path(report_dir))

        self.assertEqual(exit_code, 1)
        self.assertEqual(results[0]["status"], "failed")
        self.assertIn("JSON report is missing", str(results[0]["output"]))

    def test_report_mode_continues_after_a_failed_check(self):
        def fake_run_tests(report_results, report_dir=None):
            self.assertIsNotNone(report_dir)
            report_results.append(
                {"name": "Unit tests", "command": ["tests"], "exit_code": 1, "status": "failed", "output": "failure"}
            )
            return 1

        def fake_run_security(report_results, report_dir=None):
            self.assertIsNotNone(report_dir)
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
        def fake_run_tests(report_results, report_dir=None):
            self.assertIsNotNone(report_dir)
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
