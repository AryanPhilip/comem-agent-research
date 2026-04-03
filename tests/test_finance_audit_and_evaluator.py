import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.getcwd(), "CoMEM-Agent-Inference"))

from finance_local.audit import AuditBundleWriter  # noqa: E402
from finance_local.evaluator import evaluate_finance_run  # noqa: E402
from finance_local.scenarios import get_finance_scenario  # noqa: E402


class FinanceAuditAndEvaluatorTest(unittest.TestCase):
    def test_audit_bundle_writes_required_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            audit = AuditBundleWriter(
                output_dir=Path(tmpdir),
                run_metadata={"scenario": "happy_path"},
            )
            audit.write_run_metadata()
            audit.log_action(
                {
                    "workflow_primitive": "login",
                    "page_url": "http://127.0.0.1:5101/login",
                    "status": "success",
                }
            )
            audit.write_report({"status": "reconciled", "success": True})

            self.assertTrue((Path(tmpdir) / "run.json").exists())
            self.assertTrue((Path(tmpdir) / "actions.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "report.json").exists())
            self.assertTrue((Path(tmpdir) / "report.html").exists())

    def test_finance_evaluator_scores_reconciled_result(self):
        scenario = get_finance_scenario("happy_path")

        result = evaluate_finance_run(
            scenario=scenario,
            extracted_source=scenario.erp_a.invoice,
            extracted_target=scenario.erp_b.invoice,
            final_status="reconciled",
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["field_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
