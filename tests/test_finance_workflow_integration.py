import argparse
import os
import sys
import tempfile
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.join(os.getcwd(), "CoMEM-Agent-Inference"))

from agent.llm_config import create_finance_model_provider  # noqa: E402
from finance_local.audit import AuditBundleWriter  # noqa: E402
from finance_local.erp_app import FinanceFixtureHarness  # noqa: E402
from finance_local.runtime import FinanceWorkflowRuntime  # noqa: E402
from finance_local.scenarios import get_finance_scenario  # noqa: E402


class FinanceWorkflowIntegrationTest(unittest.TestCase):
    def _run_scenario(self, scenario_name):
        scenario = get_finance_scenario(scenario_name)
        provider = create_finance_model_provider(
            argparse.Namespace(
                model_provider="mock",
                model_name=None,
                api_base=None,
                api_key_env="NVIDIA_API_KEY",
            )
        )

        harness = FinanceFixtureHarness(scenario, base_port=5201)
        base_urls = harness.start()

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                audit = AuditBundleWriter(
                    output_dir=Path(tmpdir),
                    run_metadata={"scenario": scenario.name},
                )
                audit.write_run_metadata()
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(headless=True)
                    page = browser.new_page()
                    runtime = FinanceWorkflowRuntime(
                        page=page,
                        scenario=scenario,
                        base_urls=base_urls,
                        provider=provider,
                        audit=audit,
                    )

                    report = runtime.run()
                    browser.close()
                    return report
        finally:
            harness.stop()

    def test_happy_path_reconciles_invoice_locally(self):
        report = self._run_scenario("happy_path")
        self.assertTrue(report["success"])
        self.assertEqual(report["final_status"], "reconciled")

    def test_amount_mismatch_records_exception(self):
        report = self._run_scenario("amount_mismatch")
        self.assertTrue(report["success"])
        self.assertEqual(report["final_status"], "exception")
        self.assertEqual(report["comparison_result"], "mismatch")

    def test_missing_invoice_records_exception(self):
        report = self._run_scenario("missing_invoice")
        self.assertTrue(report["success"])
        self.assertEqual(report["final_status"], "exception")

    def test_stale_session_recovers_and_reconciles(self):
        report = self._run_scenario("stale_session")
        self.assertTrue(report["success"])
        self.assertEqual(report["final_status"], "reconciled")


if __name__ == "__main__":
    unittest.main()
