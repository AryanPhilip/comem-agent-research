import argparse
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.getcwd(), "CoMEM-Agent-Inference"))

from agent.controller import StepVerifier, build_structured_page_state  # noqa: E402
from agent.llm_config import create_finance_model_provider  # noqa: E402


class FinanceProviderAndVerifierTest(unittest.TestCase):
    def test_create_finance_mock_provider(self):
        args = argparse.Namespace(
            model_provider="mock",
            model_name=None,
            api_base=None,
            api_key_env="NVIDIA_API_KEY",
        )

        provider = create_finance_model_provider(args)

        self.assertEqual(provider.provider_name, "mock")

    def test_create_finance_nvidia_provider_uses_phi4_default(self):
        args = argparse.Namespace(
            model_provider="nvidia",
            model_name=None,
            api_base=None,
            api_key_env="NVIDIA_API_KEY",
        )

        provider = create_finance_model_provider(args)

        self.assertEqual(provider.provider_name, "nvidia")
        self.assertEqual(
            provider.model_name,
            "microsoft/phi-4-multimodal-instruct",
        )

    def test_verifier_detects_finance_session_timeout(self):
        verifier = StepVerifier()
        state = build_structured_page_state(
            current_url="http://127.0.0.1:5101/login",
            action_history=["open invoice list"],
            current_subgoal="search invoice",
            failure_state="",
        )

        result = verifier.verify(
            intent="reconcile invoice INV-100",
            state=state,
            action_history=["open invoice list"],
            response_history=[],
            site="erp-a.local",
            workflow_domain="finance",
            page_text="Session expired. Please sign in again.",
        )

        self.assertTrue(result.needs_refresh)
        self.assertEqual(result.failure_state, "session_timeout")


if __name__ == "__main__":
    unittest.main()
