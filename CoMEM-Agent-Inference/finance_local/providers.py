"""Provider abstraction for finance workflow planning and demo extraction."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_NVIDIA_MODEL = "microsoft/phi-4-multimodal-instruct"
DEFAULT_NVIDIA_API_BASE = "https://integrate.api.nvidia.com/v1"


@dataclass
class FinanceProviderDecision:
    workflow_primitive: str
    reasoning: str
    raw_response: str = ""
    source: str = "model"


class BaseFinanceModelProvider:
    provider_name = "base"

    def decide_next_primitive(self, context: Dict[str, Any]) -> FinanceProviderDecision:
        raise NotImplementedError

    def extract_video_steps(self, frame_paths: List[Path]) -> List[Dict[str, Any]]:
        return [
            {
                "candidate_action": "review_frame",
                "extracted_visible_text": frame_path.stem,
                "screenshot_path": str(frame_path),
                "timestamp": "",
            }
            for frame_path in frame_paths
        ]


class MockFinanceModelProvider(BaseFinanceModelProvider):
    provider_name = "mock"

    def decide_next_primitive(self, context: Dict[str, Any]) -> FinanceProviderDecision:
        failure_state = context.get("failure_state", "")
        if failure_state == "session_timeout":
            primitive = "login"
        else:
            primitive = context.get("expected_primitive", "record_exception")
        return FinanceProviderDecision(
            workflow_primitive=primitive,
            reasoning="Mock provider selected the expected finance primitive.",
            source="mock",
        )


class OpenAICompatibleFinanceProvider(BaseFinanceModelProvider):
    def __init__(
        self,
        provider_name: str,
        model_name: str,
        api_base: str,
        api_key_env: str,
    ):
        self.provider_name = provider_name
        self.model_name = model_name
        self.api_base = api_base
        self.api_key_env = api_key_env
        self._client = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError("openai package is required for live finance providers.") from exc

        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            return None
        self._client = OpenAI(base_url=self.api_base, api_key=api_key)
        return self._client

    def decide_next_primitive(self, context: Dict[str, Any]) -> FinanceProviderDecision:
        expected_primitive = context.get("expected_primitive", "record_exception")
        client = self._get_client()
        if client is None:
            return FinanceProviderDecision(
                workflow_primitive=expected_primitive,
                reasoning="API key unavailable, falling back to deterministic primitive.",
                source="fallback",
            )

        allowed = context.get("allowed_primitives", [expected_primitive])
        prompt = {
            "task": context.get("task_description", ""),
            "expected_primitive": expected_primitive,
            "allowed_primitives": allowed,
            "current_system": context.get("current_system", ""),
            "page_summary": context.get("page_summary", ""),
            "failure_state": context.get("failure_state", ""),
        }
        response = client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            max_tokens=200,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a finance workflow planner. "
                        "Return strict JSON with keys workflow_primitive and reasoning."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt)},
            ],
        )
        raw_response = response.choices[0].message.content or ""
        try:
            payload = json.loads(raw_response)
            primitive = payload.get("workflow_primitive", expected_primitive)
            if primitive not in allowed:
                primitive = expected_primitive
        except Exception:
            primitive = expected_primitive
        return FinanceProviderDecision(
            workflow_primitive=primitive,
            reasoning="Live provider selected the next workflow primitive.",
            raw_response=raw_response,
            source=self.provider_name,
        )

    def extract_video_steps(self, frame_paths: List[Path]) -> List[Dict[str, Any]]:
        return [
            {
                "candidate_action": "review_frame",
                "extracted_visible_text": frame_path.stem,
                "screenshot_path": str(frame_path),
                "timestamp": "",
                "metadata": {"provider": self.provider_name},
            }
            for frame_path in frame_paths
        ]
