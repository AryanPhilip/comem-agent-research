"""Test runner for the local finance benchmark."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

from browser_env import ScriptBrowserEnv
from utils.metrics_tracker import InferenceMetricsTracker

from .audit import AuditBundleWriter
from .erp_app import FinanceFixtureHarness
from .manifests import (
    extract_candidate_manifest_from_video,
    load_workflow_manifest,
    save_workflow_manifest,
)
from .runtime import FinanceWorkflowRuntime
from .scenarios import get_finance_scenario


class TestRunner:
    def __init__(self, args: argparse.Namespace, provider):
        self.args = args
        self.provider = provider
        self.logger = logging.getLogger("logger")
        self.env = ScriptBrowserEnv(
            headless=True,
            slow_mo=args.slow_mo,
            viewport_size={
                "width": args.viewport_width,
                "height": args.viewport_height,
            },
            save_trace_enabled=args.save_trace_enabled,
            sleep_after_execution=args.sleep_after_execution,
            args=args,
        )
        self.metrics_tracker = InferenceMetricsTracker(
            args.result_dir,
            {
                "evaluation_type": "finance_local",
                "finance_scenario": args.finance_scenario,
                "model_provider": args.model_provider,
                "model_name": args.model_name,
            },
        )

    def run(self, scenario_names: List[str]):
        try:
            for scenario_name in scenario_names:
                self._run_scenario(scenario_name)
        finally:
            self.env.close()
        return self.metrics_tracker.save_summary()

    def _resolve_manifest(self, audit: AuditBundleWriter):
        if getattr(self.args, "demo_manifest_path", None):
            return load_workflow_manifest(
                self.args.demo_manifest_path,
                require_review=getattr(self.args, "require_demo_review", False),
            )
        if getattr(self.args, "video_input_path", None):
            manifest = extract_candidate_manifest_from_video(
                self.args.video_input_path,
                provider=self.provider,
            )
            audit.write_manifest(manifest.to_dict(), name="video_candidate_manifest.json")
            if getattr(self.args, "require_demo_review", False):
                raise ValueError("Video-derived manifest requires review before execution.")
            return manifest
        return None

    def _run_scenario(self, scenario_name: str):
        scenario = get_finance_scenario(scenario_name)
        harness = FinanceFixtureHarness(scenario)
        base_urls = harness.start()
        task_id = scenario.name
        self.metrics_tracker.start_task(task_id, {"scenario": scenario.name})

        audit_dir = Path(getattr(self.args, "audit_output_dir", "") or self.args.result_dir) / scenario.name
        audit = AuditBundleWriter(
            output_dir=audit_dir,
            run_metadata={
                "scenario": scenario.name,
                "description": scenario.description,
                "base_urls": base_urls,
                "model_provider": self.args.model_provider,
                "model_name": self.args.model_name,
            },
        )
        audit.write_run_metadata()

        try:
            self.env.reset()
            self.env.page.goto(base_urls["erp_a"] + "/login")
            manifest = self._resolve_manifest(audit)
            runtime = FinanceWorkflowRuntime(
                page=self.env.page,
                scenario=scenario,
                base_urls=base_urls,
                provider=self.provider,
                audit=audit,
                manifest=manifest,
            )
            report = runtime.run()
            self.metrics_tracker.end_task(
                task_id,
                success=bool(report["success"]),
                steps=len(runtime.state.action_history),
                final_url=self.env.page.url,
                extra_metadata={
                    "finance_success": bool(report["success"]),
                    "field_accuracy": report["field_accuracy"],
                    "deterministic_fallbacks": runtime.state.fallback_count,
                    "audit_complete": True,
                    "review_conversion_success": bool(manifest and manifest.review_status == "approved"),
                },
            )
        except Exception as exc:
            self.metrics_tracker.end_task(
                task_id,
                success=False,
                final_url=self.env.page.url if getattr(self.env, "page", None) else None,
                extra_metadata={
                    "finance_success": False,
                    "field_accuracy": 0.0,
                    "deterministic_fallbacks": 0,
                    "audit_complete": False,
                    "failure_reason": str(exc),
                },
            )
            raise
        finally:
            harness.stop()
