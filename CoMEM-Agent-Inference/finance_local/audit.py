"""Structured audit output for finance workflow runs."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


def _json_default(value: Any) -> str:
    return str(value)


class AuditBundleWriter:
    def __init__(self, output_dir: Path, run_metadata: Dict[str, Any]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.screenshots_dir = self.output_dir / "screenshots"
        self.screenshots_dir.mkdir(parents=True, exist_ok=True)
        self.run_metadata = dict(run_metadata)
        self._actions: List[Dict[str, Any]] = []

    def write_run_metadata(self) -> Path:
        payload = dict(self.run_metadata)
        payload.setdefault("started_at", datetime.utcnow().isoformat() + "Z")
        path = self.output_dir / "run.json"
        path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
        return path

    def log_action(self, action_record: Dict[str, Any]) -> Path:
        record = dict(action_record)
        record.setdefault("timestamp", datetime.utcnow().isoformat() + "Z")
        self._actions.append(record)
        path = self.output_dir / "actions.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=_json_default) + "\n")
        return path

    def capture_screenshot(self, page: Any, label: str) -> Optional[str]:
        if page is None or not hasattr(page, "screenshot"):
            return None
        safe_label = re.sub(r"[^a-zA-Z0-9._-]+", "-", label).strip("-") or "step"
        screenshot_path = self.screenshots_dir / "{:02d}-{}.png".format(len(self._actions) + 1, safe_label)
        page.screenshot(path=str(screenshot_path), full_page=True)
        return str(screenshot_path)

    def write_report(self, report: Dict[str, Any]) -> Path:
        report_payload = dict(report)
        report_payload.setdefault("completed_at", datetime.utcnow().isoformat() + "Z")
        json_path = self.output_dir / "report.json"
        json_path.write_text(json.dumps(report_payload, indent=2, default=_json_default), encoding="utf-8")

        html_path = self.output_dir / "report.html"
        html_path.write_text(self._build_html_report(report_payload), encoding="utf-8")
        return json_path

    def write_manifest(self, manifest: Dict[str, Any], name: str = "workflow_manifest.json") -> Path:
        path = self.output_dir / name
        path.write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")
        return path

    def _build_html_report(self, report: Dict[str, Any]) -> str:
        action_items = "\n".join(
            "<li><strong>{}</strong> - {} ({})</li>".format(
                action.get("workflow_primitive", "unknown"),
                action.get("status", "unknown"),
                action.get("page_url", "n/a"),
            )
            for action in self._actions
        )
        return """<!doctype html>
<html>
  <head>
    <meta charset="utf-8" />
    <title>Finance Audit Report</title>
  </head>
  <body>
    <h1>Finance Audit Report</h1>
    <pre>{report}</pre>
    <h2>Actions</h2>
    <ul>{actions}</ul>
  </body>
</html>
""".format(
            report=json.dumps(report, indent=2, default=_json_default),
            actions=action_items,
        )
