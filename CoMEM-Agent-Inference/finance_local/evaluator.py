"""Scenario evaluation helpers for local finance runs."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Dict, Optional

from .scenarios import FinanceScenario


def _normalize_record(record: Optional[Dict[str, str]]) -> Dict[str, str]:
    if record is None:
        return {}
    if is_dataclass(record):
        return asdict(record)
    return dict(record)


def evaluate_finance_run(
    scenario: FinanceScenario,
    extracted_source: Optional[Dict[str, str]],
    extracted_target: Optional[Dict[str, str]],
    final_status: str,
) -> Dict[str, object]:
    extracted_source = _normalize_record(extracted_source)
    extracted_target = _normalize_record(extracted_target)

    required_fields = list(scenario.required_evidence)
    field_matches = {}
    matched = 0

    for field_name in required_fields:
        source_value = extracted_source.get(field_name)
        target_value = extracted_target.get(field_name)
        is_match = source_value is not None and target_value is not None and source_value == target_value
        field_matches[field_name] = {
            "source": source_value,
            "target": target_value,
            "match": is_match,
        }
        if is_match:
            matched += 1

    field_accuracy = float(matched) / float(len(required_fields)) if required_fields else 1.0
    success = final_status == scenario.expected_result
    if scenario.expected_result == "reconciled":
        success = success and field_accuracy == 1.0

    return {
        "success": success,
        "expected_status": scenario.expected_result,
        "final_status": final_status,
        "field_accuracy": field_accuracy,
        "field_matches": field_matches,
        "failure_injections": list(scenario.failure_injections),
    }
