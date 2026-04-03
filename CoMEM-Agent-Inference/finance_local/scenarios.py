"""Scenario definitions for the local finance benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional


@dataclass
class InvoiceRecord:
    invoice_id: str
    vendor: str
    amount: str
    currency: str
    due_date: str
    status: str = "open"

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class ERPFixtureConfig:
    system_name: str
    username: str
    password: str
    invoice: Optional[InvoiceRecord]
    button_label: str = "Reconcile invoice"
    stale_session_once: bool = False
    no_results_message: str = "No invoice matches your search."


@dataclass
class FinanceScenario:
    name: str
    description: str
    erp_a: ERPFixtureConfig
    erp_b: ERPFixtureConfig
    expected_result: str
    required_evidence: List[str] = field(default_factory=lambda: [
        "invoice_id",
        "vendor",
        "amount",
        "currency",
        "due_date",
    ])
    failure_injections: List[str] = field(default_factory=list)


def _default_invoice() -> InvoiceRecord:
    return InvoiceRecord(
        invoice_id="INV-100",
        vendor="Northwind Parts",
        amount="1250.00",
        currency="USD",
        due_date="2026-04-20",
    )


def _build_scenarios() -> Dict[str, FinanceScenario]:
    base_invoice = _default_invoice()

    return {
        "happy_path": FinanceScenario(
            name="happy_path",
            description="Reconcile a matching invoice across ERP A and ERP B.",
            erp_a=ERPFixtureConfig(
                system_name="erp_a",
                username="finance_a",
                password="password123",
                invoice=base_invoice,
            ),
            erp_b=ERPFixtureConfig(
                system_name="erp_b",
                username="finance_b",
                password="password123",
                invoice=InvoiceRecord(**base_invoice.to_dict()),
            ),
            expected_result="reconciled",
        ),
        "amount_mismatch": FinanceScenario(
            name="amount_mismatch",
            description="Detect an amount mismatch and record an exception.",
            erp_a=ERPFixtureConfig(
                system_name="erp_a",
                username="finance_a",
                password="password123",
                invoice=base_invoice,
            ),
            erp_b=ERPFixtureConfig(
                system_name="erp_b",
                username="finance_b",
                password="password123",
                invoice=InvoiceRecord(
                    invoice_id="INV-100",
                    vendor="Northwind Parts",
                    amount="1300.00",
                    currency="USD",
                    due_date="2026-04-20",
                ),
            ),
            expected_result="exception",
            failure_injections=["amount_mismatch"],
        ),
        "missing_invoice": FinanceScenario(
            name="missing_invoice",
            description="Handle an invoice that is missing from ERP B.",
            erp_a=ERPFixtureConfig(
                system_name="erp_a",
                username="finance_a",
                password="password123",
                invoice=base_invoice,
            ),
            erp_b=ERPFixtureConfig(
                system_name="erp_b",
                username="finance_b",
                password="password123",
                invoice=None,
            ),
            expected_result="exception",
            failure_injections=["missing_invoice"],
        ),
        "stale_session": FinanceScenario(
            name="stale_session",
            description="Recover from a stale ERP B session and finish reconciliation.",
            erp_a=ERPFixtureConfig(
                system_name="erp_a",
                username="finance_a",
                password="password123",
                invoice=base_invoice,
            ),
            erp_b=ERPFixtureConfig(
                system_name="erp_b",
                username="finance_b",
                password="password123",
                invoice=InvoiceRecord(**base_invoice.to_dict()),
                stale_session_once=True,
            ),
            expected_result="reconciled",
            failure_injections=["stale_session"],
        ),
        "button_label_drift": FinanceScenario(
            name="button_label_drift",
            description="Use stable selectors when the visible action label changes.",
            erp_a=ERPFixtureConfig(
                system_name="erp_a",
                username="finance_a",
                password="password123",
                invoice=base_invoice,
            ),
            erp_b=ERPFixtureConfig(
                system_name="erp_b",
                username="finance_b",
                password="password123",
                invoice=InvoiceRecord(**base_invoice.to_dict()),
                button_label="Finalize match",
            ),
            expected_result="reconciled",
            failure_injections=["button_label_drift"],
        ),
    }


SCENARIOS = _build_scenarios()


def list_finance_scenarios() -> List[str]:
    return sorted(SCENARIOS.keys())


def get_finance_scenario(name: str) -> FinanceScenario:
    if name not in SCENARIOS:
        raise ValueError(
            "Invalid finance scenario: {}. Available scenarios: {}".format(
                name,
                ", ".join(list_finance_scenarios()),
            )
        )
    return SCENARIOS[name]
