"""Finance workflow runtime with model selection and deterministic fallbacks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agent.controller import StepVerifier, build_structured_page_state

from .audit import AuditBundleWriter
from .evaluator import evaluate_finance_run
from .manifests import WorkflowManifest
from .providers import FinanceProviderDecision
from .scenarios import FinanceScenario


CANONICAL_WORKFLOW = [
    "login",
    "open_invoice_list",
    "search_invoice",
    "open_invoice_detail",
    "extract_invoice_fields",
    "switch_system",
    "login",
    "open_invoice_list",
    "search_invoice",
    "open_invoice_detail",
    "extract_invoice_fields",
    "compare_invoice",
]


@dataclass
class FinanceRuntimeState:
    current_system: str = "erp_a"
    source_fields: Dict[str, str] = field(default_factory=dict)
    target_fields: Dict[str, str] = field(default_factory=dict)
    final_status: str = "pending"
    comparison_result: str = "unknown"
    fallback_count: int = 0
    action_history: List[str] = field(default_factory=list)
    last_page_text: str = ""


class FinanceWorkflowRuntime:
    def __init__(
        self,
        page: Any,
        scenario: FinanceScenario,
        base_urls: Dict[str, str],
        provider: Any,
        audit: AuditBundleWriter,
        manifest: Optional[WorkflowManifest] = None,
    ):
        self.page = page
        self.scenario = scenario
        self.base_urls = base_urls
        self.provider = provider
        self.audit = audit
        self.manifest = manifest
        self.verifier = StepVerifier()
        self.state = FinanceRuntimeState()

    def run(self) -> Dict[str, Any]:
        workflow = self._workflow_steps()
        for expected_primitive in workflow:
            if expected_primitive == "switch_system":
                self._execute_switch_system()
                continue

            decision = self._choose_primitive(expected_primitive)
            primitive = decision.workflow_primitive
            used_fallback = primitive != expected_primitive
            if primitive not in self._allowed_primitives(expected_primitive):
                primitive = expected_primitive
                used_fallback = True
            if used_fallback:
                self.state.fallback_count += 1

            result = self._execute_primitive(primitive, expected_primitive, decision, used_fallback)
            if result == "missing_record":
                self.state.final_status = "exception"
                self._execute_primitive(
                    "record_exception",
                    "record_exception",
                    FinanceProviderDecision(
                        workflow_primitive="record_exception",
                        reasoning="Invoice missing in target system.",
                        source="fallback",
                    ),
                    True,
                    reason="Invoice missing in target system",
                )
                break
            if result == "session_timeout":
                self.state.fallback_count += 1
                retry_decision = FinanceProviderDecision(
                    workflow_primitive="login",
                    reasoning="Recover from session timeout with deterministic fallback.",
                    source="fallback",
                )
                self._execute_primitive("login", "login", retry_decision, True)
                self._execute_primitive("open_invoice_list", "open_invoice_list", retry_decision, True)
                self._execute_primitive("search_invoice", "search_invoice", retry_decision, True)
                continue
            if primitive == "compare_invoice":
                if self.state.comparison_result == "match":
                    self._execute_primitive(
                        "submit_reconciliation",
                        "submit_reconciliation",
                        FinanceProviderDecision(
                            workflow_primitive="submit_reconciliation",
                            reasoning="Invoices match, finalize reconciliation.",
                            source="runtime",
                        ),
                        False,
                    )
                    self.state.final_status = "reconciled"
                else:
                    self._execute_primitive(
                        "record_exception",
                        "record_exception",
                        FinanceProviderDecision(
                            workflow_primitive="record_exception",
                            reasoning="Invoice fields do not match.",
                            source="runtime",
                        ),
                        False,
                        reason="Invoice fields do not match",
                    )
                    self.state.final_status = "exception"
                break

        if self.state.final_status == "pending":
            self.state.final_status = "exception"

        evaluation = evaluate_finance_run(
            scenario=self.scenario,
            extracted_source=self.state.source_fields,
            extracted_target=self.state.target_fields,
            final_status=self.state.final_status,
        )
        report = {
            "scenario": self.scenario.name,
            "source_fields": self.state.source_fields,
            "target_fields": self.state.target_fields,
            "comparison_result": self.state.comparison_result,
            "final_status": self.state.final_status,
            "deterministic_fallbacks": self.state.fallback_count,
        }
        report.update(evaluation)
        self.audit.write_report(report)
        return report

    def _workflow_steps(self) -> List[str]:
        if self.manifest and self.manifest.review_status == "approved":
            manifest_steps = [step.candidate_action for step in self.manifest.steps if step.candidate_action]
            filtered_steps = [step for step in manifest_steps if step in CANONICAL_WORKFLOW]
            if filtered_steps:
                return filtered_steps
        return list(CANONICAL_WORKFLOW)

    def _allowed_primitives(self, expected_primitive: str) -> List[str]:
        allowed = [expected_primitive]
        if expected_primitive == "open_invoice_detail":
            allowed.append("record_exception")
        if expected_primitive in {"open_invoice_list", "search_invoice"}:
            allowed.append("login")
        return allowed

    def _choose_primitive(self, expected_primitive: str) -> FinanceProviderDecision:
        context = {
            "task_description": self.scenario.description,
            "expected_primitive": expected_primitive,
            "allowed_primitives": self._allowed_primitives(expected_primitive),
            "current_system": self.state.current_system,
            "page_summary": self.state.last_page_text,
            "failure_state": "",
        }
        return self.provider.decide_next_primitive(context)

    def _execute_primitive(
        self,
        primitive: str,
        expected_primitive: str,
        decision: FinanceProviderDecision,
        used_fallback: bool,
        **kwargs: Any
    ) -> str:
        executor = getattr(self, "_execute_{}".format(primitive))
        status = executor(**kwargs)
        self.state.action_history.append(primitive)
        self.state.last_page_text = self.page.locator("body").inner_text()
        screenshot_path = self.audit.capture_screenshot(self.page, primitive)
        verification = self.verifier.verify(
            intent=self.scenario.description,
            state=build_structured_page_state(
                current_url=self.page.url,
                action_history=self.state.action_history,
                current_subgoal=expected_primitive,
                failure_state="",
            ),
            action_history=self.state.action_history,
            response_history=[decision.reasoning],
            site=self.current_base_url,
            workflow_domain="finance",
            page_text=self.state.last_page_text,
        )
        self.audit.log_action(
            {
                "workflow_primitive": primitive,
                "expected_primitive": expected_primitive,
                "page_url": self.page.url,
                "status": status if status else "success",
                "provider_source": decision.source,
                "provider_reasoning": decision.reasoning,
                "used_deterministic_fallback": used_fallback,
                "screenshot_path": screenshot_path,
                "error_category": verification.failure_state or "",
            }
        )
        return verification.failure_state or status

    @property
    def current_base_url(self) -> str:
        return self.base_urls[self.state.current_system]

    def _execute_switch_system(self):
        self.state.current_system = "erp_b" if self.state.current_system == "erp_a" else "erp_a"
        self.page.goto(self.current_base_url + "/login")
        screenshot_path = self.audit.capture_screenshot(self.page, "switch-system")
        self.audit.log_action(
            {
                "workflow_primitive": "switch_system",
                "expected_primitive": "switch_system",
                "page_url": self.page.url,
                "status": "success",
                "provider_source": "runtime",
                "provider_reasoning": "Switched active ERP system.",
                "used_deterministic_fallback": False,
                "screenshot_path": screenshot_path,
                "error_category": "",
            }
        )

    def _invoice_id(self) -> str:
        return self.scenario.erp_a.invoice.invoice_id

    def _execute_login(self) -> str:
        config = self.scenario.erp_a if self.state.current_system == "erp_a" else self.scenario.erp_b
        self.page.goto(self.current_base_url + "/login")
        self.page.locator("[data-testid='username-input']").fill(config.username)
        self.page.locator("[data-testid='password-input']").fill(config.password)
        self.page.locator("[data-testid='login-submit']").click()
        return "success"

    def _execute_open_invoice_list(self) -> str:
        self.page.goto(self.current_base_url + "/invoices")
        return "success"

    def _execute_search_invoice(self) -> str:
        self.page.locator("[data-testid='invoice-search-input']").fill(self._invoice_id())
        self.page.locator("[data-testid='invoice-search-submit']").click()
        return "success"

    def _execute_open_invoice_detail(self) -> str:
        if self.page.locator("[data-testid='invoice-row-link']").count() == 0:
            return "missing_record"
        self.page.locator("[data-testid='invoice-row-link']").first.click()
        return "success"

    def _execute_extract_invoice_fields(self) -> str:
        fields = {
            "invoice_id": self.page.locator("[data-testid='invoice-id']").inner_text(),
            "vendor": self.page.locator("[data-testid='invoice-vendor']").inner_text(),
            "amount": self.page.locator("[data-testid='invoice-amount']").inner_text(),
            "currency": self.page.locator("[data-testid='invoice-currency']").inner_text(),
            "due_date": self.page.locator("[data-testid='invoice-due-date']").inner_text(),
            "status": self.page.locator("[data-testid='invoice-status']").inner_text(),
        }
        if self.state.current_system == "erp_a":
            self.state.source_fields = fields
        else:
            self.state.target_fields = fields
        return "success"

    def _execute_compare_invoice(self) -> str:
        source = self.state.source_fields
        target = self.state.target_fields
        comparable_fields = ["invoice_id", "vendor", "amount", "currency", "due_date"]
        if all(source.get(field_name) == target.get(field_name) for field_name in comparable_fields):
            self.state.comparison_result = "match"
        else:
            self.state.comparison_result = "mismatch"
        return "success"

    def _execute_submit_reconciliation(self) -> str:
        self.page.locator("[data-testid='reconcile-action']").click()
        return "success"

    def _execute_record_exception(self, reason: str = "Mismatch detected") -> str:
        if "/exception/" not in self.page.url:
            self.page.goto("{}/exception/{}".format(self.current_base_url, self._invoice_id()))
        self.page.locator("[data-testid='exception-reason-input']").fill(reason)
        submit_locator = "[data-testid='exception-submit']"
        if self.page.locator(submit_locator).count() == 0:
            submit_locator = "[data-testid='exception-action']"
        self.page.locator(submit_locator).click()
        return "success"
