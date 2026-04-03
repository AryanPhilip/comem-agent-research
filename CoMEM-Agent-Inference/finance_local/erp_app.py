"""Lightweight local ERP fixtures for finance workflow testing."""

from __future__ import annotations

import threading
from functools import wraps
from typing import Dict, Optional

from .scenarios import ERPFixtureConfig, FinanceScenario


def create_erp_app(config: ERPFixtureConfig):
    try:
        from flask import Flask, flash, redirect, render_template_string, request, session, url_for
    except ImportError as exc:
        raise RuntimeError("Flask is required to run finance_local fixtures.") from exc

    app = Flask(__name__)
    app.secret_key = "{}-secret".format(config.system_name)
    app.config["FIXTURE_CONFIG"] = config
    app.config["STATE"] = {
        "invoice": config.invoice.to_dict() if config.invoice else None,
        "exceptions": [],
        "reconciled": False,
        "stale_triggered": False,
    }

    def login_required(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if not session.get("logged_in"):
                flash("Session expired. Please sign in again.")
                return redirect(url_for("login"))
            return view(*args, **kwargs)

        return wrapper

    @app.route("/")
    def home():
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username")
            password = request.form.get("password")
            if username == config.username and password == config.password:
                session["logged_in"] = True
                flash("Signed in to {}".format(config.system_name))
                return redirect(url_for("invoice_list"))
            flash("Invalid credentials")

        return render_template_string(
            LOGIN_TEMPLATE,
            config=config,
        )

    @app.route("/logout")
    def logout():
        session.clear()
        flash("Logged out")
        return redirect(url_for("login"))

    @app.route("/invoices")
    @login_required
    def invoice_list():
        state = app.config["STATE"]
        if config.stale_session_once and not state["stale_triggered"]:
            state["stale_triggered"] = True
            session.clear()
            flash("Session expired. Please sign in again.")
            return redirect(url_for("login"))

        query = request.args.get("q", "").strip()
        invoice = state["invoice"]
        matches = []
        if invoice and (not query or query.lower() in invoice["invoice_id"].lower()):
            matches.append(invoice)

        return render_template_string(
            LIST_TEMPLATE,
            config=config,
            query=query,
            matches=matches,
        )

    @app.route("/invoice/<invoice_id>", methods=["GET", "POST"])
    @login_required
    def invoice_detail(invoice_id):
        state = app.config["STATE"]
        invoice = state["invoice"]
        if invoice is None or invoice["invoice_id"] != invoice_id:
            flash(config.no_results_message)
            return redirect(url_for("invoice_list", q=invoice_id))

        if request.method == "POST":
            action = request.form.get("action")
            if action == "reconcile":
                state["reconciled"] = True
                invoice["status"] = "reconciled"
                flash("Invoice reconciled")
            elif action == "exception":
                state["exceptions"].append(
                    {
                        "invoice_id": invoice_id,
                        "reason": request.form.get("reason", "Mismatch detected"),
                    }
                )
                invoice["status"] = "exception"
                flash("Exception recorded")

        return render_template_string(
            DETAIL_TEMPLATE,
            config=config,
            invoice=invoice,
        )

    @app.route("/exception/<invoice_id>", methods=["GET", "POST"])
    @login_required
    def exception(invoice_id):
        if request.method == "POST":
            reason = request.form.get("reason", "Mismatch detected")
            app.config["STATE"]["exceptions"].append({"invoice_id": invoice_id, "reason": reason})
            flash("Exception recorded")
            return redirect(url_for("invoice_list", q=invoice_id))

        return render_template_string(EXCEPTION_TEMPLATE, invoice_id=invoice_id, config=config)

    @app.route("/state")
    def state():
        return {
            "invoice": app.config["STATE"]["invoice"],
            "exceptions": app.config["STATE"]["exceptions"],
            "reconciled": app.config["STATE"]["reconciled"],
        }

    return app


class _ServerThread(threading.Thread):
    daemon = True

    def __init__(self, app, host: str, port: int):
        super().__init__()
        try:
            from werkzeug.serving import make_server
        except ImportError as exc:
            raise RuntimeError("Werkzeug is required to run finance_local fixtures.") from exc
        self._server = make_server(host, port, app)
        self._context = app.app_context()
        self._context.push()

    def run(self):
        self._server.serve_forever()

    def shutdown(self):
        self._server.shutdown()
        self._context.pop()


class FinanceFixtureHarness:
    def __init__(self, scenario: FinanceScenario, host: str = "127.0.0.1", base_port: int = 5101):
        self.scenario = scenario
        self.host = host
        self.base_port = base_port
        self._servers = []
        self.base_urls: Dict[str, str] = {}

    def start(self) -> Dict[str, str]:
        configs = [self.scenario.erp_a, self.scenario.erp_b]
        for index, config in enumerate(configs):
            app = create_erp_app(config)
            port = self.base_port + index
            server = _ServerThread(app, self.host, port)
            server.start()
            self._servers.append(server)
            self.base_urls[config.system_name] = "http://{}:{}".format(self.host, port)
        return dict(self.base_urls)

    def stop(self):
        for server in reversed(self._servers):
            server.shutdown()
        self._servers = []


LOGIN_TEMPLATE = """
<!doctype html>
<html>
  <body>
    <h1 data-testid="system-name">{{ config.system_name|upper }} Login</h1>
    {% with messages = get_flashed_messages() %}
      {% for message in messages %}
        <div data-testid="flash-message">{{ message }}</div>
      {% endfor %}
    {% endwith %}
    <form method="post">
      <label>Username <input data-testid="username-input" name="username" /></label>
      <label>Password <input data-testid="password-input" type="password" name="password" /></label>
      <button data-testid="login-submit" type="submit">Sign in</button>
    </form>
  </body>
</html>
"""

LIST_TEMPLATE = """
<!doctype html>
<html>
  <body>
    <h1 data-testid="invoice-list-title">{{ config.system_name|upper }} Invoice List</h1>
    {% with messages = get_flashed_messages() %}
      {% for message in messages %}
        <div data-testid="flash-message">{{ message }}</div>
      {% endfor %}
    {% endwith %}
    <form method="get">
      <input data-testid="invoice-search-input" name="q" value="{{ query }}" />
      <button data-testid="invoice-search-submit" type="submit">Search</button>
    </form>
    {% if matches %}
      <ul data-testid="invoice-results">
      {% for invoice in matches %}
        <li>
          <a data-testid="invoice-row-link" href="{{ url_for('invoice_detail', invoice_id=invoice.invoice_id) }}">
            {{ invoice.invoice_id }} - {{ invoice.vendor }} - {{ invoice.amount }} {{ invoice.currency }}
          </a>
        </li>
      {% endfor %}
      </ul>
    {% else %}
      <div data-testid="empty-state">{{ config.no_results_message }}</div>
      <a data-testid="record-exception-link" href="{{ url_for('exception', invoice_id=query or 'UNKNOWN') }}">Record exception</a>
    {% endif %}
  </body>
</html>
"""

DETAIL_TEMPLATE = """
<!doctype html>
<html>
  <body>
    <h1 data-testid="invoice-detail-title">Invoice {{ invoice.invoice_id }}</h1>
    {% with messages = get_flashed_messages() %}
      {% for message in messages %}
        <div data-testid="flash-message">{{ message }}</div>
      {% endfor %}
    {% endwith %}
    <dl>
      <dt>Invoice ID</dt><dd data-testid="invoice-id">{{ invoice.invoice_id }}</dd>
      <dt>Vendor</dt><dd data-testid="invoice-vendor">{{ invoice.vendor }}</dd>
      <dt>Amount</dt><dd data-testid="invoice-amount">{{ invoice.amount }}</dd>
      <dt>Currency</dt><dd data-testid="invoice-currency">{{ invoice.currency }}</dd>
      <dt>Due Date</dt><dd data-testid="invoice-due-date">{{ invoice.due_date }}</dd>
      <dt>Status</dt><dd data-testid="invoice-status">{{ invoice.status }}</dd>
    </dl>
    <form method="post">
      <input type="hidden" name="action" value="reconcile" />
      <button data-testid="reconcile-action" type="submit">{{ config.button_label }}</button>
    </form>
    <form method="post">
      <input type="hidden" name="action" value="exception" />
      <input data-testid="exception-reason-input" name="reason" value="Mismatch detected" />
      <button data-testid="exception-action" type="submit">Record exception</button>
    </form>
  </body>
</html>
"""

EXCEPTION_TEMPLATE = """
<!doctype html>
<html>
  <body>
    <h1 data-testid="exception-title">Record exception for {{ invoice_id }}</h1>
    <form method="post">
      <input data-testid="exception-reason-input" name="reason" value="Mismatch detected" />
      <button data-testid="exception-submit" type="submit">Submit exception</button>
    </form>
  </body>
</html>
"""
