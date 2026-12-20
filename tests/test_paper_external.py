"""Alpaca paper contract tests. No account, DNS or market data access."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from hashlib import sha256
import json
import ssl
from uuid import UUID

import pytest

from qfe_infra.paper import external
from qfe_infra.paper.contract import Conflict, Disconnected
from qfe_infra.paper.external import PaperCheck, Reply, confirm_paper
from qfe_infra.paper.market import units
from qfe_infra.paper.settlement import Ticket


NOW = datetime(2025, 1, 6, 15, tzinfo=timezone.utc)
ACCOUNT = UUID(int=101)
ORDER = UUID(int=102)
TARGETS = ["/v2/account", "/v2/orders:by_client_order_id?client_order_id=buy-X_1"]
SECRET = "not-a-real-paper-secret"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(external, "_now", lambda: NOW)
    monkeypatch.setattr(external, "HTTPSConnection", lambda *a, **kw: pytest.fail("Network attempt"))
    for name in ("QUANT_ALPACA_PAPER_KEY_ID", "QUANT_ALPACA_PAPER_SECRET_KEY",
                 "APCA_API_BASE_URL", "ALPACA_PAPER_TRADE"):
        monkeypatch.delenv(name, raising=False)


def expected(**changes):
    fields = dict(mode="paper", expires_at=NOW+timedelta(minutes=1), account_id=ACCOUNT,
                  cash_atoms=units("1234.56789"), equity_atoms=units("1500.000000000001"),
                  ticket=Ticket(client_id="buy-X_1", symbol="X", signed=10),
                  order_id=ORDER, status="partially_filled", filled_qty=4,
                  average_atoms=units("66.123456789012"))
    return PaperCheck(**(fields | changes))


def replies(account=None, order=None):
    first = dict(id=str(ACCOUNT), currency="USD", status="ACTIVE", trading_blocked=False,
                 account_blocked=False, trade_suspended_by_user=False, cash="1234.56789",
                 equity="1500.000000000001", unused=SECRET)
    second = dict(id=str(ORDER), client_order_id="buy-X_1", type="market", side="buy",
                  order_class="simple", time_in_force="day", extended_hours=False, asset_class="us_equity",
                  symbol="X", qty="10.000", status="partially_filled", filled_qty="4",
                  filled_avg_price="66.123456789012", submitted_at="2025-01-06T14:50:00.123456789Z",
                  updated_at="2025-01-06T14:58:00Z")
    return [Reply(200, str(i+1)*32, format_datetime(NOW, usegmt=True), json.dumps(data).encode())
            for i, data in enumerate((first | (account or {}), second | (order or {})))]


def lookup(request, packets, calls):
    def fetch(target):
        calls.append(target)
        return packets[len(calls)-1]
    return confirm_paper(request, allow_paper_lookup=True, transport=fetch)


def test_offline_channel_only_confirms_exact_expectations(monkeypatch):
    monkeypatch.setattr(external, "_paper_reader", lambda: pytest.fail("Read credentials during replay"))
    calls, packets = [], replies()
    receipt = lookup(expected(), packets, calls)
    assert receipt.source == "offline" and calls == TARGETS
    assert receipt.account.request_sha256 == sha256(packets[0].request_id.encode()).hexdigest()
    assert receipt.order.response_sha256 == sha256(packets[1].body).hexdigest()
    assert receipt.order.received_at == NOW
    assert SECRET not in repr(packets)+receipt.model_dump_json()
    assert lookup(expected(), packets, []) == receipt


@pytest.mark.parametrize("status,done", [
    ("new", 0), ("accepted", 0), ("rejected", 0), ("expired", 0), ("canceled", 4), ("filled", 10)])
def test_sell_and_terminal_states(status, done):
    request = expected(ticket=Ticket(client_id="buy-X_1", symbol="X", signed=-10), status=status,
                       filled_qty=done, average_atoms=units("50.001") if done else 0)
    response = dict(side="sell", status=status, filled_qty=str(done), filled_avg_price="50.001" if done else None)
    if status in ("filled", "canceled", "expired"):
        response[status+"_at"] = "2025-01-06T14:57:01Z"
    assert lookup(request, replies(order=response), []).source == "offline"


def test_grant_configuration_and_revalidation_before_transport(monkeypatch):
    def forbidden(_):
        pytest.fail("Called without authorization")

    for grant in (False, 1, "yes", None):
        with pytest.raises(PermissionError):
            confirm_paper(expected(), allow_paper_lookup=grant, transport=forbidden)
    with pytest.raises(PermissionError, match="Expired"):
        confirm_paper(expected(expires_at=NOW), allow_paper_lookup=True, transport=forbidden)
    for changes in (dict(mode="live"), dict(base_url="https://api.alpaca.markets"),
                    dict(base_url="https://paper-api.alpaca.markets@elsewhere.invalid"),
                    dict(base_url="http://paper-api.alpaca.markets"), dict(filled_qty=True),
                    dict(status="filled"), dict(status="new"), dict(average_atoms=0),
                    dict(ticket=expected().ticket.model_copy(update={"client_id": "A&more=1"}))):
        broken = expected().model_copy(update=changes)
        with pytest.raises(ValueError):
            confirm_paper(broken, allow_paper_lookup=True, transport=forbidden)
    for name, value in (("APCA_API_BASE_URL", "https://api.alpaca.markets"), ("ALPACA_PAPER_TRADE", "false")):
        monkeypatch.setenv(name, value)
        with pytest.raises(PermissionError, match="Conflicting"):
            confirm_paper(expected(), allow_paper_lookup=True, transport=forbidden)
        monkeypatch.delenv(name)


def test_expiry_after_account_and_after_order_and_clock_rollback(monkeypatch):
    for times, requests in (([0, 0, 0, 60], 1), ([0, 0, 0, 1, 60], 2), ([0, 0, 1, 0], 1)):
        clock = iter(NOW+timedelta(seconds=t) for t in times)
        monkeypatch.setattr(external, "_now", lambda: next(clock))
        calls = []
        packets = replies()
        packets[1] = replace(packets[1], date=format_datetime(NOW+timedelta(seconds=60), usegmt=True))
        with pytest.raises(PermissionError):
            lookup(expected(), packets, calls)
        assert calls == TARGETS[:requests]


@pytest.mark.parametrize("change", [
    dict(id=str(ORDER)), dict(status="INACTIVE"), dict(account_blocked=True), dict(trading_blocked=0),
    dict(trade_suspended_by_user=True), dict(currency="EUR"), dict(cash="1234.56"), dict(equity="1500.")])
def test_account_conflict_stops_before_order(change):
    calls = []
    with pytest.raises((Conflict, Disconnected)):
        lookup(expected(), replies(account=change), calls)
    assert calls == TARGETS[:1]


@pytest.mark.parametrize("change", [
    dict(id=str(ACCOUNT)), dict(client_order_id="other"), dict(account_id=str(ORDER)), dict(side="sell"),
    dict(symbol="Y"), dict(qty="10.1"), dict(filled_qty="3"), dict(filled_avg_price="66.123456789011"),
    dict(status="filled"), dict(asset_class="crypto"), dict(extended_hours=True), dict(time_in_force="gtc"),
    dict(type="limit"), dict(order_class="bracket"), dict(replaced_by=str(ORDER)), dict(notional="5"),
    dict(filled_at="2025-01-06T14:59:00Z"), dict(updated_at="2025-01-06T15:10:00Z"),
    dict(updated_at="2025-01-06T14:50:00.123456788Z"), dict(failed_at="2025-01-06T14:55:00Z")])
def test_client_key_cannot_confirm_distinct_economics_or_order(change):
    calls = []
    with pytest.raises(Conflict):
        lookup(expected(), replies(order=change), calls)
    assert calls == TARGETS


def test_uncertain_or_ambiguous_replies_never_trigger_retries():
    malformed = [dict(status=code) for code in (301, 307, 401, 404, 429, 503)]
    malformed.extend([dict(request_id=""), dict(date="Mon, 06 Jan 2025 14:30:00 GMT"),
                      dict(body=b'{"status":"new","status":"filled"}'), dict(body=b'{"x":NaN}'),
                      dict(body=b" "*65537), dict(body=b"{}"), dict(body=b"\xff")])
    for change in malformed:
        packets, calls = replies(), []
        packets[1] = replace(packets[1], **change)
        with pytest.raises(Disconnected, match="Do not resubmit"):
            lookup(expected(), packets, calls)
        assert calls == TARGETS
    for field, value in (("qty", True), ("filled_qty", 4), ("filled_avg_price", "66.1234567890121")):
        with pytest.raises(Disconnected):
            lookup(expected(), replies(order={field: value}), [])
    first, second = replies()
    with pytest.raises(Conflict, match="Reused"):
        lookup(expected(), [first, replace(second, request_id=first.request_id)], [])


def test_network_failure_does_not_disclose_exception_or_persist_secrets(monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("APCA_API_KEY_ID", "generic-key")
    monkeypatch.setenv("APCA_API_SECRET_KEY", SECRET)
    with pytest.raises(PermissionError, match="Dedicated"):
        confirm_paper(expected(), allow_paper_lookup=True)
    monkeypatch.setenv("QUANT_ALPACA_PAPER_KEY_ID", "test-key")
    monkeypatch.setenv("QUANT_ALPACA_PAPER_SECRET_KEY", SECRET)
    calls = []

    class SocketStub:
        def __init__(self, host, *, context, timeout):
            assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
            calls.append((host, timeout))

        def set_debuglevel(self, level):
            assert level == 0

        def request(self, method, target, *, headers):
            calls.append((method, target))
            assert headers["APCA-API-KEY-ID"] == "test-key"
            assert headers["APCA-API-SECRET-KEY"] == SECRET
            raise OSError(SECRET)

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(external, "HTTPSConnection", SocketStub)
    with pytest.raises(Disconnected) as exc:
        confirm_paper(expected(), allow_paper_lookup=True)
    assert calls == [("paper-api.alpaca.markets", 5.), ("GET", "/v2/account"), "closed"]
    assert exc.value.__context__ is None and SECRET not in str(exc.value)
    assert not list(tmp_path.iterdir()) and capsys.readouterr() == ("", "")


def test_pinned_tls_reader_rejects_redirects_and_partial_bodies(monkeypatch):
    monkeypatch.setenv("QUANT_ALPACA_PAPER_KEY_ID", "test-key")
    monkeypatch.setenv("QUANT_ALPACA_PAPER_SECRET_KEY", SECRET)
    packets = replies()
    calls = []

    class SocketStub:
        def __init__(self, host, **kw):
            self.packet = packets[len(calls)]
            self.length = len(self.packet.body)
            self.status = self.packet.status

        def set_debuglevel(self, level):
            pass

        def request(self, method, target, **kw):
            calls.append((method, target))

        def getresponse(self):
            return self

        def read(self, size):
            return self.packet.body[:size]

        def getheader(self, name):
            return {"Date": self.packet.date, "X-Request-ID": self.packet.request_id,
                    "Location": "https://api.alpaca.markets"}[name]

        def close(self):
            pass

    monkeypatch.setattr(external, "HTTPSConnection", SocketStub)
    packets[1] = replace(packets[1], status=302)
    with pytest.raises(Disconnected):
        confirm_paper(expected(), allow_paper_lookup=True)
    assert calls == [("GET", path) for path in TARGETS]
    calls.clear()
    packets[1] = replace(packets[1], status=200)
    monkeypatch.setattr(SocketStub, "read", lambda self, size: self.packet.body+b" ")
    with pytest.raises(Disconnected):
        confirm_paper(expected(), allow_paper_lookup=True)
    assert calls == [("GET", "/v2/account")]
