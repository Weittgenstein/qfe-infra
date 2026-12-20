"""Phase 28. Read-only corroboration of one existing Alpaca paper order and account."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from email.utils import format_datetime, parsedate_to_datetime
from hashlib import sha256
from http.client import HTTPSConnection
import json
import os
import re
import ssl
from typing import Callable, Literal
from urllib.parse import urlencode
from uuid import UUID

from pandas import Timestamp
from pydantic import AwareDatetime, ConfigDict, Field, model_validator

from ..experiments.archive import digest
from ..lab.contract import Digest
from .contract import Conflict, Disconnected, Message, Quantity
from .feed import _unique
from .market import USD, units
from .settlement import Ticket

_HOST = "paper-api.alpaca.markets"
PAPER_URL = "https://" + _HOST
_LIMIT = 64*1024
_SKEW = timedelta(seconds=5)


class PaperCheck(Message):
    """Host-supplied expectations, independent of the two responses. All money in USD atoms."""
    model_config = ConfigDict(hide_input_in_errors=True)
    mode: Literal["paper"]
    base_url: Literal["https://paper-api.alpaca.markets"] = PAPER_URL
    expires_at: AwareDatetime
    account_id: UUID
    cash_atoms: int = Field(ge=0)
    equity_atoms: int = Field(ge=0)
    ticket: Ticket
    order_id: UUID
    status: Literal["accepted", "new", "partially_filled", "filled", "canceled", "expired", "rejected"]
    filled_qty: Quantity
    average_atoms: int = Field(ge=0)

    @model_validator(mode="after")
    def consistent(self):
        size, done = abs(self.ticket.signed), self.filled_qty
        if (not self.account_id.int or not self.order_id.int or done > size
                or bool(done) != bool(self.average_atoms)
                or (self.status == "filled") != (done == size)
                or self.status == "partially_filled" and not done
                or self.status in ("accepted", "new", "rejected") and done):
            raise ValueError("Inconsistent expected paper order")
        return self


@dataclass(frozen=True)
class Reply:
    """The entire injection boundary. An offline reader receives only a relative GET target."""
    status: int
    request_id: str = field(repr=False)
    date: str
    body: bytes = field(repr=False)


class Evidence(Message):
    received_at: AwareDatetime
    request_sha256: Digest
    response_sha256: Digest


class Confirmation(Message):
    source: Literal["offline", "paper_https"]
    expected_sha256: Digest
    account: Evidence
    order: Evidence


def _now():
    return datetime.now(timezone.utc)


def _paper_reader():
    # Use one credential pair across both reads. No generic or live credential fallback.
    key = os.environ.get("QUANT_ALPACA_PAPER_KEY_ID", "")
    secret = os.environ.get("QUANT_ALPACA_PAPER_SECRET_KEY", "")
    if not all(re.fullmatch(r"[!-~]{1,256}", s) for s in (key, secret)):
        raise PermissionError("Dedicated paper credentials required")

    def get(target):
        # Direct TLS, no proxy or redirect handler. Avoid TLS key logging via environment.
        if target != "/v2/account" and not re.fullmatch(
                r"/v2/orders:by_client_order_id\?client_order_id=[a-zA-Z0-9_-]{1,64}", target):
            raise PermissionError("Invalid paper lookup path")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.load_default_certs()
        connection = HTTPSConnection(_HOST, timeout=5., context=context)
        connection.set_debuglevel(0)
        try:
            connection.request("GET", target, headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
                                                       "Accept": "application/json", "Cache-Control": "no-cache"})
            response = connection.getresponse()
            if response.status != 200:
                raise ValueError
            length = response.length
            body = response.read(_LIMIT+1)
            if length is not None and length != len(body):
                raise ValueError
            return Reply(response.status, response.getheader("X-Request-ID"), response.getheader("Date"), body)
        finally:
            connection.close()

    return get


def _amount(value):
    if type(value) is not str or not re.fullmatch(r"[0-9]{1,20}(?:\.[0-9]{1,20})?", value):
        raise ValueError
    return units(value)


def _account(row, expected, _received):
    return (row["id"] == str(expected.account_id) and row["currency"] == "USD"
            and row["status"] == "ACTIVE" and row["account_blocked"] is False
            and row["trading_blocked"] is False and row["trade_suspended_by_user"] is False
            and _amount(row["cash"]) == expected.cash_atoms and _amount(row["equity"]) == expected.equity_atoms)


def _stamp(value):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                        r"(?:\.[0-9]{1,9})?(?:Z|[+-][0-9]{2}:[0-9]{2})", value):
        raise ValueError
    return Timestamp(value)


def _order(row, expected, received):
    ticket = expected.ticket
    submitted, updated = _stamp(row["submitted_at"]), _stamp(row["updated_at"])
    average = row["filled_avg_price"]
    terminal = (("filled", "filled_at"), ("canceled", "canceled_at"), ("expired", "expired_at"))
    for status, key in terminal:
        if expected.status == status:
            if not submitted <= _stamp(row[key]) <= updated:
                return False
        elif row.get(key) is not None:
            return False
    if row.get("failed_at") is not None and (
            expected.status != "rejected" or not submitted <= _stamp(row["failed_at"]) <= updated):
        return False
    return (row["id"] == str(expected.order_id) and row["client_order_id"] == ticket.client_id
            and row.get("account_id", str(expected.account_id)) == str(expected.account_id)
            and submitted <= updated <= received+_SKEW
            and row["asset_class"] == "us_equity" and row["symbol"] == ticket.symbol
            and row["type"] == row.get("order_type", "market") == "market"
            and row["order_class"] in ("", "simple") and row["time_in_force"] == "day"
            and row["extended_hours"] is False and row["side"] == ("buy" if ticket.signed > 0 else "sell")
            and all(row.get(k) is None for k in ("legs", "replaces", "replaced_by", "replaced_at", "group_id",
                                                 "notional", "stop_price", "limit_price"))
            and _amount(row["qty"]) == abs(ticket.signed)*USD and row["status"] == expected.status
            and _amount(row["filled_qty"]) == expected.filled_qty*USD
            and (0 if average is None else _amount(average)) == expected.average_atoms)


def _invalid(_):
    raise ValueError


def _read(get, target, expected, matches, previous):
    start = _now()
    if not previous <= start < expected.expires_at:
        raise PermissionError("Expired paper lookup or regressing clock")
    try:
        reply = get(target)
        received = _now()
        server_time = parsedate_to_datetime(reply.date)
        if (type(reply) is not Reply or type(reply.status) is not int or reply.status != 200
                or type(reply.body) is not bytes or len(reply.body) > _LIMIT
                or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", reply.request_id)
                or format_datetime(server_time, usegmt=True) != reply.date
                or abs(server_time-received) > _SKEW):
            raise ValueError
        row = json.loads(reply.body.decode("utf-8"), object_pairs_hook=_unique,
                         parse_constant=_invalid, parse_float=Decimal)
        match = matches(row, expected, received)
    except Exception:
        # No exception chain, broker message, response body, headers or credential values.
        pass
    else:
        if not start <= received < expected.expires_at:
            raise PermissionError("Expired paper lookup or regressing clock")
        if not match:
            raise Conflict("External paper confirmation mismatch")
        return Evidence(received_at=received, request_sha256=sha256(reply.request_id.encode()).hexdigest(),
                        response_sha256=sha256(reply.body).hexdigest())
    raise Disconnected("No valid paper confirmation. Do not resubmit.")


def confirm_paper(expected: PaperCheck, *, allow_paper_lookup=False,
                  transport: Callable[[str], Reply] | None = None) -> Confirmation:
    """Read an account and one known client order. No send, cancel, retry or local mutation."""
    if allow_paper_lookup is not True:
        raise PermissionError("Explicit paper lookup authorization required")
    expected = PaperCheck.model_validate(expected)
    start = _now()
    if start >= expected.expires_at:
        raise PermissionError("Expired paper lookup")
    if (os.environ.get("APCA_API_BASE_URL", PAPER_URL) != PAPER_URL
            or os.environ.get("ALPACA_PAPER_TRADE", "true").lower() != "true"):
        raise PermissionError("Conflicting paper configuration")
    get = _paper_reader() if transport is None else transport
    account = _read(get, "/v2/account", expected, _account, start)
    query = urlencode({"client_order_id": expected.ticket.client_id})
    order = _read(get, "/v2/orders:by_client_order_id?"+query, expected, _order, account.received_at)
    if account.request_sha256 == order.request_sha256:
        raise Conflict("Reused paper request ID")
    return Confirmation(source="paper_https" if transport is None else "offline",
                        expected_sha256=digest(expected.model_dump(mode="json")), account=account, order=order)
