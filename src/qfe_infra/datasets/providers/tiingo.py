"""Tiingo EOD adapter. No live API calls occur at import time."""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from decimal import Decimal
import json
import math
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, HTTPRedirectHandler, build_opener

from ..._version import __version__
from ..models import DailyBar, identifier, session_date, validate_bars

BASE_URL = "https://api.tiingo.com/tiingo/daily/"
MAX_BYTES = 20 * 1024 * 1024
EXCHANGES = {"NASDAQ": "XNAS", "NYSE": "XNYS", "NYSE ARCA": "ARCX",
             "NYSE MKT": "XASE", "NYSE AMERICAN": "XASE", "AMEX": "XASE"}


class TiingoError(RuntimeError):
    """Safe, fixed messages only; never include a response body or token."""


class StopBatch(TiingoError):
    """Account-wide failures and local request limits stop the entire run."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def decode(raw):
    def invalid_constant(value):
        raise ValueError("Nonfinite JSON constant")
    try:
        return json.loads(raw, parse_float=Decimal, parse_constant=invalid_constant)
    except (ValueError, UnicodeError):
        raise TiingoError("Invalid JSON response from Tiingo") from None


def trading_date(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}(?:T00:00:00(?:\.0+)?(?:Z|\+00:00))?", value
    ):
        raise TiingoError("Unexpected EOD date format; refusing timezone guessing")
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        raise TiingoError("Invalid EOD session date") from None


def normalize(metadata_raw, prices_raw, *, ticker, start, end):
    metadata, prices = decode(metadata_raw), decode(prices_raw)
    if not isinstance(metadata, dict) or str(metadata.get("ticker", "")).upper() != ticker:
        raise TiingoError("Metadata ticker mismatch")
    exchange = EXCHANGES.get(metadata.get("exchangeCode"))
    if exchange is None:
        raise TiingoError("Unsupported exchange; review metadata mapping before importing")
    if not isinstance(prices, list) or not prices:
        raise TiingoError("No daily price rows returned")
    bars, actions = [], []
    for row in prices:
        if not isinstance(row, dict):
            raise TiingoError("Invalid price record")
        try:
            day = trading_date(row["date"])
            if not start <= day <= end:
                raise TiingoError("Response includes dates outside the requested interval")
            dividend, split = row["divCash"], row["splitFactor"]
            if (isinstance(dividend, bool) or isinstance(split, bool)
                    or not isinstance(dividend, (int, Decimal))
                    or not isinstance(split, (int, Decimal))):
                raise TiingoError("Invalid corporate-action fields")
            dividend, split = Decimal(dividend), Decimal(split)
            if not dividend.is_finite() or dividend < 0 or not split.is_finite() or split <= 0:
                raise TiingoError("Invalid corporate-action values")
            if dividend != 0 or split != 1:
                actions.append({"date": day.isoformat(), "divCash": str(dividend),
                                "splitFactor": str(split)})
            bars.append(DailyBar(day, row["open"], row["high"], row["low"],
                                 row["close"], row["volume"], dividend, split))
        except (KeyError, ValueError, TypeError, ArithmeticError):
            raise TiingoError("Invalid or missing OHLCV/corporate-action fields") from None
    try:
        bars = validate_bars(bars)
    except ValueError:
        raise TiingoError("Duplicate or invalid daily bars") from None
    return exchange, bars, actions


@dataclass
class TiingoClient:
    token: str = field(repr=False)
    timeout: float = 20
    attempts: int = 3
    _opener: object = field(default=None, repr=False)
    _sleep: object = field(default=time.sleep, repr=False)
    min_interval: float = 0
    max_requests: int | None = None
    requests_sent: int = field(default=0, init=False)
    _last_request: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if not self.token or not re.fullmatch(r"[A-Za-z0-9_-]+", self.token):
            raise TiingoError("Invalid Tiingo token format")
        if not 1 <= self.attempts <= 3 or not 0 < self.timeout <= 60:
            raise ValueError("Invalid request timeout or retry count")
        if not math.isfinite(self.min_interval) or self.min_interval < 0:
            raise ValueError("Request interval must be finite and nonnegative")
        if self.max_requests is not None and self.max_requests < 1:
            raise ValueError("Request budget must be positive")
        if self._opener is None:
            self._opener = build_opener(NoRedirect())

    def _before_request(self):
        if self.max_requests is not None and self.requests_sent >= self.max_requests:
            raise StopBatch("Local request budget exhausted")
        if self._last_request is not None and self.min_interval:
            wait = self._last_request + self.min_interval - time.monotonic()
            if wait > 0:
                self._sleep(wait)
        self._last_request = time.monotonic()
        self.requests_sent += 1

    def fetch(self, ticker, *, start=None, end=None):
        identifier(ticker)
        if (start is None) != (end is None):
            raise ValueError("Start and end must be supplied together")
        path = ticker
        if start is not None:
            session_date(start)
            session_date(end)
            if start > end:
                raise ValueError("Start must not exceed end")
            path += "/prices?" + urlencode({
                "startDate": start.isoformat(), "endDate": end.isoformat(),
                "resampleFreq": "daily", "format": "json",
            })
        request = Request(BASE_URL + path, headers={
            "Authorization": "Token " + self.token, "Accept": "application/json",
            "User-Agent": f"qfe-infra/{__version__}",
        })
        for attempt in range(self.attempts):
            self._before_request()
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    raw = response.read(MAX_BYTES + 1)
                    if len(raw) > MAX_BYTES:
                        raise TiingoError("Tiingo response exceeds the configured size limit")
                    # Do not archive a response that echoes the credential.
                    if self.token.encode() in raw:
                        raise TiingoError("Response unexpectedly contains authentication material")
                    return raw
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status == 429:
                    raise StopBatch("Tiingo rate limit reached; stop and retry after quota resets") from None
                if status in (401, 403):
                    raise StopBatch("Tiingo authentication or subscription permission denied") from None
                if status < 500 or attempt + 1 == self.attempts:
                    raise TiingoError(f"Tiingo HTTP request failed (status {status})") from None
            except (URLError, TimeoutError, ConnectionError, OSError):
                if attempt + 1 == self.attempts:
                    raise TiingoError("Tiingo connection failed after bounded retries") from None
            self._sleep(2 ** attempt)
        raise TiingoError("Tiingo request failed")
