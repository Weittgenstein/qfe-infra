"""Replay the information available to a strategy before inspecting a candidate fill."""
from dataclasses import dataclass
from numbers import Integral
import re

import pandas as pd

from .datasets.models import instant
from .integration import ExecutionClock, Information, Observation
from .numeric import finite_real


@dataclass(frozen=True)
class Fill:
    """One signed match. Supply an order-specific receipt or a simulation assumption."""

    order_id: str
    quantity: int
    price: Observation
    receipt_id: str | None = None
    assumption: str | None = None


@dataclass(frozen=True)
class OrderAudit:
    """A clock check, not trading permission or proof of a venue event."""

    instrument: str
    order_id: str
    clock: ExecutionClock
    signal_at: pd.Timestamp
    fit_at: pd.Timestamp | None
    submitted: int
    lot_size: int
    labels: tuple[Observation, ...]
    signal_inputs: tuple[Observation, ...]
    sizing_inputs: tuple[Observation, ...]
    tradable: Observation | None
    sellable: Observation | None
    status: str
    fill: Fill | None
    benchmark: Observation | None
    gross_shortfall: float | None


def _integer(n):
    if isinstance(n, bool) or not isinstance(n, Integral):
        raise ValueError("Expected an integer number of shares")
    return int(n)


def _inputs(rows, at):
    """Check vintage conflicts and local availability, preserving the rule's argument order."""
    if not all(isinstance(row, Observation) for row in rows):
        raise ValueError("Expected dated decision inputs")
    Information(at, rows)
    if any(row.value is None for row in rows):
        raise ValueError("Withdrawn decision input")
    return rows


def _price(mark, instrument):
    if mark.entity != instrument or mark.spec.kind != "price" or mark.read(mark.spec) <= 0:
        raise ValueError("Expected a positive price for the same instrument")
    if not re.fullmatch(r"[A-Z]{3}/share", mark.spec.unit):
        raise ValueError("Express benchmark and execution prices in currency per share")
    if mark.role != "observable" or mark.spec.measure != "observed":
        raise ValueError("Use observed marks for execution and comparison")
    return mark.value


def _execution(clock, instrument, order_id, submitted, fill, benchmark):
    if benchmark is not None:
        if benchmark.known_at > clock.decision_at:
            raise ValueError("Late comparison price")
        _price(benchmark, instrument)
    if fill is None:
        return "unidentified", None
    q = _integer(fill.quantity)
    if fill.order_id != order_id or q * submitted <= 0 or abs(q) > abs(submitted):
        raise ValueError("Match outside the submitted order")
    if (fill.receipt_id is None) == (fill.assumption is None):
        raise ValueError("Choose a receipt or a conditional scenario")
    evidence = fill.receipt_id if fill.assumption is None else fill.assumption
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Missing execution evidence")
    if fill.price.period_end != clock.executed_at or fill.price.known_at != clock.received_at:
        raise ValueError("Price and receipt must match the execution clock")
    price = _price(fill.price, instrument)
    shortfall = None
    if benchmark is not None:
        # Signed shares times price per share. A sale below its benchmark costs money too.
        value = q * (price - benchmark.read(fill.price.spec))
        shortfall = finite_real(value, "shortfall")
    status = "reported" if fill.receipt_id is not None else "conditional"
    return status, shortfall


def audit_order(clock: ExecutionClock, *, instrument, order_id, signal_at, signal_inputs,
                sizing_inputs, rule, submitted, fit_at=None, labels=(), lot_size=1,
                tradable=None, sellable=None, fill=None, benchmark=None):
    """Recompute signed shares from declared inputs and reconcile one stock match.

    The sizing rule receives only the signal and sizing tuples. Bind any training
    labels to the earlier model fit. State optional trading constraints as dated
    observations in flags (0/1) or shares. Omitted constraints remain unaudited.
    Supply a candidate clock even when aggregate data leave the fill unidentified.
    """
    if not isinstance(clock, ExecutionClock):
        raise ValueError("Expected an execution clock")
    if not all(isinstance(x, str) and x.strip() for x in (instrument, order_id)):
        raise ValueError("Name the instrument and order")
    signal_at = instant(signal_at)
    if signal_at > clock.decision_at or clock.submitted_at >= clock.executed_at:
        raise ValueError("Need a signal by sizing and submission strictly before execution")
    labels = tuple(labels)
    if bool(labels) != (fit_at is not None):
        raise ValueError("Supply training labels together with their fit time")
    if fit_at is not None:
        fit_at = instant(fit_at)
        if fit_at > signal_at:
            raise ValueError("The fit must precede or coincide with the signal")
        _inputs(labels, fit_at)
        if any(row.role != "observable" or row.spec.measure != "observed" for row in labels):
            raise ValueError("Training labels must be observed outcomes")
    signal = _inputs(tuple(signal_inputs), signal_at)
    sizing = _inputs(tuple(sizing_inputs), clock.decision_at)
    if not signal:
        raise ValueError("Supply the observed signal inputs or dated assumptions")
    submitted, lot_size = _integer(submitted), _integer(lot_size)
    if lot_size < 1 or not submitted or submitted % lot_size:
        raise ValueError("Expected a nonzero number of whole lots")
    if submitted != _integer(rule(signal, sizing)):
        raise ValueError("Submitted quantity disagrees with the pretrade rule")

    limits = tuple(x for x in (tradable, sellable) if x is not None)
    for row in _inputs(limits, clock.decision_at):
        if row.entity != instrument or row.role != "observable" or row.spec.measure != "observed":
            raise ValueError("Trading restrictions must be observed for this instrument")
    if tradable is not None and (tradable.spec.unit != "flag" or tradable.value != 1):
        raise ValueError("Instrument unavailable for trading")
    if sellable is not None and (sellable.spec.unit != "shares" or sellable.spec.kind != "stock"
                                 or sellable.value < max(0, -submitted)):
        raise ValueError("Sale exceeds available shares")

    status, shortfall = _execution(clock, instrument, order_id, submitted, fill, benchmark)
    # One release cannot have different values in the signal and cost audit.
    # Repeating it in several roles is legitimate. A true revision has its own date.
    shared = {}
    comparison = (benchmark,) if benchmark is not None else ()
    for row in labels + signal + sizing + limits + comparison:
        if shared.setdefault((row.key, row.published_at), row) != row:
            raise ValueError("Conflicting versions of one release across order inputs")
    Information(clock.decision_at, tuple(shared.values()))
    return OrderAudit(instrument, order_id, clock, signal_at, fit_at, submitted, lot_size,
                      labels, signal, sizing, tradable, sellable, status, fill, benchmark, shortfall)
