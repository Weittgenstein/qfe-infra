"""Shared immutable paper messages. Money is in USD cents, positions in whole shares."""
from datetime import date, datetime, timezone
from typing import Annotated, Literal, Protocol

from pydantic import AwareDatetime, ConfigDict, Field, field_validator, model_validator

from ..datasets.models import identifier
from ..lab.contract import Positive, Strict, Token

Symbol = Annotated[str, Field(max_length=32)]
Cents = Annotated[int, Field(gt=0, le=10**10)]
Quantity = Annotated[int, Field(ge=0, le=10**8)]
Signed = Annotated[int, Field(ge=-10**8, le=10**8)]
AccountId = Token


class Conflict(ValueError):
    """A message conflicts with durable state or the protocol."""


class Disconnected(ConnectionError):
    """An unacknowledged mutation may already have committed."""


class Message(Strict):
    model_config = ConfigDict(revalidate_instances="always")


def _symbols(pairs):
    symbols = tuple(identifier(key) for key, _ in pairs)
    if tuple(sorted(set(symbols))) != symbols:
        raise ValueError("Expected distinct symbols in ascending order")
    return symbols


class Frame(Message):
    seq: Positive
    kind: Literal["open", "close"]
    at: AwareDatetime
    prices: tuple[tuple[Symbol, Cents], ...] = Field(min_length=1, max_length=256)
    capacity: tuple[tuple[Symbol, Quantity], ...] = ()

    @field_validator("at")
    @classmethod
    def utc(cls, stamp: datetime):
        return stamp.astimezone(timezone.utc)

    @model_validator(mode="after")
    def market(self):
        symbols = _symbols(self.prices)
        if self.capacity and (self.kind != "open" or not set(_symbols(self.capacity)) <= set(symbols)):
            raise ValueError("Capacity applies to priced opening symbols only")
        return self

    @property
    def day(self) -> date:
        return self.at.date()


class Order(Message):
    client_id: Token
    frame_seq: Positive
    symbol: Symbol
    signed: Signed

    @model_validator(mode="after")
    def valid(self):
        identifier(self.symbol)
        if not self.signed:
            raise ValueError("Zero order")
        return self


class Update(Message):
    seq: Positive
    client_id: Token
    frame_seq: Positive
    status: Literal["accepted", "rejected", "partial", "filled", "cancelled"]
    signed: Signed = 0
    price: int = Field(default=0, ge=0)
    fee: int = Field(default=0, ge=0)
    reason: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def economics(self):
        if self.status in ("partial", "filled"):
            if not self.signed or not self.price or self.reason:
                raise ValueError("Missing execution or unexpected reason")
        elif self.signed or self.price or self.fee:
            raise ValueError("Non-execution with fill terms")
        if bool(self.reason) != (self.status in ("rejected", "cancelled")):
            raise ValueError("Only rejections and cancellations need reasons")
        return self


class Snapshot(Message):
    account: AccountId
    initial_cash: Positive
    cash: int = Field(ge=0)
    positions: tuple[tuple[Symbol, Positive], ...]
    fees: int = Field(ge=0)
    frames: tuple[Frame, ...]
    orders: tuple[Order, ...]
    updates: tuple[Update, ...]
    stopped: bool

    @model_validator(mode="after")
    def sorted_positions(self):
        _symbols(self.positions)
        return self


class Broker(Protocol):
    """One dedicated paper account with a linearizable snapshot and authoritative lookup."""
    account: str

    def advance(self, frame: Frame) -> None: ...
    def submit(self, order: Order) -> None: ...
    def lookup(self, client_id: str) -> Order | None: ...
    def snapshot(self) -> Snapshot: ...
    def halt(self) -> None: ...
