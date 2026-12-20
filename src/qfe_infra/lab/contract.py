"""Strict, versioned messages for offline research. Authority is supplied by the host."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Token = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Permission = Literal["declare", "show", "run", "replay"]
Positive = Annotated[int, Field(gt=0)]
VERSION = "lab.v1"


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, allow_inf_nan=False)


class Caller(Strict):
    caller_id: Token
    permissions: frozenset[Permission]


class Mission(Strict):
    mission_id: Token
    permissions: frozenset[Permission]
    max_calls: Positive = 32
    max_trials: Positive = 6
    max_attempts: Positive = 12
    timeout_seconds: Positive = 60


class Request(Strict):
    version: Literal["lab.v1"]
    request_id: Token


class Declare(Request):
    """Register a synthetic family. The host fixes the input and split."""

    operation: Literal["declare"]
    idempotency_key: Token
    dataset: Literal["synthetic_42", "synthetic_107", "synthetic_211"]
    hypothesis: str = Field(min_length=1, max_length=512, pattern=r"\S")
    factors: list[Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]] = Field(
        min_length=1, max_length=32)
    horizons: list[Annotated[int, Field(ge=1, le=50)]] = Field(
        min_length=1, max_length=32, description="Forward horizons in trading sessions")
    embargo: int = Field(ge=0, le=50, description="Sessions excluded at the validation boundary")
    round_trip_bps: float = Field(ge=0, le=10000, description="Cost per holding period in basis points")


class Show(Request):
    """Read the scoped trial plan, progress and attempt history."""

    operation: Literal["show"]
    experiment_id: Digest


class Run(Request):
    """Execute pending trials, preserving every completed success and failure."""

    operation: Literal["run"]
    idempotency_key: Token
    experiment_id: Digest
    limit: Positive | None = None


class Replay(Request):
    """Recompute the whole family and compare against each first outcome."""

    operation: Literal["replay"]
    idempotency_key: Token
    experiment_id: Digest


OPERATIONS = {
    "declare": (Declare, "register_family"),
    "show": (Show, "read_history"),
    "run": (Run, "append_attempts"),
    "replay": (Replay, "append_replays"),
}


class Attempt(Strict):
    id: int
    number: int
    mode: Literal["run", "retry", "replay"]
    status: Literal["running", "interrupted", "succeeded", "failed"]
    reference_id: int | None
    matched: bool | None
    outcome_hash: Digest | None
    daily_sha256: Digest | None
    metrics: dict[str, dict[str, float | int | None]] | None
    reason: str | None


class Trial(Strict):
    factor: str
    horizon: Positive
    scale: str | None
    clip: str | None


class Result(Strict):
    experiment_id: Digest
    input_sha256: Digest
    package_sha256: Digest
    train_end: str
    validation_end: str
    embargo: int
    round_trip_bps: float
    trials: list[Trial]
    pending: list[int]
    succeeded: int
    failed: int
    complete: bool
    attempts: list[Attempt]
    replay_matched: bool | None


Error = Literal["denied", "invalid_request", "key_conflict", "incomplete", "budget_exhausted",
                "timeout", "busy", "integrity_error", "internal_error", "interrupted"]


class Receipt(Strict):
    version: Literal["lab.v1"] = VERSION
    event_id: int
    mission_id: Token
    caller_id: Token
    request_id: Token | None
    operation: str
    status: Literal["ok", "error"]
    error: Error | None
    retryable: bool
    cached: bool
    calls_used: int
    attempts_used: int
    attempts_started: int
    elapsed_ms: float
    model_cost_usd: float = 0.0
    result: Result | None
