"""Serializable results; each save creates a unique, non-overwriting run folder."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd


def json_default(value):
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"unsupported metadata value: {type(value).__name__}")


@dataclass
class BacktestResult:
    equity: pd.DataFrame
    positions: pd.DataFrame
    orders: pd.DataFrame
    fills: pd.DataFrame
    signals: pd.DataFrame
    order_updates: pd.DataFrame
    metrics: dict
    metadata: dict
    corporate_actions: pd.DataFrame = field(default_factory=pd.DataFrame)
    session_status: pd.DataFrame = field(default_factory=pd.DataFrame)
    rebalances: pd.DataFrame = field(default_factory=pd.DataFrame)
    policy_flows: pd.DataFrame = field(default_factory=pd.DataFrame)

    def save(self, output_dir) -> Path:
        # Validate metadata before creating any output files.
        payload = json.dumps({"metrics": self.metrics, "metadata": self.metadata},
                             ensure_ascii=False, indent=2, default=json_default, allow_nan=False)
        run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
        destination = Path(output_dir).resolve() / run_name
        destination.mkdir(parents=True, exist_ok=False)
        for name in ("equity", "positions", "orders", "fills", "signals", "order_updates"):
            getattr(self, name).to_csv(destination / f"{name}.csv", index=name in {"equity", "positions"})
        if not self.corporate_actions.empty:
            self.corporate_actions.to_csv(destination / "corporate_actions.csv", index=False)
        if not self.rebalances.empty:
            self.rebalances.to_csv(destination / "rebalances.csv", index=False)
        if not self.policy_flows.empty:
            self.policy_flows.to_csv(destination / "policy_flows.csv")
        if not self.session_status.empty:
            self.session_status.to_csv(destination / "session_status.csv", index=False)
        (destination / "summary.json").write_text(payload + "\n", encoding="utf-8")
        return destination

