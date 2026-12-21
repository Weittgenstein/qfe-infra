"""Contrast synthetic execution forecasts with descriptive, retrospective trade statistics."""
import argparse

import numpy as np
import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.microstructure.execution import QueueRates, capacity_band, fit_impact, intraday, schedule
from qfe_infra.microstructure.spreads import CLOSE, OPEN, from_archive


def experiment(*, taq=None):
    rng = np.random.default_rng(50)
    day = pd.bdate_range("2022", periods=60, tz="UTC").repeat(10)
    x = rng.uniform(.01, .2, len(day))
    half = rng.uniform(.5, 2., len(day))
    noise = rng.normal(size=60).repeat(10)*.4 + rng.normal(size=len(day))*.2
    data = pd.DataFrame(dict(session=day.date, order_id=np.arange(len(day)), participation=x,
                             halfspread_bp=half, slippage_bp=half + 24*x + noise,
                             completed=day+pd.Timedelta(hours=20), known=day+pd.Timedelta(days=1)))
    fit = fit_impact(data, as_of="2022-04-01T00:00Z", seed=50)
    queue = QueueRates.fit(seconds=500, ahead_lot_seconds=2000, executed=1000,
                           cancelled_ahead=600, price_moves=50)
    inputs = dict(volumes=[1000., 2000., 1200.], halfspreads=[1., 2., 3.], participation=.12)
    rows = []
    for risk in (0., .03):
        s = schedule(quantity=200, slope_bp=fit.slope_bp, volatility_bp=[10., 10., 15.],
                     risk=risk, **inputs)
        limits = capacity_band(fit, fractions=s.shares/200, max_cost_bp=3.2, **inputs)
        rows.append(dict(risk=risk, friction_bp=s.friction_bp, variance=s.timing_variance_bp2,
                         gap=s.optimality_gap, **{f"child_{i}": x for i, x in enumerate(s.shares)},
                         **limits))
    tables = dict(schedules=pd.DataFrame(rows))
    report = dict(days=fit.days, slope_bp=fit.slope_bp, slope_band=np.quantile(
        fit.bootstrap, [.025, .975]).tolist(), fills=queue.fills(ahead=5, size=2, seconds=3.).tolist())
    if taq:
        record, by_symbol, audit = from_archive(taq, include_volume=True)
        table = intraday(audit, start=OPEN, end=CLOSE)
        tables["intraday"] = table
        profile = table.groupby(level=1).volume_share.mean()
        signed = table.signed.fillna(0)
        pairs = (signed - 1).clip(lower=0)
        mean_lag = (pairs*table.lag_product).sum()/pairs.sum()
        report["retrospective"] = dict(source=record["source_summary_sha256"],
            symbols=len(by_symbol), eligible=len(table.index.levels[0]),
            prints=int(table.prints.sum()), marked=int(signed.sum()), mean_lag=float(mean_lag),
            mean_open_share=float(profile.iloc[0]), mean_close_share=float(profile.iloc[-1]))
    return report, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs/professional_execution")
    parser.add_argument("--taq")
    args = parser.parse_args()
    print(save_tables(args.output_dir, *experiment(taq=args.taq)) / "summary.json")
