"""Independent cash, credit and capital refinements in the CE16 financing model."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from . import dynamic_firm
from .structural import benchmark, require
from ..numeric import finite_real as _real


def _refined(values):
    return sorted([*values, *((a+b)/2 for a, b in zip(values, values[1:]))])


def _common_loans(p, case, intervals, coarse, original, reported):
    """Price one unit of debt at every common next state from the low regime."""
    (k, b, m), history, _ = dynamic_firm._reference(p, case, intervals)
    mask = (np.isin(b, original["debt"]) & (b > 0) & np.isin(m, original["cash"])
            & (np.arange(len(k))//(len(case["cash"])*len(case["debt"])) % (intervals//coarse) == 0))
    paid = history[1][1]
    require(np.all(paid >= 0) and np.all(paid <= b), "Invalid recovery")
    proceeds = p["beta"]*(np.asarray(case["transition"][0]) @ paid)
    observed = np.asarray(reported)
    require(observed.shape == (len(k), 6) and np.isfinite(observed).all(), "Invalid credit schedule")
    expected = np.column_stack([k, b, m, proceeds, paid.T])
    error = float(np.max(abs(observed-expected)))
    require(error < 1e-10, "Independent lender schedule mismatch")
    paid, proceeds = paid[:, mask], proceeds[mask]
    prices = proceeds/b[mask]
    defaults = paid < b[mask]-1e-12
    income = dynamic_firm.surplus(p, p["capital"], case["productivity"][0])-case["fixed"]
    funds = income-case["tax"]*max(income, 0)+case["limit"]
    investment = k[mask]-(1-p["depreciation"])*p["capital"]
    cost = investment + p["adjustment"]*investment**2/2 + m[mask] + case["fee"]*b[mask]
    feasible = (investment >= -1e-12) & (cost <= funds+proceeds+1e-12)
    return pd.DataFrame(dict(capital=k[mask], face=b[mask], cash=m[mask], unit_price=prices,
                             paid_low=paid[0], paid_high=paid[1],
                             feasible=feasible, default_low=defaults[0], default_high=defaults[1])), error


def financial_refinement(*, intervals=40, recovery=(.15, .28, .45), **runtime):
    """Vary CE16 action grids at the same state and recovery assumptions."""
    require(type(intervals) is int and intervals > 0 and intervals % 5 == 0,
            "Capital intervals must include the initial state")
    recovery = tuple(_real(x, "recovery") for x in recovery)
    require(len(recovery) and len(set(recovery)) == len(recovery)
            and all(0 <= x <= 1 for x in recovery), "Invalid recovery settings")
    p = dynamic_firm.calibration()
    original = next(c for c in p["cases"] if c["name"] == "risky")
    cases = []
    for j, fraction in enumerate(recovery):
        for axis in ("base", "capital", "cash", "debt", "joint"):
            n = intervals*(2 if axis in ("capital", "joint") else 1)
            c = dict(original, name=f"{axis}_{j}", grids=[n], recovery=fraction)
            for key in ("cash", "debt"):
                if axis in (key, "joint"):
                    c[key] = _refined(c[key])
            cases.append(c)
    p.update(cases=cases, credit_schedule=True)
    units = dict(time="year", amounts="real consumption goods", debt="face due at next decision",
                 values="before owner flow")
    meta, solutions = benchmark("dynamic_firm", units, p, dynamic_firm.verify, **runtime)
    meta["source_sha256"]["finance_grid.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    reports, credit = [], {}
    for case, report, solution in zip(cases, meta["diagnostics"], solutions, strict=True):
        axis = case["name"].split("_")[0]
        loans, error = _common_loans(p, case, report["intervals"], intervals, original, solution["loans"])
        if axis == "base":
            base, start = loans, report
        require(np.allclose(loans[["capital", "face", "cash"]], base[["capital", "face", "cash"]],
                            rtol=0., atol=1e-12), "Common loan states changed")
        changed = ((loans.default_low != base.default_low) | (loans.default_high != base.default_high))
        feasible = loans.feasible & base.feasible
        gap = abs(loans.unit_price-base.unit_price)
        root = dynamic_firm._frame(solution).iloc[0]
        reports.append(dict(report, axis=axis, recovery=case["recovery"], saved=root.saved,
                            value_change=report["value"]-start["value"],
                            loan_change=gap.max(), credit_error=error, feasible=int(feasible.sum()),
                            feasible_change=gap.loc[feasible].max() if feasible.any() else None,
                            access_changes=int((loans.feasible != base.feasible).sum()),
                            default_changes=int(changed.sum()), common_loans=len(loans)))
        credit[case["name"]] = loans
    return meta, dict(convergence=pd.DataFrame(reports).set_index("name"),
                      loans=pd.concat(credit, names=["name", "loan"]))
