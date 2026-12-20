"""CE7E. Two dates, four terminal states and two traded securities."""
import numpy as np
import pandas as pd

from .structural import array, benchmark, require


def calibration():
    return dict(probability=[.15, .35, .35, .15], dividend=[.4, .65, .95, 1.2],
                income=[.45, 1.6], future=[[1., 1.4, 1., 1.4], [.45, .25, .58, .40]],
                gamma=[2., 4.], beta=[.94, .98], floors=[-.9, -.3], tol=1e-11)


def verify(p, rows):
    payoff = np.column_stack([p["dividend"], np.ones(4)])
    diagnostics = []
    for floor, row in zip(p["floors"], rows, strict=True):
        require(row["floor"] == floor and type(row["binding"]) is bool
                and type(row["iterations"]) is int and 0 < row["iterations"] <= 60, "Invalid case")
        prices = array([row["stock_price"], row["bond_price"]], (2,))
        agents = row["agents"]
        positions = array([[a["stock"], a["bond"]] for a in agents], (2, 2))
        c = array([a["now"] for a in agents], (2,))
        future = array([a["future"] for a in agents], (2, 4))
        wedge = array([a["wedge"] for a in agents], (2,))
        require(min(prices.min(), c.min(), future.min(), positions[:, 0].min()) > 0,
                "Nonpositive price, consumption or tree position")
        # In units of today's consumption, price minus marginal willingness to pay.
        m = np.array(p["beta"])[:, None]*(c[:, None]/future)**np.array(p["gamma"])[:, None]
        residual = prices - (m*p["probability"]) @ payoff
        errors = dict(
            assets=np.max(abs(positions.sum(axis=0)-[1., 0.])),
            goods=max(abs(c.sum()-sum(p["income"])),
                      np.max(abs((future-p["future"]).sum(axis=0)-p["dividend"]))),
            budgets=max(np.max(abs(c + positions@prices - p["income"]-.5*prices[0])),
                        np.max(abs(future-p["future"]-positions@payoff.T))),
            euler=np.max(abs(residual[:, 0])),
            report=np.max(abs(residual-array([[a["tree_error"], a["wedge"]] for a in agents], (2, 2)))),
            kkt=np.max(abs(np.minimum(positions[:, 1]-floor, residual[:, 1]))))
        require(all(v < 1e-9 for v in errors.values()) and row["binding"] == (wedge[0] > 1e-9)
                and abs(wedge[1]) < 1e-9, "Household optimality or market clearing failed")
        diagnostics.append(dict(errors=errors, floor=floor, prices=prices.tolist(), multipliers=wedge.tolist()))
    require([r["binding"] for r in rows] == [False, True], "Expected a binding counterfactual")
    return diagnostics


def exchange_study(**runtime):
    return benchmark("exchange", dict(time="quarter", consumption="real goods", bond="unit terminal good"),
                     calibration(), verify, **runtime)


def exchange_table(cases):
    return pd.DataFrame([dict(floor=case["floor"], household=i, stock_price=case["stock_price"],
                              bond_price=case["bond_price"], stock=a["stock"], bond=a["bond"],
                              consumption=a["now"], wedge=a["wedge"],
                              **{f"future_{j}": v for j, v in enumerate(a["future"])})
                         for case in cases for i, a in enumerate(case["agents"])]).set_index(["floor", "household"])
