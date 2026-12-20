"""CE12. Matched policy paths with zero-net-supply floating cash-flow exposures."""
import numpy as np
import pandas as pd

from . import hank
from .structural import array, benchmark, require


def calibration():
    p = hank.calibration()
    p.update(assets=[2], probe=p["shock"], shock=.0025)
    positions = np.array([-.12, -.09, -.06, -.03, .03, .06, .09, .12])
    shocks = dict(steady=0., tightening=p["shock"], easing=-p["shock"],
                  plus=p["probe"], minus=-p["probe"])
    p["cases"] = [dict(design=design, shock=name, impulse=size, exposure=(positions*sign).tolist())
                  for design, sign in (("fixed", 0), ("reset", 1), ("reverse", -1))
                  for name, size in shocks.items()]
    return p


def _derivatives(p, steady, price):
    """Individual Euler derivatives in quantities, including binding constraints."""
    local = []
    for i, row in enumerate(steady):
        params = dict(p, **{k: [p[k][i]] for k in ("young", "old", "beta")})
        local.append(hank._local_derivatives(params, [row], 2, price))
    return np.array(local)


def _linear(p, debt, price, local, exposure):
    """Solve the linearized markets directly in Python without Julia's numerical Jacobians."""
    T = p["periods"]
    d, gross = p["dividend"], p["gross"]
    shock = p["persistence"]**np.arange(T)

    def response(z, m):
        y, q = z.reshape(2, T)
        pi = np.zeros(T+1)
        for t in reversed(range(T)):
            pi[t] = p["slope"]*y[t] + p["beta_price"]*pi[t+1]
        rate = gross*(m + p["phi_pi"]*pi[:-1] + p["phi_y"]*y)
        real = np.r_[0., rate] - gross*pi
        levels = np.r_[y, 0.]
        x = np.column_stack([real, (1-d)*levels, debt*real, price*np.r_[q, 0.], d*levels])
        change = np.einsum("tk,ijk->tij", np.hstack([x[:-1], x[1:]]), local)
        # A contemporaneous receipt offsets the current young household tax.
        change -= np.outer(rate, exposure)[:, :, None]*local[None, :, :, 2]
        return change

    eye = np.eye(2*T)
    slopes = np.column_stack([response(e, 0).mean(axis=1)[:, 2:].ravel() for e in eye])
    intercept = response(np.zeros(2*T), shock).mean(axis=1)[:, 2:].ravel()
    z = np.linalg.solve(slopes, -intercept)
    return z.reshape(2, T), response(z, shock)


def _account(p, row, case, steady, debt, price):
    T, n = p["periods"], len(p["beta"])
    require((row["design"], row["shock"]) == (case["design"], case["shock"])
            and type(row["iterations"]) is int and 1 <= row["iterations"] <= 30,
            "Unmatched scenario or invalid solve")
    exposure = array(case["exposure"], (n,))
    require(abs(exposure.sum()) < p["solve_tol"], "Unbalanced exposure")
    path = array(row["path"], (T, 9))
    agents = array(row["agents"], (T*n, 9)).reshape(T, n, 9)
    ledger = array(row["ledger"], (T*n, 6)).reshape(T, n, 6)
    _, _, y, _, nominal, r, tax, q, total = path.T
    cash = np.outer(nominal-p["gross"], exposure)
    shock = case["impulse"]*p["persistence"]**np.arange(T)
    errors = hank._check_path(p, row, shock, 2, debt, price, [debt, 1.], transfers=cash)
    d, gross = p["dividend"], p["gross"]
    b, h, c = agents[:, :, 2:5].transpose(2, 0, 1)
    b0, h0, c0 = steady[:, 2:5].T
    previous = np.concatenate([steady[None, :, 2:4], agents[:-1, :, 2:4]])
    require(np.array_equal(ledger[:, :, :2], agents[:, :, :2]), "Invalid exposure keys")
    errors["inheritance"] = np.max(abs(ledger[:, :, 2:4]-previous))
    errors["settlement"] = max(np.max(abs(ledger[:, :, 5]-cash)), np.max(abs(cash.sum(axis=1))))

    # Exact finite changes: reprice steady holdings first, then value changes in
    # quantities at realized prices. The initial old inherit steady portfolios.
    young = dict(earnings=(1-d)*np.outer(y-1, p["young"]),
                 fiscal=np.broadcast_to((p["spending"]+(gross-1)*debt-tax)[:, None], (T, n)),
                 settlement=cash, bonds=b0-b, purchase_price=np.outer(price-q, h0),
                 shares=q[:, None]*(h0-h))
    old = dict(pension=(1-d)*np.outer(y-1, p["old"]), real_return=np.outer(r-gross, b0),
               resale=np.outer(q-price, h0), dividend=d*np.outer(y-1, h0),
               past_bonds=r[:, None]*(previous[:, :, 0]-b0),
               past_shares=(q+d*y)[:, None]*(previous[:, :, 1]-h0))
    dc = c-c0
    retired = ledger[:, :, 4]-steady[:, 5:].mean(axis=1)
    errors["young_channels"] = np.max(abs(sum(young.values())-dc))
    errors["retired_channels"] = np.max(abs(sum(old.values())-retired))
    errors["aggregation"] = np.max(abs((dc+retired).mean(axis=1)-(total-(1-p["spending"]))))
    require(max(errors.values()) < p["budget_tol"], "Exposure ledger or consumption attribution failed")
    return errors, dict(**young, **old, young_change=dc, retired_change=retired)


def verify(p, result):
    debt, price = array([result["debt"], result["price"]], (2,))
    require(min(debt, price) > 0, "Invalid steady prices")
    T, n = p["periods"], len(p["beta"])
    paths = result["paths"]
    require(len(paths) == len(p["cases"]), "Missing scenarios")
    steady = array(paths[0]["agents"], (T*n, 9))[:n]
    local = _derivatives(p, steady, price)
    mpc = -local[:, 0, 2]
    errors, cases, impact, linear = [], {}, {}, {}
    for row, case in zip(paths, p["cases"], strict=True):
        stats, _ = _account(p, row, case, steady, debt, price)
        errors.append(stats)
        design, shock = case["design"], case["shock"]
        path = np.array(row["path"])
        agents = np.array(row["agents"]).reshape(T, n, 9)
        if shock == "steady":
            require(np.max(abs(path[:, [2, 7]]-[1., price])) < p["budget_tol"]
                    and np.max(abs(agents[:, :, 2:]-steady[:, 2:])) < p["budget_tol"],
                    "Zero shock changed the stationary allocation")
        cases[design, shock] = (np.log(path[:, [2, 7]]/[1., price]).T,
                                np.dstack([agents[:, :, 4], agents[:, :, 5:].mean(axis=2),
                                           agents[:, :, 2:4]]))
        if shock == "tightening":
            impact[design] = dict(rate_change=path[0, 4]-p["gross"], equity_return=path[0, 7]/price-1,
                                  output_change=path[0, 2]-1, consumption_change=path[0, 8]-(1-p["spending"]),
                                  mpc_exposure=mpc @ case["exposure"]/n)
        if shock == "minus":
            reference = _linear(p, debt, price, local, case["exposure"])
            linear[design] = max(np.max(abs((a-b)/(2*p["probe"])-ref)) for a, b, ref in
                                 zip(cases[design, "plus"], cases[design, "minus"], reference, strict=True))
            require(linear[design] < p["response_tol"], "Independent response mismatch")
    return dict(debt=debt, price=price, mpc=mpc.tolist(), tightening=impact, derivative_error=linear,
                max_residuals={k: max(r[k] for r in errors) for k in errors[0]})


def _tables(p, result, diagnostics):
    T, n = p["periods"], len(p["beta"])
    debt, price = result["debt"], result["price"]
    steady = np.array(result["paths"][0]["agents"])[:n]
    aggregate, household = [], []
    keys = ["design", "scenario", "period"]
    for row, case in zip(result["paths"], p["cases"], strict=True):
        _, changes = _account(p, row, case, steady, debt, price)
        path = pd.DataFrame(row["path"], columns=["period", "shock", "output", "log_inflation",
                            "nominal", "real", "tax", "price", "consumption"])
        path["design"], path["scenario"] = case["design"], case["shock"]
        path["rate_change"] = path.nominal-p["gross"]
        path["equity_return"] = path.price/price-1
        for name, values in changes.items():
            path[name] = values.mean(axis=1)
        path["gross_receipts"] = np.maximum(changes["settlement"], 0.).mean(axis=1)
        path["first_order_direct"] = changes["settlement"] @ diagnostics["mpc"]/n
        aggregate.append(path)
        a = pd.DataFrame(row["agents"], columns=["period", "type", "bond_position", "share_position",
                         "young", "old_low_low", "old_low_high", "old_high_low", "old_high_high"])
        a["design"], a["scenario"] = case["design"], case["shock"]
        a["exposure"] = np.tile(case["exposure"], T)
        a["mpc"] = np.tile(diagnostics["mpc"], T)
        a[["inherited_bonds", "inherited_shares", "retired"]] = np.array(row["ledger"])[:, 2:5]
        for name, values in changes.items():
            a[name] = values.ravel()
        household.append(a)
    path = pd.concat(aggregate).set_index(keys).sort_index()
    path["consumption_vs_fixed"] = path.consumption-path.loc["fixed", "consumption"]
    return dict(paths=path, households=pd.concat(household).set_index(keys+["type"]).sort_index())


def macro_finance_study(**runtime):
    p = calibration()
    units = dict(time="abstract CE5 period", shock="log nominal policy innovation",
                 rate="gross per period", exposure="signed notional in goods", quantity="goods or shares")
    report, result = benchmark("macro_finance", units, p, verify, **runtime)
    report["source"] = "synthetic two-asset CE5 economy"
    return report, _tables(p, result, report["diagnostics"])
