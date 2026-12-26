"""CE9. Deterministic capital accumulation under an annual cap on external equity."""
import numpy as np
import pandas as pd

from ..numeric import finite_real as _real
from .structural import array, benchmark, require


COLUMNS = ("year", "capital", "investment", "next_capital", "operating", "adjustment",
           "payout", "issuance", "value", "marginal_q", "shadow", "irreversibility")


def calibration():
    """Fixed inputs for the synthetic, one-share firm. All monetary units are real."""
    cases = [
        ("unrestricted", .5, .8, None), ("slack", .5, .8, 2.), ("moderate", .5, .8, .2),
        ("limited", .5, .8, .05), ("internal", .5, .8, 0.),
        ("startup", .05, .8, .05), ("bootstrap", .05, .8, 0.),
        ("mature", 1.5, .8, .05), ("low", .5, .6, .05), ("high", .5, 1., .05),
        ("low_free", .5, .6, None), ("high_free", .5, 1., None),
    ]
    return dict(years=8, beta=.95, depreciation=.12, curvature=.28, adjustment=2., salvage=1.,
                cases=[dict(name=name, capital=k, productivity=a, limit=cap) for name, k, a, cap in cases],
                max_capital=4., grid_power=2, intervals=[32, 128, 512, 2048, 8192], max_iter=60, root_tol=1e-13,
                reference_tol=2e-6, identity_tol=2e-11, derivative_step=1e-5,
                derivative_tol=1e-5, policy_tol=2e-6, shadow_tol=1e-5)


def _capital_map(p, capital):
    """All T+1 stocks as base + propagation @ gross investment."""
    years = np.arange(p["years"]+1)
    lags = years[:, None]-years[None, :-1]-1
    decay = 1-p["depreciation"]
    return capital*decay**years, (lags >= 0)*decay**np.maximum(0, lags)


def _unrestricted(p, capital, productivity):
    """Direct quadratic solution when only the last irreversibility constraint binds."""
    base, propagation = _capital_map(p, capital)
    w = p["beta"]**np.arange(p["years"])
    M = propagation[:-1]
    H = p["curvature"]*M.T @ (w[:, None]*M)+p["adjustment"]*np.diag(w)
    g = M.T @ (w*(productivity-p["curvature"]*base[:-1]))-w
    g += p["beta"]**p["years"]*p["salvage"]*propagation[-1]
    x = np.r_[np.linalg.solve(H[:-1, :-1], g[:-1]), 0.]
    require(g[-1] <= 0 and np.all(x[:-1] > 0), "Unrestricted interior formula inapplicable")
    return x


def _solve(p, capital, productivity, limit):
    """Independent primal solve. Eliminate all capital stocks, then recover active duals."""
    from scipy.optimize import minimize

    n = p["years"]
    base, B = _capital_map(p, capital)
    b, phi, beta = p["curvature"], p["adjustment"], p["beta"]
    weight = beta**np.arange(n)
    terminal = beta**n*p["salvage"]

    def net(x):
        k = base[:-1]+B[:-1] @ x
        return productivity*k-b*k**2/2-x-phi*x**2/2

    def jac(x):
        k = base[:-1]+B[:-1] @ x
        return (productivity-b*k)[:, None]*B[:-1]-np.diag(1+phi*x)

    def loss(x):
        return -weight @ net(x)-terminal*(base[-1]+B[-1] @ x)

    def gradient(x):
        return -weight @ jac(x)-terminal*B[-1]

    constraints = () if limit is None else (dict(type="ineq", fun=lambda x: net(x)+limit, jac=jac),)
    fit = minimize(loss, np.zeros(n), jac=gradient, method="SLSQP", bounds=[(0, None)]*n,
                   constraints=constraints, options=dict(maxiter=200, ftol=1e-13))
    require(fit.success, "Intertemporal optimization failed")
    x = fit.x
    k = base+B @ x
    flow = net(x)
    slack = x if limit is None else np.r_[x, flow+limit]
    A = np.eye(n) if limit is None else np.vstack([np.eye(n), jac(x)])
    active = slack < 1e-8
    dual = np.zeros(len(slack))
    dual[active] = np.linalg.lstsq(A[active].T, gradient(x), rcond=None)[0]
    residual = max(np.max(abs(gradient(x)-A.T @ dual)), np.max(abs(dual*slack)), -dual.min(), -slack.min())
    require(np.isfinite(residual) and residual < p["reference_tol"], "Primal or dual discrepancy")
    if limit is not None:
        # Only remove rounding noise on the known funding boundary, after the raw KKT test.
        require(np.min(flow+limit) >= -1e-12, "Infeasible issuance")
        flow = np.where(abs(flow+limit) <= 1e-12, -np.asarray(limit), flow)
    lower = dual[:n]/weight
    shadow = np.zeros(n) if limit is None else dual[n:]/weight
    value, q = np.empty(n+1), np.empty(n+1)
    value[n], q[n] = p["salvage"]*k[n], p["salvage"]
    for t in reversed(range(n)):
        value[t] = flow[t]+beta*value[t+1]
        q[t] = (1+shadow[t])*(productivity-b*k[t])+beta*(1-p["depreciation"])*q[t+1]
    data = np.column_stack((np.arange(n), k[:-1], x, k[1:], productivity*k[:-1]-b*k[:-1]**2/2,
                            phi*x**2/2, np.maximum(flow, 0.), np.maximum(-flow, 0.), value[:-1],
                            q[:-1], shadow, lower))
    path = pd.DataFrame(data, columns=COLUMNS)
    path["year"] = np.arange(n)
    path.attrs.update(iterations=int(fit.nit), kkt_error=float(residual))
    return path.set_index("year")


def reference(*, capital=.5, productivity=.8, limit=.05):
    """Annual owner flows and cum-distribution firm values, independent of Julia.

    One normalized claim receives payouts and funds issuance. The last year's
    next_capital is liquidated at unit price one year after that year's flows.
    Use limit=None to remove the financing constraint.
    """
    p = calibration()
    k = _real(capital, "initial capital")
    a = _real(productivity, "productivity")
    require(0 < k <= p["max_capital"] and .6 <= a <= 1., "Outside the declared firm domain")
    if limit is not None:
        limit = _real(limit, "equity limit")
        require(limit >= 0, "Negative equity limit")
    return _solve(p, k, a, limit)


def _derivatives(p, case, path):
    """Re-solve each remaining horizon. Perturb only the current issuance ceiling."""
    a, cap, h = case["productivity"], case["limit"], p["derivative_step"]
    rows = []
    for t, k in enumerate(path.capital):
        n = p["years"]-t

        def value(dk=0., dc=0.):
            ceilings = None if cap is None else np.r_[cap+dc, np.full(n-1, cap)]
            return _solve(dict(p, years=n), k+dk, a, ceilings).value.iloc[0]

        marginal_q = (value(h)-value(-h))/(2*h)
        if cap is None:
            shadow = 0.
        elif cap == 0:
            shadow = (-3*value()+4*value(dc=h)-value(dc=2*h))/(2*h)
        else:
            shadow = (value(dc=h)-value(dc=-h))/(2*h)
        rows.append((marginal_q, shadow))
    return np.array(rows)


def _check(p, case, intervals, row, path, derivatives):
    n = p["years"]
    require(row["name"] == case["name"] and type(row["intervals"]) is int and row["intervals"] == intervals
            and type(row["maxiter"]) is int and 0 < row["maxiter"] <= p["max_iter"]
            and type(row["grid_error"]) in (float, int) and 0 <= row["grid_error"] < p["identity_tol"],
            "Wrong investment case, grid or solver residual")
    require(all(type(v) in (float, int) for r in row["path"] for v in r), "Invalid path type")
    values = array(row["path"], (n, len(COLUMNS)))
    t, k, x, end, op, adjust, pay, issue, v, q, shadow, lower = values.T
    require(np.array_equal(t, np.arange(n)) and np.all(values[:, [1, 2, 3, 5, 6, 7, 10, 11]] >= 0)
            and max(k.max(), end.max()) < p["max_capital"], "Invalid year, sign or artificial boundary")
    beta, cap, a = p["beta"], case["limit"], case["productivity"]
    decay = 1-p["depreciation"]
    # At a grid interpolation point the two first-order conditions share an
    # implied continuation derivative. Its difference from next year's actual
    # derivative is a separate discretization error.
    future = (1+shadow)*(1+p["adjustment"]*x)-lower
    errors = dict(stocks=k-np.r_[case["capital"], end[:-1]], transition=end-decay*k-x,
                  operating=op-a*k+p["curvature"]*k*k/2, adjustment=adjust-p["adjustment"]*x*x/2,
                  funds=op+issue-x-adjust-pay, simultaneous=np.minimum(issue, pay),
                  valuation=v-pay+issue-beta*np.r_[v[1:], p["salvage"]*end[-1]],
                  lower=lower*x, envelope=q-(1+shadow)*(a-p["curvature"]*k)-decay*future)
    if cap is None:
        errors["unconstrained"] = shadow
    else:
        errors.update(limit=np.maximum(0., issue-cap), complementarity=shadow*(op-x-adjust+cap))
    errors = {name: float(np.max(abs(x))) for name, x in errors.items()}
    require(max(errors.values()) < p["identity_tol"], "Investment accounting or optimality discrepancy")
    if cap is None or case["name"] == "slack":
        exact = _unrestricted(p, case["capital"], a)
        require(np.max(abs(x-exact)) < p["identity_tol"] and not shadow.any(),
                "Unconstrained solution not recovered")
    err = np.max(abs(values[:, 1:]-path.to_numpy()), axis=0)
    policy_error = float(max(err[:7]))
    value_error = float(err[7])
    shadow_error = float(max(err[8:]))
    derivative_error = float(np.max(abs(values[:, 9:11]-derivatives)))
    euler_error = float(np.max(abs(future-beta*np.r_[q[1:], p["salvage"]])))
    if intervals == p["intervals"][-1]:
        require(max(policy_error, value_error) < p["policy_tol"] and derivative_error < p["derivative_tol"]
                and max(euler_error, shadow_error) < p["shadow_tol"], "Finest investment grid failed")
    return dict(name=case["name"], intervals=intervals, maxiter=row["maxiter"], grid_error=row["grid_error"],
                identities=errors, euler_error=euler_error, policy_error=policy_error,
                value_error=value_error, shadow_error=shadow_error, derivative_error=derivative_error)


def verify(p, results):
    """Reject incomplete batches, infeasible paths, failed grid refinement and wrong duals."""
    require(len(results) == len(p["cases"])*len(p["intervals"]), "Incomplete investment batch")
    diagnostics = []
    rows = iter(results)
    for case in p["cases"]:
        path = _solve(p, case["capital"], case["productivity"], case["limit"])
        derivatives = _derivatives(p, case, path)
        require(np.max(abs(path[["marginal_q", "shadow"]].to_numpy()-derivatives)) < p["derivative_tol"],
                "Reference envelope discrepancy")
        checks = [_check(p, case, m, next(rows), path, derivatives) for m in p["intervals"]]
        for check in checks:
            check.update(reference_iterations=path.attrs["iterations"], reference_kkt=path.attrs["kkt_error"])
        diagnostics.extend(checks)
    maxima = [max(r["derivative_error"] for r in diagnostics if r["intervals"] == m) for m in p["intervals"]]
    require(np.all(np.diff(maxima) < 0), "Marginal values fail to converge")
    return diagnostics


def _clipped(p, case):
    """Feasible counterfactual. Clip the unrestricted investment schedule without replanning."""
    k, a, cap = case["capital"], case["productivity"], case["limit"]
    schedule = _unrestricted(p, k, a)
    value = 0.
    for t, proposed in enumerate(schedule):
        op = a*k-p["curvature"]*k*k/2
        x = proposed
        if cap is not None:
            x = min(x, 2*(op+cap)/(1+np.sqrt(1+2*p["adjustment"]*(op+cap))))
        value += p["beta"]**t*(op-x-p["adjustment"]*x*x/2)
        k = (1-p["depreciation"])*k+x
    return value+p["beta"]**p["years"]*p["salvage"]*k


def investment_study(**runtime):
    """Solve and verify the synthetic cases, then publish grid paths and a fine-grid comparison."""
    import scipy

    p = calibration()
    units = dict(time="model year", capital="replacement units", investment="gross units per year",
                 flows="real model USD", value="cum-distribution USD per normalized claim",
                 financing="annual equity proceeds cap in USD, null for unrestricted",
                 shadow="marginal value per dollar of additional current capacity",
                 marginal_q="marginal value per unit of installed capital")
    report, results = benchmark("investment", units, p, verify, **runtime)
    report.update(scipy=scipy.__version__, pandas=pd.__version__, sample="synthetic",
                  reference="SciPy SLSQP with independent active-set dual recovery")
    paths = {(r["name"], r["intervals"]): pd.DataFrame(r["path"], columns=COLUMNS) for r in results}
    for path in paths.values():
        path["year"] = path.year.astype(int)
        path.set_index("year", inplace=True)
    comparison = []
    for case in p["cases"]:
        path = paths[case["name"], p["intervals"][-1]]
        first = path.iloc[0]
        clipped = _clipped(p, case)
        require(first.value >= clipped-p["identity_tol"], "Feasible clipped schedule beats optimum")
        comparison.append(dict(**case, value=first.value, marginal_q=first.marginal_q,
                               average_q=first.value/first.capital, investment=first.investment,
                               gross_investment_rate=first.investment/first.capital,
                               operating_rate=first.operating/first.capital, shadow=first.shadow,
                               binding_years=int((path.shadow > 0).sum()), total_issuance=path.issuance.sum(),
                               total_payout=path.payout.sum(), terminal=path.next_capital.iloc[-1]*p["salvage"],
                               clipped_value=clipped, replanning_gain=first.value-clipped))
    return report, dict(paths=pd.concat(paths, names=["name", "intervals"]),
                        comparison=pd.DataFrame(comparison).set_index("name"),
                        convergence=pd.json_normalize(report["diagnostics"]).set_index(["name", "intervals"]))
