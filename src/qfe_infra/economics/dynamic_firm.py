"""CE16. Competitive one-period lending to an investing firm with limited equity issuance."""
from importlib.metadata import version

import numpy as np
import pandas as pd

from . import investment
from .structural import array, benchmark, require


COLUMNS = ("year", "node", "shock", "capital", "cash", "face", "exit", "repaid",
           "operating", "tax", "investment", "saved", "promised", "proceeds", "owner_flow",
           "terminal", "value")


def calibration():
    ce9 = investment.calibration()
    base = {k: ce9[k] for k in ("beta", "curvature", "depreciation", "adjustment", "salvage")}
    fixed = dict(years=ce9["years"], fixed=0., tax=0., fee=0., recovery=0., exit=False,
                 productivity=[.8], transition=[[1.]], cash=[0.], debt=[0.], grids=[320, 1280, 5120])
    risky = dict(years=4, fixed=.13, tax=.1, fee=.01, recovery=.28, exit=True, limit=.05,
                 productivity=[.04, 1.45], transition=[[.15, .85], [.15, .85]],
                 cash=[0., .25], debt=[0., .20, .45], grids=[40, 80, 160, 320])
    return dict(**base, upper=2.5, capital=.5, reference_grid=640, cases=[
        dict(fixed, name="ce9", limit=.05), dict(fixed, name="slack", limit=2.),
        dict(risky, name="risky"), dict(risky, name="no_saving", cash=[0.], grids=[320]),
        dict(risky, name="no_loan", debt=[0.], grids=[320])])


def surplus(p, capital, productivity):
    """Gross operating cash before fixed costs, in units of the consumption good."""
    return productivity*capital - p["curvature"]*capital**2/2


def _reference(p, c, n):
    """Evaluate the discrete opportunity set in blocks, with independent senior claim accounting."""
    stock = np.linspace(0., p["upper"], n+1)
    k, b, m = [x.ravel() for x in np.meshgrid(stock, c["debt"], c["cash"], indexing="ij")]
    transition = p["beta"]*np.asarray(c["transition"])
    estate = m+c["recovery"]*k
    close = np.maximum(estate-b, 0.)
    decay = 1-p["depreciation"]
    history = []
    initial = np.flatnonzero((k == p["capital"]) & (b == 0) & (m == 0)).item()
    initial_order = None
    for t in reversed(range(c["years"])):
        values, recoveries = [], []
        for j, z in enumerate(c["productivity"]):
            profit = surplus(p, k, z)-c["fixed"]
            funds = m+profit-c["tax"]*np.maximum(profit, 0.)-b
            if t == c["years"]-1:
                payoff = np.where(funds >= -c["limit"]-1e-12, funds+decay*p["beta"]*p["salvage"]*k, -np.inf)
            else:
                # Total continuation belongs to the current equity holder after
                # selling the next creditor's claim at its actuarial value.
                nv, nr = history[0]
                joint = transition[j] @ (nv+nr)
                new_money = transition[j] @ nr
                payoff = np.empty_like(k)
                for i in range(0, len(k), 64):
                    sl = slice(i, i+64)
                    inv = k-decay*k[sl, None]
                    use = inv + p["adjustment"]*inv**2/2 + m + c["fee"]*b
                    feasible = (inv >= -1e-12) & (use-new_money <= funds[sl, None]+c["limit"]+1e-12)
                    choice = np.where(feasible, joint-use, -np.inf)
                    payoff[sl] = funds[sl]+choice.max(axis=1)
                    if not t and not j and i <= initial < i+64 and payoff[initial] > close[initial]:
                        y = choice[initial-i].argmax()
                        initial_order = (k[y]-decay*k[initial], b[y], m[y])
            values.append(np.maximum(close, payoff))
            recoveries.append(np.where(close >= payoff, np.minimum(estate, b), b))
        history.insert(0, (np.asarray(values), np.asarray(recoveries)))
    return (k, b, m), history, (history[0][0][0, initial], initial_order)


def _ce9_checks(p, c, n, rows):
    """Compare with the continuous primal solution and its date-specific funding multipliers."""
    ref = investment.reference(capital=p["capital"], productivity=c["productivity"][0], limit=c["limit"])
    q = p["salvage"]
    shadow = []
    for r in reversed(rows):
        marginal = p["beta"]*q
        # Only attribute a marginal wedge to financing when the next grid
        # investment violates the issuance ceiling.
        step = p["upper"]/n
        change = step*(1+p["adjustment"]*(r.investment+step/2))
        binding = r.owner_flow+c["limit"] < change
        multiplier = max(0., marginal/(1+p["adjustment"]*r.investment)-1) if binding else 0.
        shadow.append(multiplier)
        q = (1+multiplier)*(c["productivity"][0]-p["curvature"]*r.capital)+(1-p["depreciation"])*marginal
    return dict(value_error=abs(rows[0].value-ref.value[0]),
                investment_error=max(abs(ref.investment-np.array([r.investment for r in rows]))),
                shadow_error=max(abs(ref.shadow-shadow[::-1])), first_shadow=shadow[-1])


def _audit(p, c, n, rows):
    k0, beta, years = p["capital"], p["beta"], c["years"]
    z, trans = c["productivity"], np.array(c["transition"])
    states = {(0, 1): (0, k0, 0., 0., 1.)}
    table = {(r.year, r.node): r for r in rows}
    require(len(table) == len(rows), "Duplicate decision")
    if c["exit"]:
        (k, b, m), history, _ = _reference(p, c, n)
    residuals, pv, defaults, saving = [], 0., 0., 0.
    for (year, node), r in sorted(table.items()):
        require((year, node) in states, "Unreachable node")
        shock, capital, cash, face, mass = states.pop((year, node))
        require(r.exit in (0., 1.) and r.shock == shock and r.saved in c["cash"] and r.promised in c["debt"]
                and r.investment >= 0. and r.owner_flow >= -c["limit"]-1e-12, "Infeasible action")
        residuals.extend([r.capital-capital, r.cash-cash, r.face-face])
        if c["exit"]:
            idx = np.flatnonzero((abs(k-capital) < 1e-12) & (b == face) & (m == cash))
            require(len(idx) == 1, "Action outside grid")
            v, paid = history[int(year)]
            residuals.extend([r.value-v[shock, idx[0]], r.repaid-paid[shock, idx[0]]])
        pv += mass*beta**year*(r.owner_flow+beta*r.terminal)
        if r.exit:
            require(c["exit"], "Unexpected liquidation")
            estate = c["recovery"]*capital+cash
            residuals.extend([r.repaid-min(estate, face), r.owner_flow+r.repaid-estate, r.value-r.owner_flow,
                              r.operating, r.tax, r.investment, r.saved, r.promised, r.proceeds, r.terminal])
            defaults += mass*(estate < face)
            continue
        op = surplus(p, capital, z[shock])-c["fixed"]
        uses = r.owner_flow+r.investment+p["adjustment"]*r.investment**2/2+r.saved+c["fee"]*r.promised
        residuals.extend([r.operating-op, r.tax-c["tax"]*max(op, 0.), r.repaid-face,
                          op+cash+r.proceeds-uses-r.tax-face])
        end = (1-p["depreciation"])*capital+r.investment
        if year == years-1:
            residuals.extend([r.terminal-end*p["salvage"], r.value-r.owner_flow-beta*r.terminal,
                              r.proceeds, r.investment, r.promised, r.saved])
            continue
        require(0 <= end < p["upper"] and abs(end*n/p["upper"]-round(end*n/p["upper"])) < 1e-9,
                "Invalid continuation capital")
        saving += mass*r.saved
        continuation = advance = 0.
        for i, prob in enumerate(trans[shock]):
            key = year+1, node*len(z)+i
            require(key in table, "Missing continuation")
            child = table[key]
            continuation += prob*child.value
            advance += prob*child.repaid
            states[key] = i, end, r.saved, r.promised, mass*prob
        residuals.extend([r.value-r.owner_flow-beta*continuation, r.proceeds-beta*advance, r.terminal])
    require(not states, "Incomplete scenario tree")
    error = max(abs(np.r_[residuals, pv-rows[0].value]))
    require(error < 1e-10, "Budget, credit pricing, optimality or continuation mismatch")
    return dict(name=c["name"], intervals=n, value=rows[0].value, investment=rows[0].investment,
                borrowed=rows[0].promised, default_probability=defaults, expected_total_saved=saving,
                audit_error=error)


def _frame(result):
    data = array(result["rows"], (len(result["rows"]), len(COLUMNS)))
    require(len(data) and tuple(data[0, :2]) == (0., 1.), "Missing initial state")
    return pd.DataFrame(data, columns=COLUMNS)


def verify(p, results):
    reports = []
    require(0 < p["beta"]*p["salvage"] < 1, "Invalid last-year liquidation")
    settings = [(c, n) for c in p["cases"] for n in c["grids"]]
    for (c, n), result in zip(settings, results, strict=True):
        require((result["name"], result["intervals"]) == (c["name"], n), "Grid mismatch")
        rows = list(_frame(result).itertuples(index=False))
        report = _audit(p, c, n, rows)
        if not c["exit"]:
            checks = _ce9_checks(p, c, n, rows)
            require(max(checks[k] for k in ("value_error", "shadow_error", "investment_error"))
                    < 3*p["upper"]/n, "Failed CE9 reduction")
            report.update(checks)
        elif c["name"] == "risky" and n == c["grids"][-1]:
            _, _, (v, order) = _reference(p, c, p["reference_grid"])
            require(order is not None, "Unexpected reference exit")
            gap = abs(v-rows[0].value)
            policy_gap = abs(order[0]-rows[0].investment)
            require(gap < .01 and policy_gap <= p["upper"]/n and order[1:] ==
                    (rows[0].promised, rows[0].saved), "Unstable investment or credit choice")
            require(0 < report["default_probability"] < 1 and report["expected_total_saved"] > 0,
                    "Risk or liquidity branch missing")
            report.update(reference_value=v, reference_value_error=gap, reference_policy_error=policy_gap)
        reports.append(report)
    return reports


def dynamic_firm_study(**runtime):
    p = calibration()
    meta, results = benchmark("dynamic_firm", dict(time="year", amounts="real consumption goods",
                              debt="face due at next decision", values="before owner flow"), p, verify, **runtime)
    meta.update(sample="synthetic", scipy=version("scipy"))
    paths = {(r["name"], r["intervals"]): _frame(r).set_index(["year", "node"]) for r in results}
    return meta, dict(paths=pd.concat(paths, names=["name", "intervals"]).sort_index(),
                      convergence=pd.DataFrame(meta["diagnostics"]).set_index(["name", "intervals"]))
