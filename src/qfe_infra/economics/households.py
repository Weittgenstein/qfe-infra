"""CE2. Log utility and two persistent efficiency states, one period per year."""
import numpy as np

from .structural import array, benchmark, require


def calibration():
    grids = [dict(name="quantecon", assets=np.linspace(1e-10, 12.5, 100).tolist(),
                  efficiency=[.1, 1.], methods=["vfi"])]
    for n in (201, 401):
        grids.append(dict(name=f"lab{n}", assets=(40*np.linspace(0, 1, n)**2).tolist(),
                          efficiency=[.1/.55, 1/.55], methods=["vfi", "egm"]))
    return dict(alpha=.33, beta=.96, delta=.05, transition=[[.9, .1], [.1, .9]],
                tol=1e-10, mass_tol=1e-12, root_tol=1e-7, bracket=[6., 13.], grids=grids)


def _prices(p, grid, k):
    a, z = np.array(grid["assets"]), np.array(grid["efficiency"])
    r = p["alpha"]*k**(p["alpha"]-1)-p["delta"]
    wage = (1-p["alpha"])*k**p["alpha"]
    return a, r, wage, np.add.outer((1+r)*a, wage*z)


def _project(a, saving, transition):
    """Construct a row-stochastic joint transition, asset index first."""
    from scipy.sparse import coo_matrix
    n = saving.size
    low = np.clip(np.searchsorted(a, saving)-1, 0, len(a)-2)
    w = (saving-a[low])/(a[low+1]-a[low])
    ix = (2*low.ravel())[:, None]+np.arange(4)
    probs = np.repeat(np.column_stack((1-w.ravel(), w.ravel())), 2, axis=1)
    probs *= np.tile(transition, (n//2, 2))
    return coo_matrix((probs.ravel(), (np.repeat(np.arange(n), 4), ix.ravel())), shape=(n, n)).tocsr()


def _stationary(matrix):
    from scipy.sparse import eye, vstack
    from scipy.sparse.linalg import spsolve
    n = matrix.shape[0]
    system = vstack([(matrix.T-eye(n)).tocsr()[:-1], np.ones((1, n))], format="csc")
    m = spsolve(system, np.eye(1, n, n-1).ravel())
    require(np.isfinite(m).all() and m.min() >= -1e-10, "Non-unique or invalid stationary law")
    return m.reshape(-1, 2)


def _reference(p, grid, k):
    """Exhaustive grid maximization or direct inversion with NumPy interpolation."""
    a, r, _, cash = _prices(p, grid, k)
    P, beta = np.array(p["transition"]), p["beta"]
    if grid["name"] == "quantecon":
        u = cash[:, :, None]-a
        with np.errstate(divide="ignore"):
            u = np.log(np.maximum(u, 0))
        v = np.zeros_like(cash)
        for _ in range(1500):
            options = u+beta*(P @ v.T)
            new = options.max(axis=-1)
            if np.max(abs(new-v)) < 1e-11:
                saving = a[options.argmax(axis=-1)]
                break
            v = new
        else:
            raise ArithmeticError("Python VFI failed")
    else:
        c = cash.copy()
        for _ in range(1500):
            resources = a[:, None]+1/(beta*(1+r)*((1/c) @ P.T))
            saving = np.column_stack([np.interp(x, y, a) for x, y in zip(cash.T, resources.T)])
            new = cash-saving
            if np.max(abs(new-c)) < 1e-11:
                break
            c = new
        else:
            raise ArithmeticError("Python EGM failed")
    mass = _stationary(_project(a, saving, P))
    return saving, mass, float(a @ mass.sum(axis=1)-k)


def _bellman(a, cash, ev, continuous):
    # For a linear continuation segment with slope d, the interior choice is cash - 1/d.
    values = []
    for resources, continuation in zip(cash.T, ev.T):
        x = resources[:, None]
        if continuous:
            slopes = np.diff(continuation)/np.diff(a)
            require(np.all(slopes > 0), "Non-increasing continuation value")
            choice = np.clip(x-1/slopes, a[:-1], a[1:])
            future = continuation[:-1]+slopes*(choice-a[:-1])
        else:
            choice, future = a, continuation
        with np.errstate(divide="ignore"):
            values.append((np.log(np.maximum(x-choice, 0))+future).max(axis=1))
    return np.column_stack(values)


def _check(p, grid, result):
    k = result["k"]
    a, r, wage, cash = _prices(p, grid, k)
    P, beta = np.asarray(p["transition"]), p["beta"]
    continuous = result["method"] == "egm"
    require(result["low"] <= k <= result["high"] and result["high"]-result["low"] < p["root_tol"]
            and result["gl"] >= 0 >= result["gh"], "Missing equilibrium bracket")
    require(abs(r-result["r"]) < 1e-12 and abs(wage-result["wage"]) < 1e-12, "Firm FOCs")
    rows = array(result["rows"], (cash.size, 5))
    require(np.array_equal(rows[:, :2], np.indices(cash.shape).reshape(2, -1).T+1), "State keys")
    saving, value, mass = rows[:, 2:].T.reshape(3, *cash.shape)
    consumption = cash-saving
    require(saving.min() >= a[0] and saving.max() <= a[-1] and consumption.min() > 0
            and np.min(np.diff(saving, axis=0)) >= -1e-12, "Infeasible policy")
    if not continuous:
        require(np.isin(saving, a).all(), "Off-grid VFI policy")
    matrix = _project(a, saving, P)
    law_error = np.linalg.norm(matrix.T @ mass.ravel()-mass.ravel(), 1)
    require(mass.min() >= 0 and abs(mass.sum()-1) < 1e-10 and law_error < 2e-12, "Stationary mass")
    require(np.max(abs(mass-_stationary(matrix))) < 1e-8, "Stationary reference")
    eval_error = np.max(abs(value.ravel()-np.log(consumption.ravel())-beta*(matrix @ value.ravel())))
    bellman = np.max(abs(value-_bellman(a, cash, beta*(value @ P.T), continuous)))
    require(eval_error < 2e-10 and bellman < (5e-3 if continuous else 2e-10), "Bellman residual")
    supply = a @ mass.sum(axis=1)
    gap = supply-k
    require(abs(supply-result["supply"]) < 1e-9 and abs(gap) < (1e-6 if continuous else .05),
            "Capital market residual")
    metrics = dict(bellman_sup=bellman, evaluation_sup=eval_error, stationarity_l1=law_error,
                   capital_gap=gap, upper_mass=mass[-1].sum(), borrowing_mass=mass[0].sum())
    if grid["name"] != "quantecon":
        goods = np.sum(consumption*mass)+p["delta"]*k-k**p["alpha"]
        require(abs(goods-r*gap) < 1e-9 and metrics["upper_mass"] < 1e-6, "Resources or truncation")
        metrics["goods_gap"] = goods
    if continuous:
        # Euler inequality at the borrowing limit. Interpolate tomorrow's consumption.
        expected = sum(np.interp(saving, a, 1/consumption[:, j])*P[:, j] for j in range(2))
        euler = 1-beta*(1+r)*consumption*expected
        error = np.where(saving <= 1e-12, np.minimum(euler, 0), euler)
        metrics["euler_sup"] = np.max(abs(error))
        require(metrics["euler_sup"] < .02, "Euler residual")
    return metrics, saving, mass


def _verify(p, results):
    from scipy import __version__
    from scipy.optimize import brentq
    expected = [(g, m) for g in p["grids"] for m in g["methods"]]
    require(len(results) == len(expected), "Missing household solves")
    report = {"scipy": __version__}
    for (g, method), result in zip(expected, results):
        name = g["name"]
        require((name, method) == (result["grid"], result["method"]), "Unexpected household solve")
        metrics, saving, mass = _check(p, g, result)
        report[f"{name}_{method}"] = metrics
        if name == "quantecon":
            ref, law, gap = _reference(p, g, result["k"])
            require((p != calibration() or abs(result["k"]-7.4178) < .001)
                    and np.max(abs(ref-saving)) < 1e-10
                    and np.max(abs(law-mass)) < 1e-8 and abs(gap-metrics["capital_gap"]) < 1e-8,
                    "QuantEcon replication")
        elif method == "vfi":
            discrete = result, saving, mass
        else:
            vfi, policy, distribution = discrete
            metrics.update(method_rate_gap=abs(vfi["r"]-result["r"]),
                           policy_gap_sup=np.max(abs(saving-policy)),
                           wealth_cdf_gap=np.max(abs(np.cumsum((mass-distribution).sum(axis=1)))))
            require(metrics["policy_gap_sup"] < .5 and metrics["method_rate_gap"] < .001
                    and metrics["wealth_cdf_gap"] < .1, "VFI and EGM disagreement")
            if name == "lab201":
                root = brentq(lambda k: _reference(p, g, k)[2], *p["bracket"], xtol=1e-10)
                ref, law, _ = _reference(p, g, result["k"])
                metrics.update(python_capital=root, python_rate=_prices(p, g, root)[1])
                require(abs(root-result["k"]) < 1e-6 and abs(metrics["python_rate"]-result["r"]) < 1e-8
                        and np.max(abs(ref-saving)) < 1e-7 and np.max(abs(law-mass)) < 1e-8,
                        "Python clearing reference")
    return report


def household_study(**runtime):
    """Return verified diagnostics and keyed policy, value and probability tables."""
    return benchmark("households", dict(time="year", rate="net decimal", assets="goods", law="mass"),
                     calibration(), _verify, **runtime)
