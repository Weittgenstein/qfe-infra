"""CE3. Annual continuous-time Huggett and Aiyagari benchmark diagnostics."""
import numpy as np

from .structural import array, benchmark, require


def calibration():
    return dict(alpha=.33, delta=.06, rho=.05, gamma=2., intensity=.3, pseudo_step=100.,
                nodes=[101, 201, 401], steps=[8, 16, 32], horizon=1.,
                value_tol=1e-10, clearing_tol=1e-8, mass_tol=1e-10,
                hjb_tol=1e-8, optimality_tol=1e-7, euler_tol=.05,
                models=[dict(name="huggett", efficiency=[.8, 1.2], bounds=[-1.5, 6.],
                             bracket=[.001, .04999]),
                        dict(name="aiyagari", efficiency=[.5, 1.5], bounds=[0., 40.],
                             bracket=[.01, .04999])])


def _generator(s, da, intensity):
    """Interleaved (asset, earnings) ordering, independent of Julia's block storage."""
    from scipy.sparse import coo_matrix
    i = np.arange(s.size)
    rate = abs(s.ravel())/da
    j = i + 2*np.sign(s.ravel()).astype(int)
    require(((0 <= j) & (j < i.size)).all(), "Infeasible boundary flux")
    data = np.r_[rate, np.full(i.size, intensity), -rate-intensity]
    return coo_matrix((data, (np.tile(i, 3), np.r_[j, i ^ 1, i])), shape=(i.size, i.size)).tocsr()


def _paths(p, paths, n, generator):
    from scipy.sparse.linalg import expm_multiply
    if n != p["nodes"][-1]:
        require(paths == [], "Unexpected transition")
        return []
    initial = np.zeros(2*n)
    initial[:2] = .5
    exact = expm_multiply(p["horizon"] * generator.T, initial)
    diagnostics = []
    for steps, result in zip(p["steps"], paths, strict=True):
        require(result["steps"] == steps, "Incorrect time grid")
        raw = array(result["path"], (steps, 2*n))
        path = raw.reshape(steps, 2, n).transpose(0, 2, 1).reshape(steps, 2*n)
        error = np.diff(np.vstack((initial, path)), axis=0) - p["horizon"]/steps * (generator.T @ path.T).T
        mass_error = np.max(abs(path.sum(axis=1)-1))
        require(path.min() >= -p["mass_tol"] and mass_error < p["mass_tol"]
                and np.max(abs(error)) < p["mass_tol"], "Invalid transient KFE")
        diagnostics.append(dict(steps=steps, l1=sum(abs(path[-1]-exact)), mass_error=mass_error))
    require(all(b["l1"] < a["l1"] for a, b in zip(diagnostics, diagnostics[1:])), "KFE refinement failed")
    return diagnostics


def _check(p, model, n, result):
    require((result["name"], result["n"]) == (model["name"], n), "Incorrect model grid")
    r = float(array(result["rate"], ()))
    require(model["bracket"][0] < r < model["bracket"][1], "Invalid rate")
    a = np.linspace(*model["bounds"], n)
    da = a[1] - a[0]
    rows = array(result["rows"], (2*n, 5))
    require(np.array_equal(rows[:, 0], np.repeat(np.arange(1, n+1), 2))
            and np.array_equal(rows[:, 1], np.tile([1, 2], n)), "Invalid state keys")
    c, v, mass = rows[:, 2:].reshape(n, 2, 3).transpose(2, 0, 1)
    alpha, gamma, intensity = p["alpha"], p["gamma"], p["intensity"]
    k, wage, resources = 0., 1., 1.
    if model["name"] == "aiyagari":
        k = (alpha/(r+p["delta"]))**(1/(1-alpha))
        wage = (1-alpha)*k**alpha
        resources = k**alpha - p["delta"]*k
    y = r*a[:, None] + wage*np.array(model["efficiency"])
    s = y - c
    require(c.min() > 0 and s[0].min() >= -1e-12 and s[-1].max() <= 1e-12, "State constraint failed")
    s[abs(s) < 1e-12] = 0
    generator = _generator(s, da, intensity)
    q = 1 - gamma
    hjb = np.max(abs(p["rho"]*v - c**q/q - (generator @ v.ravel()).reshape(n, 2)))
    require(hjb < p["hjb_tol"], "HJB residual exceeded")
    # In the concave discrete Hamiltonian the optimum is the projection
    # of cash flow onto the interval between the two unconstrained roots.
    slope = np.diff(v, axis=0)/da
    require(slope.min() > 0 and np.diff(slope, axis=0).max() <= 1e-9, "Nonconcave value")
    roots = slope**(-1/gamma)
    lower = np.vstack([np.zeros(2), roots])
    upper = np.vstack([roots, np.full(2, np.inf)])
    # Backward root below the forward root. At the borrowing floor c cannot exceed y.
    optimum = np.clip(y, lower, upper)
    policy_error = np.max(abs(c-optimum))
    require(policy_error < p["optimality_tol"], "Discrete optimality failed")
    mu = c**-gamma
    defect = (p["rho"]-r)*mu - intensity*(mu[:, ::-1]-mu) - s*np.gradient(mu, da, axis=0)
    euler = abs(defect/mu)[1:-1]
    weighted = np.average(euler, weights=mass[1:-1])
    require(weighted < p["euler_tol"], "Interior Euler error exceeded")
    stationary = np.max(abs(generator.T @ mass.ravel()))
    require(mass.min() >= 0 and np.max(abs(mass.sum(axis=0)-.5)) < p["mass_tol"]
            and stationary < p["mass_tol"], "Invalid stationary KFE")
    gap = np.sum(a[:, None]*mass)-k
    goods = np.sum(c*mass)-resources
    require(max(abs(gap), abs(goods)) < p["clearing_tol"], "Market clearing failed")
    return dict(name=model["name"], nodes=n, rate=r, capital=k, wage=wage, hjb=hjb,
                policy_error=policy_error, euler_mean=weighted, euler_max=euler.max(),
                stationary=stationary, lower_mass=mass[0].sum(), upper_mass=mass[-1].sum(),
                asset_gap=gap, goods_gap=goods, time=_paths(p, result["paths"], n, generator))


def verify(p, result):
    grids = [(model, n) for model in p["models"] for n in p["nodes"]]
    stats = [_check(p, model, n, row) for (model, n), row in zip(grids, result, strict=True)]
    for model in p["models"]:
        sample = [x for x in stats if x["name"] == model["name"]]
        rates = np.diff([x["rate"] for x in sample])
        require((np.diff(abs(rates)) < 0).all() and (np.diff([x["euler_mean"] for x in sample]) < 0).all(),
                "Spatial refinement failed")
    return stats


def continuous_study(**runtime):
    return benchmark("continuous", "years, annual intensities, probability mass", calibration(), verify, **runtime)
