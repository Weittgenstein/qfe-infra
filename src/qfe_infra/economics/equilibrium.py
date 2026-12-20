"""CE7A–D. Consumption claim under recursive preferences in a finite Markov economy."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from .structural import array, benchmark, require


def calibration():
    cases = [dict(name=name, gamma=gamma, psi=psi, rho=rho) for name, gamma, psi, rho in (
        ("lucas", 5., .2, 0.), ("additive", 5., .2, .85), ("recursive", 5., 1.5, .85),
        ("risk_aversion", 8., 1.5, .85), ("elasticity", 5., 2., .85), ("iid", 5., 1.5, 0.))]
    return dict(beta=.985, mu=.005, signal=.003, sigma=.017, cases=cases, tol=1e-12, max_iter=10000)


@dataclass(frozen=True)
class Tree:
    """Rows are current states. Columns order next state, then transitory shock (low first)."""
    ratio: np.ndarray
    probability: np.ndarray
    growth: np.ndarray
    gross: np.ndarray
    sdf: np.ndarray

    def mean(self, values):
        return (self.probability*values).sum(axis=1)

    @property
    def safe(self):
        return 1/self.mean(self.sdf)

    def premia(self):
        # Total covariance decomposition conditioning first on persistent news.
        def conditional(x):
            return x.reshape(2, 2, 2).mean(axis=2).repeat(2, axis=1)
        m, r = self.sdf, self.gross
        news = self.mean((conditional(m)-self.mean(m)[:, None])*(conditional(r)-self.mean(r)[:, None]))
        current = self.mean((m-conditional(m))*(r-conditional(r)))
        return dict(total=self.mean(r)-self.safe, news=-self.safe*news, current=-self.safe*current)


def unpack(row):
    data = array(row["rows"], (8, 7))
    require(np.array_equal(data[:, :3], list(product((1, 2), repeat=3))), "Invalid branch keys")
    return Tree(array(row["ratio"], (2,)), *(v.reshape(2, 4) for v in data[:, 3:].T))


def _check(p, case, row):
    beta = p["beta"]
    gamma, psi, rho = (case[k] for k in ("gamma", "psi", "rho"))
    require(row["name"] == case["name"] and type(row["iterations"]) is int
            and 0 < row["iterations"] <= p["max_iter"], "Missing tree or invalid iterations")
    tree = unpack(row)
    z, prob, g, r, m = tree.ratio, tree.probability, tree.growth, tree.gross, tree.sdf
    states = np.array([-1., 1.])
    transition = (1+rho*np.outer(states, states))/2
    log_g = p["mu"] + rho*p["signal"]*states[:, None] + p["sigma"]*np.tile(states, 2)
    require(all(x.min() > 0 for x in (z, prob, g, r, m)) and
            np.max(abs(prob-transition.repeat(2, axis=1)/2)) < 1e-14 and
            np.max(abs(np.log(g)-log_g)) < 1e-14, "Invalid endowment process")
    # Independent recursive-utility representation in units of current consumption.
    a, b = 1-1/psi, 1-gamma
    value = ((1-beta)*(1+z))**(1/a)
    continuation = g*value.repeat(2)
    ce = tree.mean(continuation**b)**(1/b)
    kernel = beta*g**(-1/psi)*(continuation/ce[:, None])**(1/psi-gamma)
    errors = dict(recursion=np.max(abs(value**a-(1-beta)-beta*ce**a)),
                  kernel=np.max(abs(kernel-m)), equity=np.max(abs(tree.mean(m*r)-1)),
                  bond=np.max(abs(tree.mean(m)*tree.safe-1)))
    # Initial resources are one tree including its dividend. Choose one share
    # and zero bonds. Consumption must exhaust dividends again on every branch.
    resale = g*z.repeat(2)
    consumption = z[:, None]*r-resale
    errors["resources"] = np.max(abs(consumption-g))
    pricing = (prob*m*g).reshape(2, 2, 2).sum(axis=2)
    radius = np.max(abs(np.linalg.eigvals(pricing)))
    require(radius < 1, "Bubble or nonfinite fundamental price")
    fundamental = np.linalg.solve(np.eye(2)-pricing, pricing.sum(axis=1))
    errors["fundamental"] = np.max(abs(fundamental-z))
    if psi == 1/gamma:
        A = beta*(prob*g**b).reshape(2, 2, 2).sum(axis=2)
        direct = np.linalg.solve(np.eye(2)-A, A.sum(axis=1))
        errors["additive"] = np.max(abs(direct-z))
        errors["crra_kernel"] = np.max(abs(m-beta*g**(-gamma)))
    premium = tree.premia()
    errors["attribution"] = np.max(abs(premium["total"]-premium["news"]-premium["current"]))
    if rho == 0:
        k = beta*(np.mean(np.exp(p["mu"]+p["sigma"]*states)**b))**(a/b)
        require(0 < k < 1, "No finite iid claim")
        errors["closed_form"] = np.max(abs(z-k/(1-k)))
        errors["iid_news"] = np.max(abs(premium["news"]))
    require(all(v < 1e-8 for v in errors.values()), "Equilibrium residual failed")
    return dict(errors=errors, spectral_radius=radius, iterations=row["iterations"],
                risk_free=tree.safe.tolist(), premia={k: v.tolist() for k, v in premium.items()})


def verify(p, result):
    return {c["name"]: _check(p, c, row) for c, row in zip(p["cases"], result, strict=True)}


def tree_study(*, shock_parameters=None, **runtime):
    p = calibration()
    if shock_parameters is not None:
        rho, sigma = array(shock_parameters, (2,))
        require(0 <= rho < 1 and 0 < sigma < 1, "Invalid shock calibration")
        base = next(case for case in p["cases"] if case["name"] == "recursive")
        p.update(sigma=sigma, cases=[dict(base, rho=rho, name="estimated")])
    units = dict(time="quarter", growth="gross consumption", returns="gross real",
                 ratio="ex-dividend price / consumption", supply=dict(tree=1, bond=0))
    report, result = benchmark("equilibrium", units, p, verify, **runtime)
    return report, {row["name"]: unpack(row) for row in result}


def tree_table(trees):
    rows = []
    for name, tree in trees.items():
        for i, j, e in product(range(2), repeat=3):
            k = 2*j+e
            rows.append(dict(model=name, state=i, next_state=j, transitory=e, ratio=tree.ratio[i],
                             probability=tree.probability[i, k], growth=tree.growth[i, k],
                             gross=tree.gross[i, k], safe=tree.safe[i], sdf=tree.sdf[i, k]))
    return pd.DataFrame(rows).set_index(["model", "state", "next_state", "transitory"])
