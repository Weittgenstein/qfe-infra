"""CE4. Matched quarterly deterministic perturbations around two stationary equilibria."""
import numpy as np

from .structural import array, benchmark, require


def calibration():
    return dict(beta=.99, alpha=.33, delta=.025, sigma=1., frisch_inverse=1.,
                elasticity=6., cost=100., phi_pi=1.5, phi_y=.125,
                tfp=.01, rho_z=.9, monetary=.0025, rho_m=.5, horizon=400, tol=1e-12)


def _nk(p):
    s = p["sigma"]
    kappa = (p["elasticity"]-1)/p["cost"]*(s+p["frisch_inverse"])
    return (np.array([[s+p["phi_y"], p["phi_pi"]], [-kappa, 1.]]),
            np.array([[s, 1.], [0., p["beta"]]]))


def _rbc(p):
    b, a, d = p["beta"], p["alpha"], p["delta"]
    yk = (1/b-1+d)/a
    k = yk**(1/(a-1))
    steady = dict(capital=k, output=k*yk, consumption=k*(yk-d), gross=1/b)
    B, eta = 1/(yk-d), b*a*yk
    return steady, B/b, B, yk*B, eta


def determinacy(p):
    """Count unstable roots per jump variable. Unit roots fail closed."""
    _, A, B, _, eta = _rbc(p)
    roots = np.roots([B, -A-B+eta*(p["alpha"]-1), A])
    lhs, rhs = _nk(p)
    nk = np.linalg.eigvals(np.linalg.solve(rhs, lhs))
    def classify(values, jumps):
        moduli = sorted(float(abs(x)) for x in values)
        determinate = min(abs(x-1) for x in moduli) > 1e-8 and sum(x > 1 for x in moduli) == jumps
        return dict(moduli=moduli, jumps=jumps, determinate=determinate)
    return dict(rbc=classify(roots, 1), nk=classify(nk, 2))


def _linear(p, name, shock):
    """Infinite-horizon reference, independent of the finite-horizon Julia solvers."""
    if name == "nk":
        lhs, rhs = _nk(p)
        y, pi = np.linalg.solve(lhs-p["rho_m"]*rhs, [-1., 0.])[:, None]*shock
        rate = p["phi_pi"]*pi+p["phi_y"]*y+shock
        return np.column_stack([y, y, pi, rate])
    _, A, B, D, eta = _rbc(p)
    a, rho = p["alpha"], p["rho_z"]
    middle = -B-A+eta*(a-1)
    stable = min(np.roots([B, middle, A]))
    impact = -(D*(1-rho)+eta*rho)/(middle+B*(rho+stable))
    k = np.zeros(len(shock)+1)
    for i, z in enumerate(shock):
        k[i+1] = stable*k[i]+impact*z
    c = A*k[:-1]-B*k[1:]+D*shock
    return np.column_stack([k[:-1], shock+a*k[:-1], c, eta*(shock+(a-1)*k[:-1])])


def _nonlinear(p, name, shock, rows):
    b = p["beta"]
    if name == "rbc":
        steady = _rbc(p)[0]
        capital, y, c, gross = (np.exp(rows)*list(steady.values())).T
        a, d = p["alpha"], p["delta"]
        conditions = [
            capital[0]-steady["capital"], y-np.exp(shock)*capital**a,
            y+(1-d)*capital-c-np.r_[capital[1:], steady["capital"]],
            gross-(1-d+a*y/capital), c[1:]/c[:-1]-b*gross[1:]]
    else:
        s, f = p["sigma"], p["cost"]
        y, c, pi, rate = np.exp(rows).T
        future_c, future_y, future_pi = [np.r_[x[1:], 1.] for x in (c, y, pi)]
        conditions = [
            c-y*(1-f/2*(pi-1)**2),
            (future_c/c)**s-rate/future_pi,
            rate-pi**p["phi_pi"]*y**p["phi_y"]*np.exp(shock),
            pi*(pi-1)-(p["elasticity"]-1)/f*(c**s*y**p["frisch_inverse"]-1)
            -b*(c/future_c)**s*future_y/y*future_pi*(future_pi-1)]
    return float(max(np.max(np.abs(x)) for x in conditions))


def _verify(p, result):
    roots = determinacy(p)
    require(all(d["determinate"] for d in roots.values()), "Indeterminate equilibrium")
    steady = _rbc(p)[0]
    require(set(result["steady"]) == set(steady)
            and all(abs(result["steady"][k]-v) < 1e-11 for k, v in steady.items()), "RBC steady state")
    expected = {(name, scale, linear) for name in roots for scale in (1., .5) for linear in (True, False)}
    paths = {}
    for path in result["paths"]:
        key = name, scale, linear = path["name"], path["scale"], path["linear"]
        require(type(linear) is bool and key in expected and key not in paths, "Unexpected perturbation")
        data = array(path["rows"], (p["horizon"], 6))
        t = np.arange(len(data))
        shock = scale*(p["tfp"]*p["rho_z"]**t if name == "rbc" else p["monetary"]*p["rho_m"]**t)
        require(np.array_equal(data[:, 0], t) and np.max(abs(data[:, 1]-shock)) < 1e-14, "Shock mismatch")
        rows = paths[key] = data[:, 2:]
        if linear:
            error = float(np.max(abs(rows-_linear(p, name, shock))))
            require(error < 1e-8, "Linear policy mismatch")
            field = "linear_sup"
        else:
            error = _nonlinear(p, name, shock, rows)
            require(error < 1e-10, "Nonlinear equation residual")
            field = "equations_sup"
        roots[name][field] = max(error, roots[name].get(field, 0.))
    require(paths.keys() == expected, "Missing perturbation")
    for name, diagnostics in roots.items():
        errors = [float(np.max(abs(paths[name, s, True]-paths[name, s, False]))) for s in (1., .5)]
        require(0 < errors[1] < errors[0] and 3.7 < errors[0]/errors[1] < 4.3, "Non-quadratic error")
        diagnostics.update(full_error=errors[0], half_error=errors[1], ratio=errors[0]/errors[1])
    return roots


def dsge_study(**runtime):
    return benchmark("dsge", dict(time="quarter", paths="log deviations", rates="log gross per quarter"),
                     calibration(), _verify, **runtime)
