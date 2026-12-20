from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
from scipy.stats import multivariate_normal, norm

from qfe_infra.economics.estimation import Grid, Posterior, fit_prefixes
from qfe_infra.economics.julia_bridge import DEPOT
from qfe_infra.economics.measurement import System


GRID = Grid(.8, .001, .04, .6, .01, 16, 32)
MODELS = [System(np.array([[r]]), np.ones(1), np.array([[1/(1-r*r)]]), np.ones(1), .2, .01, r)
          for r in GRID.rhos]


def test_exact_two_observation_posterior():
    y = [.2, .22]
    estimates = next(fit_prefixes(GRID, MODELS, y, [2]))
    rho, sigma = GRID.rhos, GRID.sds
    for prior, fit in estimates.items():
        density = np.empty_like(fit.mass)
        for i, r in enumerate(rho):
            for j, s in enumerate(sigma):
                cov = s*s/(1-r*r)*np.array([[1, r], [r, 1]]) + np.eye(2)*.01**2
                density[i, j] = multivariate_normal.pdf(y, mean=[.2]*2, cov=cov)
        weights = np.ones_like(density)
        if prior == "regularized":
            weights *= norm.pdf(rho[:, None], .6, .15)*norm.pdf(np.log(sigma), np.log(.01), .5)
        weights[:, [0, -1]] /= 2
        weights[[0, -1]] /= 2
        posterior = weights*density
        np.testing.assert_allclose(fit.mass, posterior/posterior.sum(), atol=1e-14)
        assert fit.summary["log_evidence"] == pytest.approx(np.log(posterior.sum()/weights.sum()))
        assert fit.cdf(fit.quantile(.95)) == pytest.approx(.95)
        assert fit.summary["rho"] == pytest.approx(np.sum(posterior*rho[:, None])/posterior.sum())


def test_prefix_predictive_density_equals_evidence_increment():
    y = [.19, .2, .22, .18, .24]
    short, full = list(fit_prefixes(GRID, MODELS, y, [4, 5]))
    other = next(fit_prefixes(GRID, MODELS, y[:-1]+[100], [4]))
    for prior, fit in short.items():
        assert fit.summary == other[prior].summary
        predicted = norm.pdf(y[-1], fit.means, np.sqrt(fit.variances))
        increment = full[prior].summary["log_evidence"] - fit.summary["log_evidence"]
        assert np.log(np.sum(fit.mass*predicted)) == pytest.approx(increment)
        assert fit.summary["sd_p05"] < fit.summary["sd_p95"]


def test_lognormal_mixture_in_original_units():
    posterior = Posterior({}, np.array([.2, .8]), np.array([0., 10.]), np.array([25., 100.]))
    expected = 100*(.2*np.exp(.00125)+.8*np.exp(.105)-1)
    assert posterior.gdp_forecast() == pytest.approx(expected)
    assert posterior.quantile(.95) > 20
    with pytest.raises(ValueError):
        posterior.quantile(1.)


@pytest.mark.parametrize("stops", [[0], [-1], [1, 1], [2, 1], [1.5], [3], []])
def test_require_valid_stops(stops):
    with pytest.raises(ValueError, match="prefix"):
        next(fit_prefixes(GRID, MODELS, [0, 0], stops))


def test_reject_misalignment_and_bad_grids():
    with pytest.raises(ValueError, match="mismatch"):
        next(fit_prefixes(GRID, MODELS[::-1], [0], [1]))
    with pytest.raises(ValueError, match="grid"):
        replace(GRID, rho_steps=5)
    with pytest.raises(ValueError, match="finer"):
        next(fit_prefixes(replace(GRID, scale_steps=4), MODELS, [.23]*12, [12]))


def test_recovery_cli(tmp_path):
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    call = subprocess.run([sys.executable, "examples/structural_estimation.py", "--output-dir", str(tmp_path)],
                          check=True, capture_output=True, text=True)
    path = Path(call.stdout.strip())
    report = json.loads(path.read_text())
    assert report["kind"] == "synthetic"
    assert min(report["hank_min_moment_slopes"].values()) > .7
    values = pd.read_csv(path.parent/"observations.csv")
    assert len(values) == 5*320
    fits = pd.read_csv(path.parent/"recovery.csv")
    assert len(fits) == 20 and set(fits.model) == {"rbc", "hank_1", "hank_2"}
    long = fits.loc[fits.n == 320]
    assert long.rho_abs_error.max() < .15 and long.sd_relative_error.max() < .2
    assert long.effective_cells.min() > 10
    assert fits.refinement_rho.max() < .005
    assert fits.refinement_relative_sd.max() < .015
    shift = fits.pivot(index=["model", "seed", "n"], columns="prior", values="rho")
    assert abs(shift.flat-shift.regularized).max() > .2
    checks = pd.read_csv(path.parent/"conditioning.csv")
    assert checks.log_likelihood.max() < 1e-9
