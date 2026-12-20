from itertools import product

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from qfe_infra.learning import gradients as g


def test_riccati_and_bounded_actions_by_exhaustive_innovations():
    cases = np.array(list(product([-1, 1], repeat=5)))
    gain, exact = g.optimum()
    x = .8*cases[:, 0]
    utility = np.zeros(len(x))
    for t in range(4):
        action = -gain[t]*x
        assert abs(action).max() < 1.
        utility -= (action+.6*x)**2+.15*action**2
        x = .6*x+.4*action+.12*cases[:, t+1]
    utility -= .2*x**2
    assert utility.mean() == pytest.approx(exact)
    data = (torch.from_numpy(.8*cases[:, 0]), torch.from_numpy(.12*cases[:, 1:]), None)
    np.testing.assert_allclose(g.rollout(data, feedback=gain).reward.sum(1), utility)


def test_tanh_density_and_policy_gradients():
    theta = torch.tensor([[-.1, -.3], [.3, -.4]], dtype=g.DTYPE)
    x = torch.tensor([[.5, -.2]], dtype=g.DTYPE)
    z = torch.tensor([[-1.1, .4]], dtype=g.DTYPE)
    dist = torch.distributions.Normal(theta[:, 0]*x, theta[:, 1].exp())
    expected = dist.log_prob(z)-torch.log1p(-z.tanh().square())
    torch.testing.assert_close(g.density(theta, x, z), expected)
    assert max(g.gradient_check().values()) < 1e-8


def test_both_learners_recover_feedback_and_report_entropy():
    threads = torch.get_num_threads()
    before = torch.get_rng_state()
    report, tables = g.gradient_study()
    assert torch.get_num_threads() == threads
    assert torch.equal(before, torch.get_rng_state())
    assert not report["failures"]
    assert len(report["runs"]) == 6
    traces = tables["training"].groupby(["seed", "method"]).interactions
    assert (traces.max() == 4096).all() and (traces.size() == 32).all()
    for run in report["runs"]:
        assert run["violations"] == 0 and run["mean"] > report["zero"]["mean"]
        assert run["regularized"] != run["mean"]
        assert run["median_policy"]["gap"] < .01
        assert run["median_policy"]["mean"] > run["mean"]


def test_failed_seeds_are_retained(monkeypatch):
    def failed(*args):
        raise ArithmeticError("invalid objective")
    monkeypatch.setattr(g, "train", failed)
    report, _ = g.gradient_study()
    assert len(report["failures"]) == 6 and report["runs"] == []
    assert report["seed_sd"] == {"ppo": None, "sac": None}
