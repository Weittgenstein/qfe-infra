"""Cross-check random tastes, finite participation and nested financing grids."""
from importlib.util import find_spec
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad_vec
from scipy.optimize import minimize, root

from examples.professional_io import product_study
from qfe_infra.economics import dynamic_firm, finance_grid, mixed_demand as io
from qfe_infra.economics.julia_bridge import DEPOT
from qfe_infra.economics.production_pricing import production_pricing_study, replicate_claim


Q = np.array([1.6, 1.7, 2.1])
X = np.array([1., -1.2, .85])
C = np.array([.7, 1.2, 1.])
PRICE = np.array([1.6, 2., 2.2])
COEF = dict(sensitivity=1.25, dispersion=.65)
IV = ("cost_shift", "peer_shift", "other_shift")
EXCLUSION = "Matched opposite innovations by product and cost vector."


def _integrate(delta, dispersion):
    def pdf(z):
        exp = np.exp(delta+dispersion*z*X)
        return np.exp(-.5*z**2)*exp/(1+exp.sum())/np.sqrt(2*np.pi)
    return quad_vec(pdf, -12., 12., epsabs=1e-13, epsrel=1e-13)[0]


def test_shares_jacobians_and_implicit_taste_derivative():
    delta = Q-1.25*PRICE
    observed, jac = io.mixed_shares(Q, X, PRICE, **COEF, nodes=51)
    np.testing.assert_allclose(observed, _integrate(delta, .65), atol=1e-12, rtol=0)
    h = 1e-5
    numeric = np.column_stack([(_integrate(delta-1.25*dx, .65)-_integrate(delta+1.25*dx, .65))/(2*h)
                               for dx in np.eye(3)*h])
    np.testing.assert_allclose(jac, numeric, atol=1e-10, rtol=0)

    def invert(sigma):
        result = root(lambda d: _integrate(d, sigma)-observed, delta)
        assert result.success
        return result.x

    _, _, slope = io._demand(delta, X, 1.25, .65, io._rule(51), invert=True)
    np.testing.assert_allclose(slope, (invert(.65+h)-invert(.65-h))/(2*h), atol=1e-8, rtol=0)


def test_pricing_against_unilateral_profit_maximization():
    owners = np.array(["A", "A", "B"])
    eq = io.mixed_bertrand(Q, X, C, owners, **COEF)
    assert eq["largest_owner_curvature"] < 0 and eq["max_first_order_error"] < 1e-9
    for firm in ("A", "B"):
        owned = owners == firm

        def loss(offers):
            p = eq["prices"].copy()
            p[owned] = offers
            return -(offers-C[owned]) @ _integrate(Q-1.25*p, .65)[owned]

        best = minimize(loss, C[owned]+.1, method="BFGS")
        assert best.success
        np.testing.assert_allclose(best.x, eq["prices"][owned], rtol=0, atol=1e-4)


def test_two_stage_entry_exit_multiplicity_and_costs():
    report, tables = product_study(False)
    assert report["homogeneous_error"] < 1e-10 and not report["fits"]
    assert report["pure_equilibria"] == {"7000": [(True, False, False)],
                                          "10000": [(True, False, True), (True, True, False)],
                                          "16000": [(True, True, True)]}
    data = tables["synthetic"].query("market_ids == 0")
    game = tables["participation"].loc[10000]
    pay = {(r.active, r.firm): r.payoff for r in game.itertuples()}
    assert len(pay) == 24
    for r in game.itertuples():
        if not r.operates:
            assert r.payoff == 0.
        other = list(r.active)
        j = "ABC".index(r.firm)
        other[j] = not other[j]
        assert r.deviation == pytest.approx(pay[tuple(other), r.firm]-r.payoff)
    for firm, costs in (("A", 650), ("B", 1200), ("C", 1000)):
        own = data[data.firm_ids == firm]
        gross = (own.prices-own.truth_cost) @ own.shares
        assert pay[(True, True, True), firm] == pytest.approx(10000*gross-costs)
    assert (tables["ownership"].merged > tables["ownership"].base).all()


@pytest.mark.parametrize("name,value", [("sensitivity", True), ("sensitivity", np.inf),
                                        ("sensitivity", 0), ("dispersion", -.001), ("nodes", 1)])
def test_invalid_demand(name, value):
    with pytest.raises(ValueError):
        io.mixed_shares(Q, X, PRICE, **{**COEF, name: value})


def test_invalid_ownership_and_entry_costs():
    with pytest.raises(ValueError, match="ownership"):
        io.mixed_bertrand(Q, X, C, ["", "A", "B"], **COEF)
    with pytest.raises(ValueError, match="costs"):
        io.participation(Q, X, C, ["A", "A", "B"], market_size=100, fixed=dict(A=1, B=2),
                         entry=dict(A=-1, B=0), incumbents=["A"], **COEF)


@pytest.fixture(scope="module")
def markets():
    return io.paired_markets().sample(frac=1., random_state=301).reset_index(drop=True)


def test_instrument_balance_and_optional_pyblp_recovery(markets):
    xi = markets.truth_quality-markets.groupby("product_ids").truth_quality.transform("mean")
    assert np.max(abs(markets[list(IV)].T @ xi)) < 1e-12
    assert abs(markets.prices @ xi) > .1
    supplied = markets.drop(columns=["truth_cost", "truth_quality"])
    if find_spec("pyblp") is None:
        with pytest.raises(ModuleNotFoundError, match="pyblp"):
            io.estimate_demand(supplied, instruments=IV, exclusion=EXCLUSION)
        return
    report, fitted, sub = io.estimate_demand(supplied, instruments=IV, exclusion=EXCLUSION)
    assert report["partial_r_squared"] == pytest.approx(.96213493)
    assert report["max_error"] < 1e-10 and report["iv_error"] < 1e-10
    assert report["sensitivity"] == pytest.approx(1.25, abs=1e-6)
    assert report["dispersion"] == pytest.approx(.65, abs=1e-6)
    np.testing.assert_allclose(fitted.cost, markets.truth_cost, rtol=0, atol=1e-6)
    np.testing.assert_allclose(fitted.quality, markets.truth_quality, rtol=0, atol=1e-6)
    assert len(sub) == 512
    np.testing.assert_allclose(sub.groupby(["market", "source"]).diversion.sum(), 1.)
    row = sub.query("market == 0 and source == 'P0'").set_index("recipient")
    assert row.loc["P0", "elasticity"] == pytest.approx(-1.86765113)
    assert row.loc["P0", "diversion"] == pytest.approx(.54938848)
    assert row.loc["P1", "diversion"] > 1.5*row.loc["P2", "diversion"]


def test_reject_singular_weak_missing_and_unjustified_instruments(markets):
    def estimate(data, iv=IV, **kwargs):
        io.estimate_demand(data, instruments=iv, exclusion=EXCLUSION, **kwargs)

    with pytest.raises(ValueError, match="exclusion"):
        io.estimate_demand(markets, instruments=IV, exclusion=" ")
    with pytest.raises(ValueError, match="instruments"):
        estimate(markets, iv=IV[:1])
    with pytest.raises(ValueError, match="Dependent"):
        estimate(markets.assign(peer_shift=markets.cost_shift))
    with pytest.raises(ValueError, match="Weak"):
        estimate(markets, min_partial=.999)
    with pytest.raises(ValueError, match="price variation"):
        estimate(markets.assign(prices=1.))
    with pytest.raises(ValueError, match="duplicate"):
        estimate(pd.concat([markets, markets.iloc[:1]]))
    with pytest.raises(ValueError, match="share"):
        estimate(markets.assign(shares=.25))
    with pytest.raises(ValueError, match="taste"):
        estimate(markets.assign(taste=0.))


@pytest.mark.parametrize("args", [dict(intervals=3), dict(recovery=(.15, .15)), dict(recovery=(True,)),
                                  dict(recovery=()), dict(recovery=(1.2,))])
def test_invalid_financing_calibration(args):
    with pytest.raises(ValueError):
        finance_grid.financial_refinement(**args)


def test_lender_cross_check_includes_off_policy_states():
    p = dynamic_firm.calibration()
    case = p["cases"][2]
    (k, b, m), history, _ = dynamic_firm._reference(p, case, 20)
    paid = history[1][1]
    schedule = np.column_stack([k, b, m, p["beta"]*(np.array([.15, .85]) @ paid), paid.T])
    loans, _ = finance_grid._common_loans(p, case, 20, 10, case, schedule)
    assert len(loans) == 44
    schedule[8, 3] += .01  # Not on the coarser grid.
    with pytest.raises(ValueError, match="lender"):
        finance_grid._common_loans(p, case, 20, 10, case, schedule)


JULIA = pytest.mark.skipif(not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir(),
                           reason="CE1 Julia environment required")


@JULIA
def test_nested_loans_and_equity_change_on_joint_refinement():
    _, tables = finance_grid.financial_refinement(intervals=40, recovery=(.15, .28))
    report, loans = tables["convergence"], tables["loans"]
    assert len(report) == 10 and set(report.common_loans) == {164}
    assert max(report.credit_error.max(), report.audit_error.max()) < 1e-12
    np.testing.assert_allclose(loans.unit_price, .95*(.15*loans.paid_low+.85*loans.paid_high)/loans.face)
    assert loans.unit_price.between(0., .95+1e-12).all()
    assert not (loans.feasible & (loans.capital < .44)).any()
    base, joint = report.loc["base_0"], report.loc["joint_0"]
    assert base.borrowed == .2 and joint.borrowed == .45
    assert base.default_probability == pytest.approx(.06075)
    assert joint.default_probability == pytest.approx(.169125)
    assert joint.value > base.value and report.loc["debt_0", "borrowed"] == .45
    a, b = loans.loc["base_0"], loans.loc["joint_0"]
    gap = abs(a.unit_price-b.unit_price)
    assert joint.loan_change == pytest.approx(gap.max()) and joint.loan_change > .1
    assert joint.default_changes == ((a.default_low != b.default_low) |
                                     (a.default_high != b.default_high)).sum() > 0
    assert joint.access_changes == 0 and gap.loc[a.feasible].max() < 1e-12


@JULIA
def test_bond_only_market_fails_to_span_the_risky_production_claim():
    _, data = production_pricing_study()
    tree = data["equilibria"].loc["risky"]
    observed = tree.drop(columns=["claim", "sdf", "probability"])
    check = replicate_claim(observed)
    assert check["spanned"] and check["price"] == pytest.approx(tree.claim[0])
    incomplete = replicate_claim(observed.drop(columns=["stock"]), stock=False)
    assert not incomplete["spanned"] and incomplete["price"] is None
    assert incomplete["failed_node"] == 2
    assert incomplete["error"] == pytest.approx(abs(tree.payment[6]-tree.payment[5])/2)
    assert replicate_claim(data["equilibria"].loc["flat"], stock=False)["spanned"]
    with pytest.raises(ValueError, match="order"):
        replicate_claim(observed.assign(parent=0))
