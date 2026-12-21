import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics.us_survey import combine, survey_statistics
from qfe_infra.research.labels import terminal_returns
from qfe_infra.universe import MarketPanel


def test_unequal_implicates_and_multiplier_variance():
    households = pd.DataFrame([
        dict(YY1=h, Y1=h*10+i, WGT=h, AGE=20+h*10, NORMINC=h**2, ASSET=h*4, DEBT=1,
             NETWORTH=4*h-1, LIQ=h+i, RETQLIQ=h, HDEBT=1)
        for h in range(1, 6) for i in range(1, 6)])
    w = pd.DataFrame([[2, 1], [2, 1], [1, 1], [1, 1], [1, 1]], index=range(1, 6))
    r = survey_statistics(households.sample(frac=1, random_state=15), w.iloc[::-1])
    assert r["moments"]["median_liquid"] == 7.
    assert r["moments"]["liquid"] == pytest.approx(55/15+3)
    u = r["uncertainty"]
    j = u["order"].index("liquid")
    assert u["imputation"][j][j] == pytest.approx(3.)
    assert u["sampling"][j][j] == pytest.approx((18/7-3)**2/2)
    assert u["se"]["liquid"]**2 == pytest.approx(u["sampling"][j][j]+3.)
    with pytest.raises(ValueError):
        survey_statistics(households.iloc[:-1], w)
    with pytest.raises(ValueError):
        survey_statistics(households, w*0)
    with pytest.raises(ValueError):
        combine([[0], [2]], [[1, 2], [3, 4]])


def test_exit_and_late_terms_with_a_split(make_config):
    config = make_config(opens=[11, 100, 49, 50, 52, 54])
    p = config.csv_dir/"AAPL.csv"
    bars = pd.read_csv(p)
    bars["div_cash"] = [0, 9, 2, 0, 0, 0]
    bars["split_factor"] = [1, 3, 2, 1, 1, 1]
    bars.loc[3:, "volume"] = 0
    bars.to_csv(p, index=False)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    d = panel.sessions
    event = ("AAPL", d[3], d[4], 60.)
    early, _ = terminal_returns(panel, [event], (2,), as_of=d[3])
    assert np.isnan(early.iloc[0, 0])
    late, reasons = terminal_returns(panel, [event], (2, 3), as_of=d[4])
    assert late.iloc[0].tolist() == pytest.approx([.22, .22])
    assert reasons.iloc[0].tolist() == ["cash exit"]*2
    zero, _ = terminal_returns(panel, [(*event[:3], 0.)], (2,), as_of=d[4])
    assert zero.iloc[0, 0] == pytest.approx(-.98)
    missing, why = terminal_returns(panel, [(*event[:3], None)], (2,), as_of=d[4])
    assert np.isnan(missing.iloc[0, 0]) and why.iloc[0, 0] == "unknown payout"
    with pytest.raises(ValueError, match="one visible"):
        terminal_returns(panel, [event, event], (2,), as_of=d[4])
