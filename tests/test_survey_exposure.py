from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from examples.public_surveys import SCF, PINS
from examples.survey_exposure import main
from qfe_infra.economics.survey_exposure import survey_exposure


def frame():
    return pd.DataFrame([
        dict(YY1=h, Y1=10*h+i, WGT=i if h == 6 else 1, NWCAT=min(h, 5),
             ASSET=100*h, DEBT=110, NETWORTH=100*h-110, HEQUITY=1, HDEBT=1,
             LIQ=10*h, CCBAL=10, HELOC=5, STOCKS=h, EQUITY=10*h+i)
        for h in range(1, 7) for i in range(1, 6)])


def zipped(data):
    raw = BytesIO()
    with ZipFile(raw, "w") as z:
        z.writestr("SCFP2022.csv", data.to_csv(index=False))
    return raw.getvalue()


def run(data, rate=.01, change=-.10):
    with ZipFile(BytesIO(zipped(data))) as archive:
        return survey_exposure(archive, rate_change=rate, equity_return=change)


def test_group_weights_and_imputation_contributions():
    report, tables = run(frame())
    groups, rows = tables["wealth"], tables["implicates"]
    assert report["households"] == 6
    assert rows.loc[(1, "1"), "marked_networth"] == pytest.approx(-11.1)
    assert groups.at["1", "rate_cashflow"] == pytest.approx(-.05)
    assert groups.at["5", "rate_cashflow"] > 0
    assert groups.at["5", "all_debt_cashflow"] < 0
    assert groups.loc["all", "rate_loss_share"] == pytest.approx(sum(1/(5+i) for i in range(1, 6))/5)
    direct = sum((15 + i*6)/(5+i) for i in range(1, 6))/5
    assert report["weighted_means"]["direct_revaluation"] == pytest.approx(-.1*direct)
    expected = -.1*sum((50+i + i*(60+i))/(5+i) for i in range(1, 6))/5
    assert groups.at["5", "equity_revaluation_contribution"] == pytest.approx(expected)
    assert groups.at["5", "equity_revaluation"]*groups.at["5", "share"] != pytest.approx(expected)
    for name in ("rate_cashflow", "all_debt_cashflow", "equity_revaluation", "direct_revaluation"):
        assert groups.drop("all")[name+"_contribution"].sum() == pytest.approx(groups.at["all", name])


def test_zero_shock_and_opposite_rate_and_price_effects():
    _, base = run(frame(), 0., 0.)
    wealth = base["wealth"]
    np.testing.assert_allclose(wealth.marked_networth, wealth.NETWORTH)
    assert wealth.rate_loss_share.eq(0).all()
    _, up = run(frame().sample(frac=1, random_state=42), .01, .1)
    _, down = run(frame(), -.01, -.1)
    for k in ("rate_cashflow", "all_debt_cashflow", "equity_revaluation", "direct_revaluation"):
        np.testing.assert_allclose(up["wealth"][k], -down["wealth"][k])
    _, loss = run(frame(), .02, -1.)
    np.testing.assert_allclose(loss["wealth"].marked_networth, wealth.NETWORTH-wealth.EQUITY)


@pytest.mark.parametrize("key,value", [
    ("NWCAT", 0), ("NWCAT", 3), ("CCBAL", 106), ("STOCKS", 12),
    ("HEQUITY", 0), ("HELOC", -1), ("LIQ", 101), ("EQUITY", np.inf),
])
def test_bad_exposures(key, value):
    data = frame().astype({key: float})
    data.loc[0, key] = value
    with pytest.raises(ValueError, match="SCF"):
        run(data)


@pytest.mark.parametrize("rate,change", [(True, 0), (np.nan, .3), (.05, -1.1), (0, np.inf)])
def test_bad_shocks(rate, change):
    with pytest.raises(ValueError, match="shocks"):
        run(frame(), rate, change)


def test_dated_cli_and_revised_archive(tmp_path, monkeypatch, capsys):
    path = tmp_path / SCF.rsplit("/", 1)[1]
    raw = zipped(frame())
    path.write_bytes(raw)
    digest = sha256(raw).hexdigest()
    monkeypatch.setitem(PINS, SCF, digest)
    meta = dict(url=SCF, bytes=len(raw), sha256=digest, ingested_at="2026-12-15T05:37Z",
                last_modified="Wed, 18 Nov 2026 15:38:12 GMT")
    path.with_suffix(".zip.json").write_text(json.dumps(meta))
    args = ["--scf-root", str(tmp_path), "--output-dir", str(tmp_path), "--as-of"]
    with pytest.raises(SystemExit):
        main([*args, "2026-12-15T05:36Z"])
    main([*args, "2026-12-15T05:37Z"])
    report = Path(capsys.readouterr().out.strip())
    published = report.read_bytes()
    assert json.loads(published)["source"] == meta
    assert len(pd.read_csv(report.parent / "implicates.csv")) == 30
    path.write_bytes(zipped(frame().assign(WGT=2)))
    with pytest.raises(SystemExit):
        main([*args, "2026-12-15T05:37Z"])
    assert report.read_bytes() == published
