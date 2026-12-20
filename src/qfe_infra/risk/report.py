"""Offline risk comparison with linked forecast, attribution and order ledgers."""

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from ..comparison.report import _STYLE, _chart, _fmt
from ..ml.comparison import save_model_comparison

LABELS = dict(model="预测 Top-K", fixed="固定多因子", benchmark="合格股票等权",
              min_variance="最小方差", risk_parity="风险平价", mean_variance="均值方差")


def _plot(data, title):
    legend = "　".join(f'<b style="color:{color}">● {LABELS[name]}</b>'
                      for color, name in zip(("#08796c", "#bd5a18", "#5255ad"), data.columns))
    return f"<section><h2>{title}</h2>{legend}{_chart(data, title)}</section>"


def _html(study, source):
    days = study.daily.index
    table = study.summary[["total_return", "annual_volatility", "max_drawdown", "sharpe_ratio",
                           "turnover", "total_commission", "slippage"]].rename(index=LABELS)
    table.columns = ["累计收益", "年化波动", "最大回撤", "夏普比率", "累计换手", "佣金", "滑点"]
    formats = {name: lambda x: _fmt(x) for name in table.columns[:3]}
    rows = table.to_html(formatters=formats, float_format="%.3f", na_rep="—", border=0)
    methods = list(study.optimized)
    parts = [f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>组合风险与归因</title><style>{_STYLE}</style><main>
<header><small>{escape(source)}</small><h1>组合风险与归因</h1>
<p>{days[0].date()} — {days[-1].date()} · {len(days)} 个样本外交易日 · 六个独立账户</p></header>
<section><h2>扣费后表现</h2><div class="scroll">{rows}</div>
<p>共用日历、执行成本和账户换手限制。行业和目标波动约束仅用于优化账户。</p></section>""",
             _plot(study.daily[methods], "优化账户累计收益"),
             _plot(study.daily[["model", "fixed", "benchmark"]], "参考账户累计收益")]
    risk = study.optimized[methods[0]].decisions[["volatility"]].rename(columns={"volatility": methods[0]})
    for method in methods[1:]:
        risk[method] = study.optimized[method].decisions.volatility
    parts.append(_plot(risk, "调仓目标的事前年化波动"))
    for method, replay in study.optimized.items():
        top = study.realized.loc[method].nlargest(5, "volatility_contribution")
        top = top.rename(columns=dict(net_pnl="净损益", return_contribution="累计收益贡献",
                                      volatility_contribution="年化波动贡献"))
        top.index.name = "股票"
        parts.append(f"""<section><h2>{LABELS[method]} · 实现波动贡献前五</h2>
<div class="scroll">{top.to_html(float_format="%.5f", na_rep="—", border=0)}</div>
<p>贡献为小数，净损益为美元。平均目标波动 {_fmt(replay.decisions.volatility.mean())}，
实际年化波动 {_fmt(study.summary.at[method, 'annual_volatility'])}。</p>
<a href="{method}/decisions.csv">调仓及换手</a><a href="{method}/assets.csv">逐股目标风险</a>
<a href="{method}/fills.csv">成交</a><a href="{method}/audit.csv">对账</a>
<a href="{method}/summary.json">账户及优化参数</a></section>""")
    parts.append("""<section><h2>研究明细</h2><a href="realized.csv">全部股票归因</a>
<a href="daily.csv">累计收益</a><a href="summary.csv">账户汇总</a>
<a href="references/report.html">参考账户与预测复核</a>
<p>事前波动基于收盘时的目标权重。实现波动贡献按扣费后逐股日收益贡献与账户收益的协方差计算，
可为负。历史模拟不能保证未来收益。</p></section></main></html>""")
    return "".join(parts)


def save_risk_study(study, root, *, source):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "risk"
        stage.mkdir()
        save_model_comparison(study.references, stage, source=source).rename(stage / "references")
        for name, replay in study.optimized.items():
            folder = replay.result.save(stage).rename(stage / name)
            for key in ("audit", "decisions", "assets"):
                getattr(replay, key).to_csv(folder / f"{key}.csv")
        for key in ("summary", "daily", "realized"):
            getattr(study, key).to_csv(stage / f"{key}.csv")
        (stage / "report.html").write_text(_html(study, source), encoding="utf-8")
        return stage.rename(root / uuid4().hex)
