"""Matched model, fixed-factor and eligible equal-weight accounts."""

from dataclasses import dataclass
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from ..comparison import Comparison, run_comparison, save_comparison
from ..comparison.report import _STYLE, _chart, _fmt
from ..comparison.study import account_summary
from ..performance import create_sharpe_ratio
from .archive import save_forecast
from .replay import ModelReplay, replay_forecast
from .rolling import Forecast


@dataclass
class ModelComparison:
    run: Forecast
    model: ModelReplay
    references: Comparison
    daily: pd.DataFrame
    summary: pd.DataFrame
    metrics: dict


def compare_models(config, run, engine, *, weights, k, frequency="weekly", min_factors=1,
                   cash_reserve=0., max_weight=None):
    options = dict(k=k, frequency=frequency, cash_reserve=cash_reserve, max_weight=max_weight)
    model = replay_forecast(config, run, engine, **options)
    baseline = run_comparison(model.config, weights=weights, min_factors=min_factors,
                              research_panel=engine.panel, min_history=engine.panel.metadata["min_history"], **options)
    if (not model.result.equity.index.equals(baseline.strategy.equity.index)
            or not model.result.rebalances.datetime.equals(baseline.strategy.rebalances.datetime)):
        raise ValueError("Mismatched model and reference account dates")
    periods = config.periods_per_year
    summary = pd.DataFrame([account_summary(model.result, model.audit, periods)], index=["model"])
    summary = pd.concat([summary, baseline.summary.rename(index={"strategy": "fixed"})])
    daily = pd.DataFrame(index=run.sessions)
    for name, account in zip(summary.index, (model.result, baseline.strategy, baseline.benchmark)):
        book = account.equity.iloc[1:]
        daily[name] = book.equity_curve - 1
        daily[f"{name}_return"] = book.returns
        daily[f"{name}_drawdown"] = book.drawdown
        if name != "model":
            active = daily.model_return - book.returns
            daily[f"model_minus_{name}"] = daily.model - daily[name]
            summary.loc["model", f"excess_vs_{name}"] = daily.model.iloc[-1] - daily[name].iloc[-1]
            summary.loc["model", f"ir_vs_{name}"] = create_sharpe_ratio(active, periods)
    return ModelComparison(run, model, baseline, daily, summary,
                           run.evaluate(engine.panel, minimum=run.settings["minimum"]))


def _report(study, source):
    daily, summary, metrics = study.daily, study.summary, study.metrics
    settings = study.run.settings
    names = ["模型", "固定多因子", "合格股票等权"]
    table = summary[["total_return", "annual_volatility", "sharpe_ratio", "max_drawdown",
                     "turnover", "total_commission", "slippage", "fills"]].copy()
    table.index = names
    table.columns = ["累计收益", "年化波动", "夏普比率", "最大回撤", "成交换手", "佣金", "滑点", "成交笔数"]
    formats = {c: (lambda x: _fmt(x)) for c in ("累计收益", "年化波动", "最大回撤", "成交换手")}
    lines = daily[list(summary.index)]
    legend = "　".join(f'<b style="color:{color}">● {name}</b>' for color, name in
                      zip(("#08796c", "#bd5a18", "#5255ad"), names))
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>样本外组合比较</title><style>{_STYLE}</style><main>
<header><small>{escape(source)}</small><h1>样本外组合比较</h1>
<p>{daily.index[0].date()} — {daily.index[-1].date()} · {len(daily)} 个交易日 ·
{escape(settings['selected']['kind'])} · 预测 {settings['horizon']} 期收益 ·
共 {len(study.run.folds)} 轮训练</p></header>
<section><h2>扣费后累计收益</h2>{legend}{_chart(lines, '累计收益')}
<div class="scroll">{table.to_html(formatters=formats, float_format="%.3f", na_rep="—", border=0)}</div>
<p>模型相对固定组合 {_fmt(summary.at['model','excess_vs_fixed'])}，
相对等权 {_fmt(summary.at['model','excess_vs_benchmark'])}。均为累计收益之差。</p></section>
<section><h2>从历史高点回撤</h2>{legend}
{_chart(-daily[[f'{n}_drawdown' for n in summary.index]], '回撤')}</section>
<section><h2>预测质量</h2><p>{metrics['predictions']} 条预测中有 {metrics['paired']} 条可配对。
日均 IC {_fmt(metrics['ic'], '.4f')}，Rank IC {_fmt(metrics['rank_ic'], '.4f')}，
MSE {_fmt(metrics['mse'], '.6g')}，R² {_fmt(metrics['r2'], '.4f')}。</p>
<p>按验证集 MSE 选型，滚动重训只用已成熟标签。预测评估使用理论毛收益，账户按后续开盘成交。</p>
<a href="forecast/validation.csv">验证集选型</a><a href="forecast/folds.csv">训练窗口</a>
<a href="forecast/predictions.csv">逐股预测</a><a href="forecast/manifest.json">模型版本</a></section>
<section><h2>复核与明细</h2><a href="summary.csv">指标</a><a href="daily.csv">每日表现</a>
<a href="targets.csv">模型目标</a><a href="model/audit.csv">模型对账</a>
<a href="model/fills.csv">模型成交</a><a href="references/report.html">参考账户与交易设置</a>
<p>三个账户使用相同日历、交易约束与费用。历史表现不保证未来收益。</p></section></main></html>"""


def save_model_comparison(study, root, *, source):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "study"
        stage.mkdir()
        save_forecast(study.run, stage).rename(stage / "forecast")
        save_comparison(study.references, stage, source=source).rename(stage / "references")
        study.model.result.save(stage).rename(stage / "model")
        study.model.audit.to_csv(stage / "model/audit.csv")
        study.model.targets.to_csv(stage / "targets.csv")
        study.daily.to_csv(stage / "daily.csv")
        study.summary.to_csv(stage / "summary.csv")
        pd.Series(study.metrics).to_csv(stage / "metrics.csv")
        (stage / "report.html").write_text(_report(study, source), encoding="utf-8")
        return stage.rename(root / uuid4().hex)
