"""Offline portfolio report, published alongside both complete replay ledgers."""

from html import escape
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from ..result import json_default


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#172e42;font:15px/1.65 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:36px 4%}header{border-top:5px solid #08796c;padding-top:20px}
small{font-weight:700;letter-spacing:.08em;color:#07695e}h1{font-size:clamp(26px,4vw,38px);margin:5px 0}
h2{font-size:19px;margin:0 0 12px}p{color:#506378;margin:6px 0}a{color:#08685f;margin-right:14px}
section,.cards{background:white;border:1px solid #dce4ea;border-radius:12px;margin:16px 0;padding:20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:16px}
strong{display:block;font-size:25px;font-variant-numeric:tabular-nums}svg{width:100%;min-width:540px}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{padding:8px 12px;text-align:right;border-bottom:1px solid #e7edf0;font-variant-numeric:tabular-nums}
th{background:#edf3f6}td:first-child,th:first-child{text-align:left}tr:hover{background:#f4faf9}
summary{cursor:pointer;font-weight:650}details{margin-top:12px}section{break-inside:avoid}
"""


def _fmt(value, spec=".2%"):
    return "—" if pd.isna(value) else format(value, spec)


def _chart(series, title):
    low = min(0., series.min().min())
    high = max(0., series.max().max())
    if low == high:
        low, high = -.01, .01
    def y(value):
        return 16 + 184 * (high - value) / (high - low)

    last = len(series) - 1
    def x(i):
        return 78 + 796 * i / max(1, last)

    parts = [f'<div class="scroll"><svg viewBox="0 0 900 238" role="img" aria-label="{title}" '
             'font-size="13" fill="#506378">']
    for i in range(5):
        v = low + (high - low) * i / 4
        parts.append(f'<path d="M78 {y(v)}H874" stroke="#e2e9ee"/>'
                     f'<text x="68" y="{y(v)+4}" text-anchor="end">{v:.1%}</text>')
    parts.append(f'<path d="M78 {y(0)}H874" stroke="#9caeba" stroke-dasharray="4 4"/>')
    for i in sorted({round(last * j / 4) for j in range(5)}):
        anchor = "start" if i == 0 else "end" if i == last else "middle"
        parts.append(f'<text x="{x(i)}" y="226" text-anchor="{anchor}">{series.index[i].date()}</text>')
    for color, name in zip(("#08796c", "#bd5a18", "#5255ad"), series.columns):
        points = " ".join(f"{x(i):.2f},{y(v):.2f}" for i, v in enumerate(series[name]))
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{points}"/>'
                     f'<circle cx="{x(last)}" cy="{y(series[name].iloc[-1])}" r="3" fill="{color}"/>')
    return "".join(parts) + "</svg></div>"


def _html(study, source):
    daily, summary, rel = study.daily, study.summary, study.relative
    settings = study.settings
    config, allocation = settings["config"], settings["allocation"]
    frequency = {"daily": "日", "weekly": "周", "monthly": "月"}[settings["frequency"]]
    weights = " · ".join(f"{escape(k)} × {v:g}" for k, v in settings["scoring"]["weights"].items())
    limit = "不限" if config["max_turnover"] is None else _fmt(config["max_turnover"])
    legend = '<p><b style="color:#08796c">━ 多因子组合</b>　　 <b style="color:#bd5a18">━ 等权基准</b></p>'
    parts = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>组合回测与基准比较</title><style>{_STYLE}</style><main>
    <header><small>PORTFOLIO RESEARCH　/　{escape(source)}</small>
    <h1>多因子组合与等权基准</h1>
    <p>{daily.index[0].date()} — {daily.index[-1].date()}　·　{len(daily)} 个交易日　·　
    Top {allocation['k']}　·　按{frequency}调仓　·　初始资金 ${config['initial_capital']:,.2f}</p></header>
    <div class="cards"><div>组合累计收益<strong>{daily.strategy.iloc[-1]:.2%}</strong></div>
    <div>基准累计收益<strong>{daily.benchmark.iloc[-1]:.2%}</strong></div>
    <div>累计超额（百分点）<strong>{rel['excess_return']*100:+.2f}</strong></div>
    <div>组合最大回撤<strong>{summary.at['strategy','max_drawdown']:.2%}</strong></div></div>
    <section><h2>累计净收益</h2>{legend}{_chart(daily[['strategy','benchmark']], '累计净收益')}
    <p>两边均扣除手续费和滑点。等权基准覆盖全部合格股票，包括因子评分缺失的股票。</p></section>
    <section><h2>相对表现</h2><p>年化跟踪误差 {_fmt(rel['tracking_error'])}　·　
    信息比率 {_fmt(rel['information_ratio'], '.2f')}　·　曲线为组合与基准累计收益之差</p>
    {_chart(daily[['excess']], '累计超额收益')}</section>
    <section><h2>相对历史高点的跌幅</h2>{legend}
    {_chart(-daily[['strategy_drawdown','benchmark_drawdown']], '回撤')}</section>
    <section><h2>风险与执行</h2><div class="scroll"><table>
    <tr><th>指标</th><th>多因子组合</th><th>等权基准</th></tr>"""]
    for key, label, spec in [
        ("final_equity", "期末净值（美元）", ",.2f"), ("annual_volatility", "年化波动率", ".2%"),
        ("sharpe_ratio", "夏普比率", ".2f"), ("max_drawdown", "最大回撤", ".2%"),
        ("drawdown_duration", "最长回撤期（交易日）", ".0f"), ("decisions", "调仓决策", ".0f"),
        ("fills", "成交笔数", ".0f"), ("turnover", "累计成交换手率", ".2%"),
        ("total_commission", "手续费（美元）", ",.2f"), ("slippage", "滑点成本（美元）", ",.2f"),
        ("stale_days", "沿用历史价格估值的交易日", ".0f"),
    ]:
        parts.append(f"<tr><td>{label}</td>" + "".join(
            f"<td>{_fmt(v, spec)}</td>" for v in summary[key]) + "</tr>")
    parts.append(f"""</table></div><p>按每年 {config['periods_per_year']:g} 期折算。无定义的比率显示为 —。</p></section>
    <section><h2>组合设置</h2><p>{weights}</p>
    <p>每日截面标准化，至少 {settings['scoring']['min_factors']} 个有效因子。现金留存 {_fmt(allocation['cash_reserve'])}，
    单股上限 {_fmt(allocation['max_weight'])}，单次计划换手上限 {limit}。</p>
    <p>后续开盘撮合，滑点 {config['slippage_bps']:g} 个基点，佣金每股 ${config['commission_per_share']:g}，
    每单最低 ${config['minimum_commission']:g}。缺行情时沿用最近收盘价估值，未模拟退市清算。</p></section>
    <section><h2>账户对账与明细</h2><p>订单、成交、公司行为、持仓、现金与净值已逐项核对。</p>""")
    for name, label in (("strategy", "多因子组合"), ("benchmark", "等权基准")):
        error = study.audits[name].equity_error.abs().max()
        parts.append(f'<details><summary>{label} · 最大净值误差 ${error:.2g}</summary>')
        for file, text in (("audit", "对账"), ("signals", "信号"), ("orders", "订单"),
                           ("fills", "成交"), ("positions", "持仓"), ("equity", "账户"), ("rebalances", "换手")):
            parts.append(f'<a href="{name}/{file}.csv">{text}</a>')
        parts.append("</details>")
    parts.append("""</section><a href="inputs.csv">因子、评分与目标</a><a href="daily.csv">每日表现</a>
    <a href="summary.csv">汇总指标</a><a href="settings.json">复现参数</a>
    <p>仅用于历史研究。对账通过不保证行情完整，也不能证明未来收益。</p></main></html>""")
    return "".join(parts)


def save_comparison(study, root, *, source):
    """Publish only complete runs. Each account retains its standard export."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        for name in ("strategy", "benchmark"):
            folder = getattr(study, name).save(stage).rename(stage / name)
            study.audits[name].to_csv(folder / "audit.csv")
        for name in ("inputs", "daily", "summary"):
            getattr(study, name).to_csv(stage / f"{name}.csv")
        settings = dict(source=source, relative=study.relative, **study.settings)
        (stage / "settings.json").write_text(
            json.dumps(settings, default=json_default, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8")
        (stage / "report.html").write_text(_html(study, source), encoding="utf-8")
        return stage.rename(root / uuid4().hex)
