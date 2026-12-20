"""Self-contained HTML and machine-readable outputs for one factor study."""

from html import escape
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#172d47;font:15px/1.55 system-ui,sans-serif}
main{max-width:1340px;margin:auto;padding:32px 4%}header{border-top:5px solid #176b61;padding-top:18px}
h1{font-size:clamp(24px,4vw,36px);margin:8px 0}h2{font-size:20px;margin-top:28px}
small,p{color:#53647a}small{font-weight:700;letter-spacing:.09em}
nav{display:flex;gap:8px;flex-wrap:wrap}a{color:#125f58;background:#deeee9;padding:6px 14px;border-radius:6px;text-decoration:none}
section{background:white;border:1px solid #dce3eb;border-radius:12px;margin:14px 0;padding:16px}
.scroll{overflow:auto;max-height:70vh}table{border-collapse:separate;border-spacing:0;min-width:100%;font-size:13px;
font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
td,th{padding:8px 12px;border-bottom:1px solid #edf0f3}th{background:#ebeff4;position:sticky;top:0;z-index:2}
td:first-child,th:first-child{text-align:left;position:sticky;left:0;background:white;font-weight:600;z-index:1}
th:first-child{z-index:3;background:#ebeff4}tr:hover td{background-color:#f1f6fa}
summary{cursor:pointer;font-weight:650;font-size:16px;padding:8px}
details+details{border-top:1px solid #e7ebf0}
.bar{min-width:112px;background:linear-gradient(90deg,transparent 49.7%,#bbb 50%,transparent 50.3%)}
footer{font-size:13px;color:#607284;padding:20px 0}
"""


def _number(v, pct=False):
    if pd.isna(v):
        return "—"
    return f"{v:.2%}" if pct else f"{v:.3f}"


def _bar(v, bound, pct=False):
    if pd.isna(v):
        return "<td>—</td>"
    width = min(50, abs(v) * 50 / (bound or 1))
    start = 50 - width if v < 0 else 50
    color = "#facaba" if v < 0 else "#a4e3d5"
    gradient = (f"linear-gradient(90deg,transparent {start}%,{color} {start}% "
                f"{start + width}%,transparent {start + width}%)")
    return f'<td class="bar" style="background-image:{gradient}">{_number(v, pct)}</td>'


def _table(headings, rows):
    header = "".join(f"<th>{escape(str(h))}</th>" for h in headings)
    return (f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>'
            + "".join(f"<tr>{row}</tr>" for row in rows) + "</tbody></table></div>")


def _html(study, source):
    cfg = study.settings
    groups = cfg["groups"]
    order = study.selection.index
    buckets = [f"Q{i}" for i in range(1, groups + 1)]
    labels = {"train": "训练集", "validation": "验证集", "test": "测试集"}
    decisions = {"keep": "保留", "redundant": "冗余", "insufficient_history": "历史不足",
                 "insufficient_overlap": "重叠不足"}
    parts = [f"""<!doctype html><html lang="zh"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>因子研究报告</title><style>{_STYLE}</style><main id="top"><header>
    <small>FACTOR RESEARCH　/　{escape(source)}</small><h1>因子表现与样本外检验</h1>
    <p>{len(order)} 个因子 · {len(study.split)} 个交易日 · {groups} 组 · 主持有期 {cfg['primary']} 日 ·
    剔除 {int((study.split == 'purged').sum())} 个边界或隔离日</p></header>
    <nav><a href="#screen">训练期筛选</a><a href="#train">训练集</a>
    <a href="#validation">验证集</a><a href="#test">测试集</a></nav>
    <h2 id="screen">训练期筛选</h2><section><p>按训练期主窗口的 Rank IC 绝对值降序检查。
    绝对相关系数达到 {cfg['threshold']} 时标为冗余。至少需要 {cfg['min_days']} 个有效交易日。
    保留只表示通过冗余检查。</p>"""]
    rows = []
    for name, row in study.selection.iterrows():
        ref = row.reference
        pair = "" if pd.isna(ref) else escape(ref)
        corr = None if pd.isna(ref) else study.correlations.loc[name, ref]
        rows.append(f"<td>{escape(name)}</td>" + _bar(row.train_rank_ic, 1)
                    + f"<td>{row.days}</td><td>{decisions[row.decision]}</td><td>{pair}</td>"
                    + _bar(corr, 1))
    parts.append(_table(["因子", "Rank IC", "有效日", "决定", "参照因子", "相关性"], rows) + "</section>")
    for block, label in labels.items():
        dates = study.split.index[study.split == block]
        data = study.summary.loc[block]
        parts.append(f'<h2 id="{block}">{label} · {dates[0].date()} – {dates[-1].date()}</h2>'
                     '<section><p>各持有期的平均 Rank IC。绿色向右为正，橙色向左为负。'
                     '灰色横线表示数据不足。各区间沿用训练期顺序。</p>')
        decay = data.rank_ic.unstack("horizon").loc[order, cfg["horizons"]]
        bound = decay.abs().max().max()
        rows = [f"<td>{escape(name)}</td>" + "".join(_bar(v, bound) for v in row)
                for name, row in decay.iterrows()]
        parts.append(_table(["因子"] + [f"{n} 日" for n in decay.columns], rows))
        parts.append("</section><section>")
        for h in cfg["horizons"]:
            summary = data.loc[h].loc[order]
            opened = " open" if h == cfg["primary"] else ""
            parts.append(f"<details{opened}><summary>{h} 日 · IC、稳定性与分组收益</summary>")
            rows = []
            for name, row in summary.iterrows():
                rows.append(f"<td>{escape(name)}</td><td>{int(row.rank_ic_days)}</td>"
                            + "".join(f"<td>{_number(row[k], pct)}</td>" for k, pct in (
                                ("coverage", True), ("ic", False), ("icir", False), ("rank_ic", False),
                                ("rank_icir", False), ("rank_ic_positive", True),
                                ("rank_persistence", False), (f"turnover_Q{groups}", True))))
            parts.append(_table(["因子", "有效日", "标签覆盖", "IC", "ICIR", "Rank IC", "Rank ICIR",
                                 "Rank IC 正值占比", "排名持续性", "高组换手"], rows))
            cols = buckets + ["spread"]
            bound = summary[cols].abs().max().max()
            rows = [f"<td>{escape(name)}</td>" + "".join(_bar(row[k], bound, True) for k in cols)
                    + f"<td>{int(row.spread_days)}</td>" for name, row in summary.iterrows()]
            parts.append("<p>由低到高的等权组平均收益。高减低只在两端均有收益时计算。</p>")
            parts.append(_table(["因子", *buckets, "高减低", "价差有效日"], rows) + "</details>")
        parts.append('</section><a href="#top">返回顶部</a>')
    parts.append("""<footer>信号收盘后形成，下一交易日开盘至持有期结束后的开盘计算毛收益。
    持有期可重叠，ICIR 未年化。分组价差未计手续费、滑点、借券或成交限制。
    结果仅用于研究，不代表可交易的组合收益。</footer></main></html>""")
    return "".join(parts)


def save_study(study, root, *, source):
    """Publish output only after all tables and the HTML have been written."""
    root = Path(root)
    token = uuid4().hex
    stage = root / (".incomplete-" + token)
    stage.mkdir(parents=True)
    for name in ("summary", "split", "selection", "correlations", "overlap"):
        getattr(study, name).to_csv(stage / f"{name}.csv")
    study.daily.to_parquet(stage / "daily.parquet", engine="pyarrow")
    study.labels.rename(columns=str).to_parquet(stage / "labels.parquet", engine="pyarrow")
    settings = {"source": source, **study.settings}
    (stage / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (stage / "report.html").write_text(_html(study, source), encoding="utf-8")
    return stage.rename(root / token)
