from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))       # 同目录的 generate_report
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # swquant 包

from generate_report import (
    ACCOUNT_CAPITAL,
    BOND_RATE,
    ENTRY_GRID,
    EXIT_GRID,
    OUT_SPLIT_RATIO,
    PASS_T_MIN,
    SIGNAL_CFG,
    analyze_run,
    build_chart_data,
    candles_from_bars,
    render_pdf,
    stamp_page_numbers,
)
from swquant.backtest import BacktestConfig, run_backtest
from swquant.config import load_settings, Settings
from swquant.instruments import CORN
from swquant.pair import build_pair_chain_for, trading_mask
from swquant.signal import entry_exit_mask, zscore_residual

VARIETY_LABEL = "玉米c"  # 该键会拼进 CSS 选择器（#eq-<variety>），不能含空格/括号

REPORT_TITLE = "量化投研平台 2.0 · 玉米跨期价差策略报告"
REPORT_H1 = "量化投研平台 2.0 · 玉米跨期价差均值回归策略报告"
REPORT_TABS = (
    '<a class="tab" href="量化投研策略报告.html">研究报告</a>\n  '
    '<a class="tab on">玉米报告</a>\n  '
    '<a class="tab" href="papers.html">论文</a>'
)
REPORT_CALIBER = (
    "<b>口径声明：</b>\n"
    "    年化（保证金口径）= 盈亏 ÷ 占用保证金 ÷ 年数（线性年化）｜ 回撤 = 权益回撤 ÷ 占用保证金 ｜\n"
    "    资金口径 = <b>100 万账户，按 50%/70%/90% 利用率三档实测</b>：资金年化 = 年化盈亏金额 ÷ 100 万，资金回撤 = 回撤金额 ÷ 100 万 ｜\n"
    "    基准选参按 1 手；档位实盘口径按目标组数真实建仓（单根 bar 成交量 ≤ 10%，不足逐 bar 补足）｜\n"
    "    滑点 = 固定 1 跳（玉米 1 元/吨）+ 手续费（按 1.5 元/手折算为成交额 0.6‱，无成交额字段用 bar 均价×成交量代理）｜\n"
    "    信号 bar t 收盘算出、t+1 开盘成交（防偷看未来）｜ 换月日剔除、前一日禁开仓（平仓不受限）｜\n"
    "    价差 = 远月 − 近月（绝对价差）｜ 样本外 = 时间后 30% ｜ 基准三线 = 策略 / 三档均值 / 国债（固定年化 2%，近似）"
)
REPORT_DATA_NOTE = (
    "商品 5 分钟线（天勤，DCE 玉米 c，2016-01 起逐月合约共 72 个，相邻月份配对）；"
    "数据无成交额字段，以（高+低+收+开）/4 × 成交量代理；玉米无夜盘，交易日 = 日历日。样本外长度为交易日数。"
)
REPORT_TIER_NOTE = (
    "资金档位 = 100 万 × 利用率 ÷ 单组平均保证金 → 目标组数。档位收益/回撤为按目标手数的完整回测实测值："
    "单根 bar 成交量约束（≤10%）下逐 bar 补足目标手数，实际组数按平均占用保证金折算，可能低于目标（流动性边界如实呈现）。"
    "头条与主图采用中性档（70%）。年化低于国债 2% 时资金效率不及国债。"
)


def main() -> int:
    settings = load_settings()
    config = BacktestConfig(capital=ACCOUNT_CAPITAL)
    spec = CORN

    print("构建玉米配对链…")
    chain = build_pair_chain_for(settings, "c")
    bars = chain.bars
    spread = bars["far_close"] - bars["near_close"]
    signals = zscore_residual(spread, SIGNAL_CFG)
    days = pd.DatetimeIndex(sorted(bars["trading_date"].unique()))
    mask = trading_mask(chain, days)

    analyzed: list[dict[str, object]] = []
    runs: list[tuple[float, float, object]] = []
    for entry_z, exit_z in itertools.product(ENTRY_GRID, EXIT_GRID):
        directed = entry_exit_mask(signals, entry_z=entry_z, exit_z=exit_z, trading_mask=mask)
        result = run_backtest(bars, directed["direction"], spec, config)
        a = analyze_run(result, spec, config)
        a["entry_z"] = entry_z
        a["exit_z"] = exit_z
        analyzed.append(a)
        runs.append((entry_z, exit_z, result))
        print(f"  c entry={entry_z} exit={exit_z} 回合数={a['n_trades']} t={a['t_stat']}")

    best = max(analyzed, key=lambda r: r["t_stat"])
    print(f"  头条参数 entry={best['entry_z']} exit={best['exit_z']} t={best['t_stat']}（按 1 手选参）")

    # 资金档位实测：100 万 × 50/70/90% 利用率 → 目标组数，按目标手数真实建仓
    def _py(x):
        return x.item() if hasattr(x, "item") else x

    directed_best = entry_exit_mask(signals, entry_z=best["entry_z"], exit_z=best["exit_z"], trading_mask=mask)
    tiers_real: list[dict[str, object]] = []
    tier_equities: list[pd.Series] = []
    tier_result_mid = None
    for occ, label in ((0.5, "保守"), (0.7, "中性"), (0.9, "激进")):
        groups = math.floor(ACCOUNT_CAPITAL * occ / best["margin_avg"]) if best["margin_avg"] > 0 else 0
        cfg_t = BacktestConfig(capital=ACCOUNT_CAPITAL, lots=max(groups, 1))
        result_t = run_backtest(bars, directed_best["direction"], spec, cfg_t)
        a_t = analyze_run(result_t, spec, cfg_t)
        tier_equities.append(result_t.daily_equity)
        tiers_real.append({
            "label": label,
            "occupancy": occ,
            "groups": groups,
            "actual_groups": _py(round(_py(a_t["margin_avg"]) / best["margin_avg"], 1)) if best["margin_avg"] > 0 else groups,
            "margin_used": _py(a_t["margin_avg"]),
            "annual_pnl": _py(a_t["annual_pnl"]),
            "ann_on_capital": _py(a_t["ann_on_capital"]),
            "dd_yuan": _py(a_t["dd_yuan"]),
            "dd_on_capital": _py(a_t["dd_on_capital"]),
            "chase_risk": bool(_py(a_t["margin_avg"]) / ACCOUNT_CAPITAL > 0.8),
            "n_trades": a_t["n_trades"],
            "ann_on_margin": _py(a_t["ann_on_margin"]),
            "sharpe": _py(a_t["sharpe"]),
            "t_stat": _py(a_t["t_stat"]),
        })
        if label == "中性":
            tier_result_mid = result_t
            analysis_mid = a_t
        print(f"  档位 {label}：目标 {groups} 组，实际 {tiers_real[-1]['actual_groups']} 组，"
              f"100 万年化 {a_t['ann_on_capital']}，回撤 {a_t['dd_on_capital']}")

    # 头条 = 中性档（70%）实测
    headline = dict(analysis_mid)
    headline["entry_z"] = best["entry_z"]
    headline["exit_z"] = best["exit_z"]
    headline["tiers"] = tiers_real

    matrix_rows = [{"variety": VARIETY_LABEL, **a} for a in analyzed]

    report = {
        "generated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "capital": config.capital,
        "account_capital": ACCOUNT_CAPITAL,
        "lots": config.lots,
        "out_split_ratio": OUT_SPLIT_RATIO,
        "bond_rate": BOND_RATE,
        "pass_t_min": PASS_T_MIN,
        "varieties": {
            VARIETY_LABEL: {
                "headline": headline,
                "equity": build_chart_data(tier_result_mid, config, tier_equities),
                "candles": candles_from_bars(chain.bars, tier_result_mid.trades, config),
            }
        },
        "compare": [{
            "variety": VARIETY_LABEL,
            "ann_on_capital": headline["ann_on_capital"],
            "dd_on_capital": headline["dd_on_capital"],
            "t_stat": headline["t_stat"],
            "out_t": headline["out_t"],
            "confidence": headline["confidence"],
        }],
        "matrix": matrix_rows,
        "ledger": [{"variety": VARIETY_LABEL, **a} for a in analyzed],
    }

    validation_path = settings.artifacts / "validation_c.json"
    if validation_path.exists():
        report["validation"] = json.loads(validation_path.read_text(encoding="utf-8"))
    else:
        print("警告: 未找到 validation_c.json，报告将不含复测验证章节")

    html_path = _render_html(report, settings)
    print(f"HTML 已生成: {html_path}")

    pdf_path = html_path.with_suffix(".pdf")
    try:
        render_pdf(html_path, pdf_path)
        print(f"PDF 已生成: {pdf_path}")
        stamp_page_numbers(pdf_path)
    except Exception as exc:
        print(f"PDF 生成失败（HTML 保留）: {exc}")
    return 0


def _render_html(report: dict, settings: Settings) -> Path:
    project_root = Path(__file__).resolve().parents[2]
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    template = (Path(__file__).resolve().parent / "report_template.html").read_text(encoding="utf-8")
    notes_path = reports_dir / "notes.json"
    if notes_path.exists():
        try:
            report = {**report, "notes": json.loads(notes_path.read_text(encoding="utf-8"))}
        except json.JSONDecodeError:
            print(f"批注文件解析失败，已忽略: {notes_path}")
    html = template.replace("__REPORT_DATA__", json.dumps(report, ensure_ascii=False))
    html = html.replace("__REPORT_TITLE__", REPORT_TITLE)
    html = html.replace("__REPORT_H1__", REPORT_H1)
    html = html.replace("__REPORT_TABS__", REPORT_TABS)
    html = html.replace("__REPORT_CALIBER_HTML__", REPORT_CALIBER)
    html = html.replace("__REPORT_DATA_NOTE__", REPORT_DATA_NOTE)
    html = html.replace("__REPORT_TIER_NOTE__", REPORT_TIER_NOTE)
    html_path = reports_dir / "玉米跨期价差报告.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


if __name__ == "__main__":
    raise SystemExit(main())
