from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig, BacktestResult
from swquant.calendar_spread import SpreadParams
from swquant.config import load_settings, Settings
from swquant.instruments import IC, IF, IH, IM, InstrumentSpec
from swquant.pair import PairChain, build_pair_chain, trading_mask
from swquant.signal import SignalConfig, entry_exit_mask, zscore_residual

VARIETY_SPEC: dict[str, InstrumentSpec] = {"IF": IF, "IH": IH, "IC": IC, "IM": IM}
ENTRY_GRID = (1.5, 2.0)
EXIT_GRID = (0.4, 0.5)
SIGNAL_CFG = SignalConfig(mean_window=120, sigma_window=120, residual_cap_sigma=3.0)

# 报告口径（定稿）
OUT_SPLIT_RATIO = 0.30          # 时间后30%为样本外
BOND_RATE = 0.02                # 国债基准线：固定年化2.0%（近似，报告附注声明）
CONF_T_CAP = 2.5                # 可信度：t值满格上限
CONF_ROUNDS_CAP = 100           # 可信度：回合数满格上限
CONF_OUT_ANN_CAP = 0.08         # 可信度：样本外年化满格上限
PASS_T_MIN = 1.5                # 试验台账通过门槛：全样本 t
ACCOUNT_CAPITAL = 1_000_000     # 资金口径：100 万账户（每品种独立测算，互不共用）
OCCUPANCY_TIERS = ((0.5, "保守"), (0.7, "中性"), (0.9, "激进"))  # 资金占用档位

# 模板占位符（股指报告内容；玉米报告在 generate_corn_report.py 中另行填充）
REPORT_TITLE = "量化投研平台 2.0 · 跨期价差策略报告"
REPORT_H1 = "量化投研平台 2.0 · 跨期价差均值回归策略报告"
REPORT_TABS = '<a class="tab on">研究报告</a>\n  <a class="tab" href="papers.html">论文</a>'
REPORT_CALIBER = (
    "<b>口径声明：</b>\n"
    "    年化（保证金口径）= 盈亏 ÷ 占用保证金 ÷ 年数（线性年化）｜ 回撤 = 权益回撤 ÷ 占用保证金 ｜\n"
    "    资金口径 = <b>100 万账户（每品种独立测算，互不共用资金）</b>：资金年化 = 年化盈亏金额 ÷ 100 万，资金回撤 = 回撤金额 ÷ 100 万 ｜\n"
    "    固定 1 手 ｜ 滑点 = 固定 1 跳 + 手续费（成交额 0.23‱，无成交额字段用 bar 均价×成交量代理）+ 成交量约束（≤当根成交量 10%）｜\n"
    "    信号 bar t 收盘算出、t+1 开盘成交（防偷看未来）｜ 换月日剔除、前一日禁开仓（平仓不受限）｜\n"
    "    价差 = 远月 − 近月（绝对价差）｜ 样本外 = 时间后 30% ｜ 基准三线 = 策略 / 同品种参数均值 / 国债（固定年化 2%，近似）"
)
REPORT_DATA_NOTE = "股指 1 分钟线（含月份目录）；数据无成交额字段，以（高+低+收+开）/4 × 成交量代理；日线数据来自天勤。样本外长度为交易日数。"
REPORT_TIER_NOTE = "资金档位由资金约束倒推：目标组数 = ⌊100 万 × 占用比例 ÷ 单组平均保证金⌋。档位收益/回撤 = 组数 × 单组指标（线性近似，忽略流动性边际约束）。年化低于国债 2% 的品种，资金效率不及国债。"


def annualize(pnl: float, years: float) -> float:
    """定稿口径：年化 = 盈亏 ÷ 占用保证金 ÷ 年数（线性年化）。"""
    return pnl / years if years > 0 else 0.0


def segment_t_stat(equity: pd.Series) -> float:
    ret = equity.pct_change().dropna()
    if len(ret) < 3 or ret.std(ddof=1) <= 0:
        return 0.0
    return float(ret.mean() / ret.std(ddof=1) * math.sqrt(len(ret)))


def run_variety(
    settings: Settings, variety: str, spec: InstrumentSpec, config: BacktestConfig
) -> tuple[PairChain, list[tuple[float, float, BacktestResult]]]:
    """每品种只建一次配对链，4 组参数共用信号与 mask。"""
    chain = build_pair_chain(settings, variety)
    bars = chain.bars
    spread = bars["far_close"] - bars["near_close"]
    signals = zscore_residual(spread, SIGNAL_CFG)
    days = pd.DatetimeIndex(sorted(bars["trading_date"].unique()))
    mask = trading_mask(chain, days)
    runs: list[tuple[float, float, BacktestResult]] = []
    for entry_z, exit_z in itertools.product(ENTRY_GRID, EXIT_GRID):
        directed = entry_exit_mask(signals, entry_z=entry_z, exit_z=exit_z, trading_mask=mask)
        result = run_config_backtest(bars, directed["direction"], spec, config)
        runs.append((entry_z, exit_z, result))
        print(f"  {variety} entry={entry_z} exit={exit_z} 回合数={len(result.trades)}")
    return chain, runs


def run_config_backtest(
    bars: pd.DataFrame, direction: pd.Series, spec: InstrumentSpec, config: BacktestConfig
) -> BacktestResult:
    from swquant.backtest import run_backtest

    return run_backtest(bars, direction, spec, config)


def analyze_run(
    result: BacktestResult, spec: InstrumentSpec, config: BacktestConfig
) -> dict[str, object]:
    """单组参数的全部定稿指标 + 样本内外切分 + 可信度 + 台账判定。"""
    from swquant.metrics import compute_metrics

    m = compute_metrics(result, config)
    equity = result.daily_equity
    pnl = float(sum(t.pnl for t in result.trades))
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)

    margin = sum(
        (abs(t.near_entry) + abs(t.far_entry)) * spec.multiplier * t.lots * spec.margin_rate
        for t in result.trades
    )
    margin_avg = margin / max(len(result.trades), 1)
    ann_margin = annualize(pnl, years) / margin_avg if margin_avg > 0 else 0.0

    # 资金口径（100 万账户）：1 组 = 回测手数，档位按线性近似放大
    annual_pnl = annualize(pnl, years)                    # 1 组年化盈亏金额（元）
    running_max = equity.cummax()
    dd_yuan = float((running_max - equity).max())         # 权益最大回撤金额（元）
    ann_on_capital = annual_pnl / ACCOUNT_CAPITAL
    dd_on_capital = dd_yuan / ACCOUNT_CAPITAL
    dd_on_margin = dd_yuan / margin_avg if margin_avg > 0 else 0.0
    calmar = ann_margin / dd_on_margin if dd_on_margin > 0 else None

    # 交易级风险指标
    trade_pnls = [t.pnl for t in result.trades]
    worst_trade = min(trade_pnls) if trade_pnls else 0.0
    max_consec_loss = cur = 0
    for p in trade_pnls:
        cur = cur + 1 if p <= 0 else 0
        max_consec_loss = max(max_consec_loss, cur)

    # 月度盈亏（用于热力图与最差单月）
    try:
        month_end = equity.resample("ME").last()
    except ValueError:
        month_end = equity.resample("M").last()
    month_pnl = month_end.diff()
    if len(month_pnl):
        month_pnl.iloc[0] = month_end.iloc[0] - config.capital
    monthly = [
        {"ym": ts.strftime("%Y-%m"), "pnl": round(float(v), 0)} for ts, v in month_pnl.items()
    ]
    worst_month = min((x["pnl"] for x in monthly), default=0.0)

    # 资金档位：100 万 × 占用比例 → 可开组数（线性近似，忽略流动性边际约束）
    tiers = []
    for occ, label in OCCUPANCY_TIERS:
        groups = math.floor(ACCOUNT_CAPITAL * occ / margin_avg) if margin_avg > 0 else 0
        tiers.append({
            "label": label,
            "occupancy": occ,
            "groups": groups,
            "margin_used": round(groups * margin_avg, 0),
            "annual_pnl": round(groups * annual_pnl, 0),
            "ann_on_capital": round(groups * annual_pnl / ACCOUNT_CAPITAL, 6),
            "dd_yuan": round(groups * dd_yuan, 0),
            "dd_on_capital": round(groups * dd_yuan / ACCOUNT_CAPITAL, 6),
            "chase_risk": bool(groups * margin_avg / ACCOUNT_CAPITAL > 0.8),
        })

    n = len(equity)
    split_idx = math.floor(n * (1 - OUT_SPLIT_RATIO))
    split_idx = min(max(split_idx, 1), n - 1)
    in_eq, out_eq = equity.iloc[: split_idx + 1], equity.iloc[split_idx:]
    in_pnl = float(in_eq.iloc[-1] - config.capital)
    out_pnl = float(out_eq.iloc[-1] - in_eq.iloc[-1])
    in_years = max((in_eq.index[-1] - in_eq.index[0]).days / 365.25, 1e-9)
    out_years = max((out_eq.index[-1] - out_eq.index[0]).days / 365.25, 1e-9)
    in_t = segment_t_stat(in_eq)
    out_t = segment_t_stat(out_eq)
    in_ann = annualize(in_pnl, in_years) / margin_avg if margin_avg > 0 else 0.0
    out_ann = annualize(out_pnl, out_years) / margin_avg if margin_avg > 0 else 0.0
    out_ann_on_capital = annualize(out_pnl, out_years) / ACCOUNT_CAPITAL

    confidence = round(
        35 * min(m.t_stat / CONF_T_CAP, 1.0)
        + 25 * min(m.n_trades / CONF_ROUNDS_CAP, 1.0)
        + 25 * min(max(out_ann / CONF_OUT_ANN_CAP, 0.0), 1.0)
        + (15 if out_t >= 1.0 else 0.0)
    )

    reasons: list[str] = []
    passed = True
    if m.t_stat < PASS_T_MIN:
        passed = False
        reasons.append(f"全样本t={m.t_stat:.2f}<{PASS_T_MIN}")
    if out_pnl <= 0:
        passed = False
        reasons.append("样本外亏损")
    verdict = "通过" if passed else "未过（" + "；".join(reasons) + "）"

    return {
        "entry_z": None, "exit_z": None,  # 由调用方填
        "n_trades": m.n_trades,
        "pnl_total": round(pnl, 0),
        "margin_avg": round(margin_avg, 0),
        "annual_pnl": round(annual_pnl, 0),
        "ann_on_margin": round(ann_margin, 6),
        "ann_on_capital": round(ann_on_capital, 6),
        "dd_yuan": round(dd_yuan, 0),
        "dd_on_capital": round(dd_on_capital, 6),
        "dd_on_margin": round(dd_on_margin, 6),
        "calmar_on_margin": round(calmar, 2) if calmar is not None else None,
        "max_underwater_days": m.max_underwater_days,
        "win_rate": m.win_rate,
        "profit_ratio": m.profit_ratio,
        "sharpe": m.sharpe,
        "t_stat": m.t_stat,
        "worst_trade": round(worst_trade, 0),
        "max_consec_loss": max_consec_loss,
        "worst_month": round(worst_month, 0),
        "monthly": monthly,
        "tiers": tiers,
        "years_span": round(years, 2),
        "start_date": equity.index[0].strftime("%Y-%m-%d"),
        "end_date": equity.index[-1].strftime("%Y-%m-%d"),
        "out_days": int(len(out_eq) - 1),
        "out_start": out_eq.index[1].strftime("%Y-%m-%d") if len(out_eq) > 1 else equity.index[-1].strftime("%Y-%m-%d"),
        "in_pnl": round(in_pnl, 0),
        "out_pnl": round(out_pnl, 0),
        "in_t": round(in_t, 4),
        "out_t": round(out_t, 4),
        "in_ann_on_margin": round(in_ann, 6),
        "out_ann_on_margin": round(out_ann, 6),
        "out_ann_on_capital": round(out_ann_on_capital, 6),
        "confidence": confidence,
        "verdict": verdict,
    }


def build_chart_data(
    run: BacktestResult, config: BacktestConfig, variety_equities: list[pd.Series]
) -> dict[str, object]:
    """权益三线 + 价差K线打点数据。"""
    equity = run.daily_equity
    dates = [d.strftime("%Y-%m-%d") for d in equity.index]
    strategy = [round(float(v), 2) for v in equity.values]
    running_max = equity.cummax()
    dd_series = [round(float(v) * 100.0, 3) for v in (equity / running_max - 1.0)]

    aligned = [e.reindex(equity.index) for e in variety_equities]
    mean_eq = pd.concat(aligned, axis=1).mean(axis=1)
    variety_mean = [round(float(v), 2) for v in mean_eq.values]

    span_days = max((equity.index[-1] - equity.index[0]).days, 1)
    bond = [
        round(float(config.capital * (1.0 + BOND_RATE) ** ((d - equity.index[0]).days / 365.25)), 2)
        for d in equity.index
    ]

    return {
        "dates": dates,
        "strategy": strategy,
        "dd": dd_series,
        "variety_mean": variety_mean,
        "bond": bond,
    }


def candles_from_bars(
    bars: pd.DataFrame, trades: tuple, config: BacktestConfig
) -> dict[str, object]:
    dates = [t.strftime("%Y-%m-%d %H:%M") for t in pd.to_datetime(bars["datetime_end"]).dt.tz_localize(None)]
    o = (bars["far_open"] - bars["near_open"]).round(1).tolist()
    h = (bars["far_high"] - bars["near_low"]).round(1).tolist()
    l = (bars["far_low"] - bars["near_high"]).round(1).tolist()
    c = (bars["far_close"] - bars["near_close"]).round(1).tolist()

    markers: list[dict[str, object]] = []
    for t in trades:
        entry_px = round(t.far_entry - t.near_entry, 1)
        exit_px = round(t.far_exit - t.near_exit, 1)
        markers.append({
            "t": pd.Timestamp(t.entry_time).tz_localize(None).strftime("%Y-%m-%d %H:%M"),
            "type": "open_long" if t.direction == 1 else "open_short",
            "price": entry_px,
            "pnl": round(t.pnl, 0),
        })
        markers.append({
            "t": pd.Timestamp(t.exit_time).tz_localize(None).strftime("%Y-%m-%d %H:%M"),
            "type": "exit",
            "price": exit_px,
            "pnl": round(t.pnl, 0),
        })
    markers.sort(key=lambda x: x["t"])
    return {"dates": dates, "open": o, "high": h, "low": l, "close": c, "markers": markers}


def main() -> int:
    settings = load_settings()
    # 回测资金基线即 100 万账户：权益曲线、回撤金额直接就是 100 万账户口径
    config = BacktestConfig(capital=ACCOUNT_CAPITAL)

    # --render-only：复用已保存的 report_data.json 重新渲染（模板改动后无需重算）
    out_json = settings.artifacts / "report_data.json"
    if "--render-only" in sys.argv:
        report = json.loads(out_json.read_text(encoding="utf-8"))
        html_path = _render_html(report, settings)
        try:
            render_pdf(html_path, html_path.with_suffix(".pdf"))
            print(f"PDF 已生成: {html_path.with_suffix('.pdf')}")
            stamp_page_numbers(html_path.with_suffix(".pdf"))
        except Exception as exc:
            print(f"PDF 生成失败（HTML 保留）: {exc}")
        return 0

    varieties: dict[str, object] = {}
    matrix_rows: list[dict[str, object]] = []
    ledger_rows: list[dict[str, object]] = []

    for variety, spec in VARIETY_SPEC.items():
        print(f"运行品种 {variety} ...")
        chain, runs = run_variety(settings, variety, spec, config)

        analyzed: list[dict[str, object]] = []
        for entry_z, exit_z, result in runs:
            a = analyze_run(result, spec, config)
            a["entry_z"] = entry_z
            a["exit_z"] = exit_z
            analyzed.append(a)
            matrix_rows.append({"variety": variety, **a})
            ledger_rows.append({"variety": variety, **a})

        # 头条 = 全样本 t 最优
        best = max(analyzed, key=lambda r: r["t_stat"])
        best_result = next(
            r for (ez, xz, r) in runs if ez == best["entry_z"] and xz == best["exit_z"]
        )
        equities = [r.daily_equity for (_, _, r) in runs]
        print(f"  {variety} 头条参数 entry={best['entry_z']} exit={best['exit_z']} t={best['t_stat']}")

        varieties[variety] = {
            "headline": best,
            "equity": build_chart_data(best_result, config, equities),
            "candles": candles_from_bars(chain.bars, best_result.trades, config),
        }

    compare = [
        {
            "variety": v,
            "ann_on_capital": d["headline"]["ann_on_capital"],
            "dd_on_capital": d["headline"]["dd_on_capital"],
            "t_stat": d["headline"]["t_stat"],
            "out_t": d["headline"]["out_t"],
            "confidence": d["headline"]["confidence"],
        }
        for v, d in varieties.items()
    ]

    report = {
        "generated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        "capital": config.capital,
        "account_capital": ACCOUNT_CAPITAL,
        "lots": config.lots,
        "out_split_ratio": OUT_SPLIT_RATIO,
        "bond_rate": BOND_RATE,
        "pass_t_min": PASS_T_MIN,
        "varieties": varieties,
        "compare": compare,
        "matrix": matrix_rows,
        "ledger": ledger_rows,
    }

    html_path = _render_html(report, settings)
    print(f"HTML 已生成: {html_path}")

    pdf_path = html_path.with_suffix(".pdf")
    try:
        render_pdf(html_path, pdf_path)
        print(f"PDF 已生成: {pdf_path}")
        stamp_page_numbers(pdf_path)
    except Exception as exc:  # Edge 缺失或渲染失败时保留 HTML
        print(f"PDF 生成失败（HTML 保留）: {exc}")

    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"报告数据: {out_json}")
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
    html_path = reports_dir / "量化投研策略报告.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    exe = next((c for c in candidates if Path(c).exists()), None)
    if exe is None:
        raise FileNotFoundError("未找到 Microsoft Edge，无法生成 PDF")
    subprocess.run(
        [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ],
        check=True,
        timeout=300,
        capture_output=True,
    )


def stamp_page_numbers(pdf_path: Path) -> None:
    """PDF 页码叠加。Chromium 打印不支持 @page 页码，用 pypdf+reportlab 逐页叠底注。"""
    try:
        from io import BytesIO

        from pypdf import PdfReader, PdfWriter
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfgen import canvas as rl_canvas
    except ImportError:
        print("reportlab/pypdf 不可用，跳过页码")
        return
    reader = PdfReader(str(pdf_path))
    n = len(reader.pages)
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    buf = BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=A4)
    for i in range(n):
        c.setFont("STSong-Light", 8)
        c.drawCentredString(A4[0] / 2, 14, f"第 {i + 1} 页 / 共 {n} 页")
        c.showPage()
    c.save()
    buf.seek(0)
    overlay = PdfReader(buf)
    writer = PdfWriter(clone_from=str(pdf_path))
    for page, ov in zip(writer.pages, overlay.pages):
        page.merge_page(ov)
    tmp = pdf_path.with_suffix(".tmp.pdf")
    with tmp.open("wb") as f:
        writer.write(f)
    tmp.replace(pdf_path)
    print(f"页码已叠加: 共 {n} 页")


if __name__ == "__main__":
    raise SystemExit(main())
