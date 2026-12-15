from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from swquant.backtest import BacktestConfig
from swquant.calendar_spread import SpreadParams, run_calendar_spread
from swquant.config import load_settings
from swquant.instruments import COMMODITY_SPECS, IC, IF, IH, IM, InstrumentSpec
from swquant.metrics import TRADING_DAYS_PER_YEAR, Metrics, compute_metrics
from swquant.pair import build_pair_chain_for

VARIETY_SPEC: dict[str, InstrumentSpec] = {
    "IF": IF, "IH": IH, "IC": IC, "IM": IM, **COMMODITY_SPECS,
}

WF_ENTRY_GRID = (1.0, 1.5, 2.0)
WF_EXIT_GRID = (0.3, 0.4, 0.5)
NBHD_ENTRY_GRID = (1.2, 1.5, 1.8)   # 基准 1.5 的 ±20%
NBHD_EXIT_GRID = (0.32, 0.4, 0.48)  # 基准 0.4 的 ±20%
MC_ROUNDS = 500
TRAIN_YEARS = 2
TEST_YEARS = 1


def _run_once(settings, variety, spec, entry_z, exit_z, config, chain, start=None, end=None):
    params = SpreadParams(entry_z=entry_z, exit_z=exit_z)
    run = run_calendar_spread(settings, variety, spec, params, config, start=start, end=end, chain=chain)
    m = compute_metrics(run.result, config)
    return run, m


def _margin_avg(spec: InstrumentSpec, result) -> float:
    margins = [
        (abs(t.near_entry) + abs(t.far_entry)) * spec.multiplier * t.lots * spec.margin_rate
        for t in result.trades
    ]
    return float(np.mean(margins)) if margins else 0.0


def _ann_on_margin(pnl: float, margin: float, equity: pd.Series) -> float:
    if margin <= 0 or len(equity) < 2:
        return 0.0
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    return pnl / margin / years


def _score(m: Metrics) -> float:
    """训练期选参评分：优先卡玛比率，异常值退化到夏普。"""
    if m.calmar is not None and m.calmar > 0:
        return m.calmar
    return m.sharpe


def walk_forward(settings, variety, spec, config, chain, dates) -> dict:
    """滚动样本外：训练期网格选参，测试期只用选出的参数出数；拼接全部测试段为 OOS 权益。"""
    folds: list[dict] = []
    oos_pieces: list[pd.Series] = []
    oos_pnl = 0.0
    oos_margin_sum = 0.0
    oos_trades = 0

    start = dates[0]
    while True:
        train_start = start
        train_end = train_start + pd.DateOffset(years=TRAIN_YEARS)
        test_end = train_end + pd.DateOffset(years=TEST_YEARS)
        if test_end > dates[-1]:
            break

        best_score, best_entry, best_exit = -np.inf, WF_ENTRY_GRID[0], WF_EXIT_GRID[0]
        for ez, xz in [(e, x) for e in WF_ENTRY_GRID for x in WF_EXIT_GRID]:
            _, m = _run_once(settings, variety, spec, ez, xz, config, chain,
                             start=train_start, end=train_end)
            s = _score(m)
            if s > best_score:
                best_score, best_entry, best_exit = s, ez, xz

        run, m = _run_once(settings, variety, spec, best_entry, best_exit, config, chain,
                           start=train_end, end=test_end)
        equity = run.result.daily_equity
        margin_avg = _margin_avg(spec, run.result)
        folds.append({
            "train": f"{train_start.date()}~{train_end.date()}",
            "test": f"{train_end.date()}~{test_end.date()}",
            "chosen_entry_z": best_entry, "chosen_exit_z": best_exit,
            "train_score": round(best_score, 4),
            "test_pnl": round(sum(t.pnl for t in run.result.trades), 2),
            "test_trades": m.n_trades,
            "test_sharpe": m.sharpe,
            "test_max_dd": m.max_drawdown,
        })
        # 拼接 OOS 权益：各测试段权益减去本金并累接前段累计盈亏
        offset = oos_pnl
        oos_pieces.append(equity - config.capital + config.capital + offset)
        oos_pnl += sum(t.pnl for t in run.result.trades)
        oos_margin_sum += margin_avg * m.n_trades
        oos_trades += m.n_trades
        start = start + pd.DateOffset(years=TEST_YEARS)

    if oos_pieces:
        oos_equity = pd.concat(oos_pieces).sort_index()
        oos_equity = oos_equity[~oos_equity.index.duplicated(keep="last")]
        daily_ret = oos_equity.pct_change().dropna()
        sharpe = float(daily_ret.mean() / daily_ret.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)) if daily_ret.std(ddof=1) > 0 else 0.0
        t_stat = float(daily_ret.mean() / daily_ret.std(ddof=1) * np.sqrt(len(daily_ret))) if daily_ret.std(ddof=1) > 0 else 0.0
        running_max = oos_equity.cummax()
        oos_mdd = float((oos_equity / running_max - 1.0).min())
        margin_avg = oos_margin_sum / max(oos_trades, 1)
        result = {
            "n_folds": len(folds),
            "folds": folds,
            "oos_pnl": round(oos_pnl, 2),
            "oos_sharpe": round(sharpe, 4),
            "oos_t_stat": round(t_stat, 4),
            "oos_max_drawdown": round(oos_mdd, 6),
            "oos_ann_on_margin": round(_ann_on_margin(oos_pnl, margin_avg, oos_equity), 6),
            "oos_profitable": bool(oos_pnl > 0),
        }
    else:
        result = {"n_folds": 0, "folds": [], "oos_profitable": None}
    return result


def neighborhood(settings, variety, spec, config, chain, base_entry, base_exit) -> dict:
    """参数邻域：基准参数 ±20% 网格全跑一遍，报告最差点，验证不是孤峰。"""
    rows = []
    worst = None
    for ez, xz in [(e, x) for e in NBHD_ENTRY_GRID for x in NBHD_EXIT_GRID]:
        _, m = _run_once(settings, variety, spec, ez, xz, config, chain)
        rows.append({
            "entry_z": ez, "exit_z": xz,
            "sharpe": m.sharpe, "calmar": m.calmar,
            "max_drawdown": m.max_drawdown, "n_trades": m.n_trades,
        })
        key = m.calmar if m.calmar is not None else m.sharpe
        if worst is None or key < worst["score"]:
            worst = {"score": key, "entry_z": ez, "exit_z": xz,
                     "sharpe": m.sharpe, "calmar": m.calmar}
    return {"grid": rows, "worst": worst}


def cost_stress(settings, variety, spec, config, chain, base_entry, base_exit) -> dict:
    """成本压力：滑点逐级放大，看策略还能不能活。"""
    rows = []
    for ticks in (1.0, 2.0, 3.0):
        cfg = BacktestConfig(lots=config.lots, slippage_ticks=ticks,
                             capital=config.capital, max_volume_pct=config.max_volume_pct)
        run, m = _run_once(settings, variety, spec, base_entry, base_exit, cfg, chain)
        pnl = float(sum(t.pnl for t in run.result.trades))
        rows.append({
            "slippage_ticks": ticks,
            "pnl_total": round(pnl, 2),
            "sharpe": m.sharpe, "t_stat": m.t_stat,
            "max_drawdown": m.max_drawdown,
            "still_profitable": bool(pnl > 0),
        })
    return {"levels": rows, "survives_3x_slippage": rows[-1]["still_profitable"]}


def monte_carlo(run_result, spec, config, rounds: int = MC_ROUNDS) -> dict:
    """蒙特卡洛：打乱交易盈亏顺序 500 次，得到回撤分布（同参数不同路径）。"""
    pnls = np.array([t.pnl for t in run_result.trades], dtype="float64")
    if len(pnls) < 10:
        return {"n_trades": len(pnls), "skipped": "交易数不足 10 笔"}
    margin_avg = _margin_avg(spec, run_result)
    rng = np.random.default_rng(42)
    cum = np.cumsum(pnls)
    running = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    base_path_mdd = float((cum - running).min())

    dd_list = []
    for _ in range(rounds):
        perm = rng.permutation(pnls)
        c = np.cumsum(perm)
        r = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
        dd_list.append(float((c - r).min()))
    dd_arr = np.array(dd_list)
    return {
        "n_trades": int(len(pnls)),
        "rounds": rounds,
        "base_path_max_dd": round(base_path_mdd, 2),
        "mc_max_dd_p50": round(float(np.percentile(dd_arr, 50)), 2),
        "mc_max_dd_p95": round(float(np.percentile(dd_arr, 95)), 2),
        "mc_max_dd_worst": round(float(dd_arr.min()), 2),
        "margin_avg": round(margin_avg, 2),
        "p95_dd_on_margin": round(float(np.percentile(dd_arr, 95)) / margin_avg, 4) if margin_avg > 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("variety", choices=list(VARIETY_SPEC))
    parser.add_argument("--entry-z", type=float, default=1.5)
    parser.add_argument("--exit-z", type=float, default=0.4)
    args = parser.parse_args()

    settings = load_settings()
    spec = VARIETY_SPEC[args.variety]
    # 资金口径与报告一致（100 万账户）：回撤百分比、夏普等按同一基数计算
    config = BacktestConfig(capital=1_000_000)
    print(f"构建 {args.variety} 配对链…")
    chain = build_pair_chain_for(settings, args.variety)
    dates = pd.DatetimeIndex(sorted(chain.bars["trading_date"].unique()))
    print(f"链长度 {len(chain.bars)} bars，交易日 {len(dates)} 天，{dates[0].date()} ~ {dates[-1].date()}")

    print("[1/4] 全样本基准…")
    base_run, base_m = _run_once(settings, args.variety, spec, args.entry_z, args.exit_z, config, chain)
    base = {
        "metrics": base_m.as_dict(),
        "pnl_total": round(sum(t.pnl for t in base_run.result.trades), 2),
        "margin_avg": round(_margin_avg(spec, base_run.result), 2),
        "ann_on_margin": round(_ann_on_margin(
            sum(t.pnl for t in base_run.result.trades),
            _margin_avg(spec, base_run.result), base_run.result.daily_equity), 6),
    }
    print(f"  交易 {base_m.n_trades} 笔，夏普 {base_m.sharpe}，t={base_m.t_stat}，资金年化 {base['ann_on_margin']}")

    print("[2/4] walk-forward 样本外…")
    wf = walk_forward(settings, args.variety, spec, config, chain, dates)
    print(f"  {wf.get('n_folds', 0)} 折，OOS 盈亏 {wf.get('oos_pnl')}，OOS 夏普 {wf.get('oos_sharpe')}，OOS t={wf.get('oos_t_stat')}")

    print("[3/4] 参数邻域 + 成本压力…")
    nbhd = neighborhood(settings, args.variety, spec, config, chain, args.entry_z, args.exit_z)
    print(f"  邻域最差：entry={nbhd['worst']['entry_z']} exit={nbhd['worst']['exit_z']} sharpe={nbhd['worst']['sharpe']}")
    stress = cost_stress(settings, args.variety, spec, config, chain, args.entry_z, args.exit_z)
    print(f"  滑点×3 后仍盈利：{stress['survives_3x_slippage']}")

    print("[4/4] 蒙特卡洛…")
    mc = monte_carlo(base_run.result, spec, config)
    print(f"  基准路径回撤 {mc.get('base_path_max_dd')}，95分位 {mc.get('mc_max_dd_p95')}（每手保证金 {mc.get('margin_avg')}）")

    report = {
        "variety": args.variety,
        "params": {"entry_z": args.entry_z, "exit_z": args.exit_z,
                   "lots": config.lots, "slippage_ticks": config.slippage_ticks,
                   "capital": config.capital, "margin_rate": spec.margin_rate},
        "full_sample": base,
        "walk_forward": wf,
        "neighborhood": nbhd,
        "cost_stress": stress,
        "monte_carlo": mc,
    }
    settings.artifacts.mkdir(parents=True, exist_ok=True)
    out = settings.artifacts / f"validation_{args.variety}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
