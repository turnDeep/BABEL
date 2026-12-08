"""BABEL Walk-Forward Engine & Live Signal Generator (NQ=F ONLY)."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from .features import (
    compute_circuit_breaker_count,
    extract_pillar1_mtf_states,
    extract_pillar2_stories,
    extract_pillar3_frvp52,
)
from .ledger import CategoricalBayesianLedger, PointBayesianLedger

SLIP = 0.0002   # 2 bps one-way slippage for NQ=F E-mini / MNQ futures
TAX = 0.20315   # Japan futures separate taxation (20.315% annual netting + 3y carryforward)
HORIZON = 10    # 10 trading days (2 weeks) experience horizon


def run_babel_walkforward(
    df: pd.DataFrame,
    eval_start: str = "2007-01-03",
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
    max_lev: float = 3.0,
    deadband: float = 0.50,
    use_circuit_breaker: bool = False,
) -> dict:
    """Run strictly causal walk-forward backtest and return full metrics + live EOD diagnosis."""
    p1 = extract_pillar1_mtf_states(df)
    p2 = extract_pillar2_stories(df, [s[3] for s in p1])
    p3, fp52_df = extract_pillar3_frvp52(df, p1)
    cb_cnt = compute_circuit_breaker_count(df, p2)

    n = len(df)
    dates = df["date"].tolist()
    o = df["open"].to_numpy(float)
    c = df["close"].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    p_l = PointBayesianLedger(m0=20.0, m1=15.0)
    s_l = CategoricalBayesianLedger(m0=20.0, m1=15.0)
    f_l = CategoricalBayesianLedger(m0=20.0, m1=15.0)

    for t in range(100 + HORIZON, start_idx):
        rh = o[t] / o[t - HORIZON + 1] - 1.0
        p_l.update(p1[t - HORIZON], rh)
        s_l.update(p2[t - HORIZON], rh)
        if t - HORIZON >= 252:
            f_l.update(p3[t - HORIZON], rh)

    eq = 1.0
    cur_pos = 0.0
    yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0
    in_mkt = 0
    eq_curve = np.zeros(n - start_idx)
    pos_curve = np.zeros(n - start_idx)
    pend_pos = 0.0
    pend_trade = False
    wp, ws, wf = weights
    live = {}

    for t in range(start_idx, n):
        dt = dates[t]
        yr = int(dt[:4])
        if t - HORIZON >= 100:
            rh = o[t] / o[t - HORIZON + 1] - 1.0
            p_l.update(p1[t - HORIZON], rh)
            s_l.update(p2[t - HORIZON], rh)
            if t - HORIZON >= 252:
                f_l.update(p3[t - HORIZON], rh)

        if t > start_idx:
            pnl_on = eq * cur_pos * (o[t] / c[t - 1] - 1.0)
            eq = max(1e-6, eq + pnl_on)
            yr_pnl += pnl_on

        if pend_trade:
            dl = abs(pend_pos - cur_pos)
            if dl > 1e-4:
                cost = eq * dl * SLIP
                eq = max(1e-6, eq - cost)
                yr_pnl -= cost
                cur_pos = pend_pos
                trades += 1
            pend_trade = False

        pnl_id = eq * cur_pos * (c[t] / o[t] - 1.0)
        eq = max(1e-6, eq + pnl_id)
        yr_pnl += pnl_id

        is_ye = (t == n - 1) or (dates[t + 1][:4] != dt[:4])
        if is_ye:
            loss_carry = [(y, l) for (y, l) in loss_carry if (yr - y) <= 3 and l > 0]
            if yr_pnl > 0:
                rg = yr_pnl
                nc = []
                for y, l in loss_carry:
                    if rg > 0:
                        u = min(rg, l)
                        rg -= u
                        l -= u
                    if l > 0:
                        nc.append((y, l))
                loss_carry = nc
                if rg > 0:
                    eq = max(1e-6, eq - rg * TAX)
            elif yr_pnl < 0:
                loss_carry.append((yr, -yr_pnl))
            yr_pnl = 0.0

        eq_curve[t - start_idx] = eq
        pos_curve[t - start_idx] = cur_pos
        if cur_pos > 0.05:
            in_mkt += 1

        pp = p_l.query(p1[t])
        sp = s_l.query(p2[t])
        fp = f_l.query(p3[t])

        mu_h = wp * pp["mu"] + ws * sp["mu"] + wf * fp["mu"]
        var_h = wp * pp["var"] + ws * sp["var"] + wf * fp["var"]
        t_st = wp * pp["t_stat"] + ws * sp["t_stat"] + wf * fp["t_stat"]

        raw_f = mu_h / max(2.0 * var_h, 1e-5)
        tgt = 0.0 if mu_h <= 0.0015 else float(np.clip(raw_f, 0.0, max_lev))
        if use_circuit_breaker and cb_cnt[t] >= 4:
            tgt = 0.0
        if abs(tgt - cur_pos) < deadband and not (tgt == 0.0 and cur_pos != 0.0):
            tgt = cur_pos

        if t == n - 1:
            live = dict(
                date=dt,
                close=float(c[t]),
                p1_state=p1[t],
                p1_mu=pp["mu"],
                p1_win=pp["win_p"],
                p1_n=pp["n_s"],
                p2_story=p2[t][0],
                p2_mu=sp["mu"],
                p2_up=sp["p_up"],
                p2_rng=sp["p_rng"],
                p2_dn=sp["p_dn"],
                p2_n=sp["n_s"],
                p3_frvp=p3[t][0],
                p3_mu=fp["mu"],
                p3_n=fp["n_s"],
                frvp52_val=float(fp52_df["val"].iat[t]),
                frvp52_poc=float(fp52_df["poc"].iat[t]),
                frvp52_vah=float(fp52_df["vah"].iat[t]),
                cb_count=int(cb_cnt[t]),
                fused_mu=mu_h,
                fused_t=t_st,
                cur_pos=cur_pos,
                recommended_pos=tgt,
            )

        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt
            pend_trade = True

    yrs = len(eq_curve) / 252.0
    cagr = (eq_curve[-1] ** (1.0 / yrs) - 1.0) * 100.0
    mdd = abs(float(((eq_curve / np.maximum.accumulate(eq_curve)) - 1.0).min() * 100.0))
    dr = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-12)
    sharpe = float(np.mean(dr) / max(np.std(dr), 1e-9) * math.sqrt(252))
    calmar = cagr / max(mdd, 0.1)

    return dict(
        net=round(float(eq_curve[-1]), 2),
        cagr=round(cagr, 1),
        mdd=round(mdd, 1),
        sharpe=round(sharpe, 2),
        calmar=round(calmar, 2),
        trades=trades,
        avg_lev=round(float(np.mean(pos_curve)), 2),
        in_mkt_pct=round(in_mkt / len(eq_curve) * 100.0, 1),
        dates=dates[start_idx:],
        eq_curve=eq_curve,
        pos_curve=pos_curve,
        live=live,
    )
