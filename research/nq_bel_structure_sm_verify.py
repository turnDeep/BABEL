"""NQ-BEL TRIAD + Human Structure State Machine (UPTREND <-> RANGE <-> DOWNTREND).

Strictly causal (ZERO lookahead, NQ=F daily OHLC ONLY, 2000-09-18 .. 2026-12-08).
Models how a human trader draws support/resistance lines & transitions regimes:
  1. UPTREND   : Holds trend while close >= causal support (last confirmed Higher Low / trendline).
                 If support breaks -> transitions to RANGE (NOT immediate panic crash),
                 locking in horizontal box [box_lo, box_hi].
  2. RANGE     : Inside [box_lo, box_hi], suppresses frantic buy/sell whipsaws!
                 - Breaks ABOVE box_hi -> back to UPTREND
                 - Breaks BELOW box_lo (レンジ最安値割れ) -> DOWNTREND confirmed!
  3. DOWNTREND : Tracks descending resistance (last confirmed Lower High).
                 Stays defensive/Flat until close breaks above resistance -> RANGE / UPTREND.

Compares Base TRIAD-442 vs TRIAD + Structure State Machine on 20Y, 16.8Y, 10Y, and 1Y (2025-12..2026-12).
"""
from __future__ import annotations

import math
import pathlib
import sys
import numpy as np
import pandas as pd

SCRATCH = pathlib.Path(r'C:\Users\plane\.gemini\antigravity\brain\752e9438-3e84-4526-ad81-4c00edadf9e4\scratch')
sys.path.insert(0, str(SCRATCH))
import verify_ihs_ob_resistance as vh
import nq_bayesian_ledger_verify as bel1
import nq_bel_v3_zone_verify as bel3
import nq_story_verify as nqs
import nq_bel_triad_verify as tri


def build_human_structure_sm(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal 3-state machine: UPTREND / RANGE / DOWNTREND with horizontal box lines."""
    n = len(df)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)

    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []

    regime = ['RANGE'] * n
    box_lo_arr = np.full(n, np.nan)
    box_hi_arr = np.full(n, np.nan)

    cur_reg = 'UPTREND'
    box_lo = np.nan
    box_hi = np.nan
    sup_lvl = np.nan
    res_lvl = np.nan
    k = 3  # causal pivot lag

    for t in range(n):
        if t >= 2 * k:
            p = t - k
            if h[p] == np.max(h[p - k:p + k + 1]) and h[p] > h[p - 1] and h[p] >= h[p + 1]:
                swing_highs.append((p, float(h[p])))
                if len(swing_highs) > 10: swing_highs.pop(0)
            if l[p] == np.min(l[p - k:p + k + 1]) and l[p] < l[p - 1] and l[p] <= l[p + 1]:
                swing_lows.append((p, float(l[p])))
                if len(swing_lows) > 10: swing_lows.pop(0)

        if t < 60 or len(swing_highs) < 2 or len(swing_lows) < 2:
            regime[t] = 'RANGE'
            continue

        sh1_i, sh1 = swing_highs[-1]
        sl1_i, sl1 = swing_lows[-1]

        if cur_reg == 'UPTREND':
            # Support is the latest confirmed swing low (only ratchets up while in uptrend)
            if np.isnan(sup_lvl) or sl1 > sup_lvl:
                sup_lvl = sl1
            # Also track highest high in uptrend
            rec_hi = float(np.max(h[max(0, t - 30):t + 1]))
            box_hi = rec_hi
            box_lo = sup_lvl

            # Support broken? -> Enter RANGE (pullback/consolidation box) instead of whipsaw!
            if c[t] < sup_lvl * 0.997:
                cur_reg = 'RANGE'
                box_hi = rec_hi
                # Range floor = lowest of last 25 bars (or prev swing low)
                box_lo = float(np.min(l[max(0, t - 25):t + 1]))
                res_lvl = sh1

        elif cur_reg == 'RANGE':
            # Update box edges gently only if a new confirmed swing forms inside
            if c[t] > box_hi * 1.003:
                # Broke ABOVE range ceiling -> UPTREND!
                cur_reg = 'UPTREND'
                sup_lvl = max(sl1, box_lo)
            elif c[t] < box_lo * 0.997:
                # Broke BELOW range floor (レンジ最安値割れ!) -> DOWNTREND!
                cur_reg = 'DOWNTREND'
                res_lvl = min(sh1, box_hi) if sh1 > c[t] else box_hi
                box_hi = res_lvl
                box_lo = l[t]
            else:
                # Still inside range: keep box_lo / box_hi steady
                pass

        elif cur_reg == 'DOWNTREND':
            # Track descending resistance (latest confirmed Lower High above price)
            if sh1 > c[t] and (np.isnan(res_lvl) or sh1 < res_lvl):
                res_lvl = sh1
            box_hi = res_lvl
            box_lo = float(np.min(l[max(0, t - 25):t + 1]))

            # Broke ABOVE descending resistance (or SMA50 + last swing high)? -> Back to RANGE (bottoming) or UPTREND
            if c[t] > res_lvl * 1.003:
                if np.isfinite(sma50[t]) and c[t] > sma50[t]:
                    cur_reg = 'UPTREND'
                    sup_lvl = box_lo
                else:
                    cur_reg = 'RANGE'
                    box_hi = max(c[t] * 1.02, sma50[t] if np.isfinite(sma50[t]) else c[t] * 1.02)

        regime[t] = cur_reg
        box_lo_arr[t] = box_lo
        box_hi_arr[t] = box_hi

    return pd.DataFrame(dict(regime=regime, box_lo=box_lo_arr, box_hi=box_hi_arr))


def simulate_with_sm(
    df: pd.DataFrame, st_v3: list[tuple], stories: list[tuple], frvp52: list[tuple],
    sm_df: pd.DataFrame, eval_start: str, mode: str = 'base',
) -> dict:
    """Modes:
      - 'base'       : Original TRIAD-442 (no structure state machine)
      - 'freeze_rng' : Inside RANGE, freeze current position (no mid-range churn!), cap at 1.5x;
                       in DOWNTREND -> Flat 0.0x; in UPTREND -> full TRIAD (0..3x)
      - 'hold_rng15' : In UPTREND -> TRIAD (1.0x..3.0x, no panic full-exit while support holds!);
                       in RANGE -> hold calm 1.0x (zero churn inside box!);
                       in DOWNTREND -> 0.0x (Flat until resistance breaks!)
      - 'sm_filter'  : TRIAD-442 + ONLY suppress mid-range flips (wider deadband 1.2x inside RANGE,
                       and immediate 0.0x on RANGE -> DOWNTREND breakdown)
    """
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float); c = df['close'].to_numpy(float)
    reg = sm_df['regime'].tolist()
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    H = bel1.HORIZON
    p_l = bel1.BayesianExperienceLedger(20.0, 15.0)
    s_l = nqs.StoryBayesianLedger(20.0, 15.0)
    f_l = nqs.StoryBayesianLedger(20.0, 15.0)
    for t in range(100 + H, start_idx):
        rh = o[t] / o[t - H + 1] - 1.0
        p_l.update(st_v3[t - H], rh); s_l.update(stories[t - H], rh)
        if t - H >= 252: f_l.update(frvp52[t - H], rh)

    eq = 1.0; cur_pos = 0.0; yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0; trades_1y = 0
    eq_curve = np.zeros(n - start_idx)
    pend_pos = 0.0; pend_trade = False

    for t in range(start_idx, n):
        dt = dates[t]; yr = int(dt[:4])
        if t - H >= 100:
            rh = o[t] / o[t - H + 1] - 1.0
            p_l.update(st_v3[t - H], rh); s_l.update(stories[t - H], rh)
            if t - H >= 252: f_l.update(frvp52[t - H], rh)

        if t > start_idx:
            pnl_on = eq * cur_pos * (o[t] / c[t - 1] - 1.0)
            eq = max(1e-6, eq + pnl_on); yr_pnl += pnl_on

        if pend_trade:
            dl = abs(pend_pos - cur_pos)
            if dl > 1e-4:
                cost = eq * dl * bel1.SLIP
                eq = max(1e-6, eq - cost); yr_pnl -= cost
                cur_pos = pend_pos; trades += 1
                if dt >= '2025-12-08':
                    trades_1y += 1
            pend_trade = False

        pnl_id = eq * cur_pos * (c[t] / o[t] - 1.0)
        eq = max(1e-6, eq + pnl_id); yr_pnl += pnl_id

        is_ye = (t == n - 1) or (dates[t + 1][:4] != dt[:4])
        if is_ye:
            loss_carry = [(y, l) for (y, l) in loss_carry if (yr - y) <= 3 and l > 0]
            if yr_pnl > 0:
                rg = yr_pnl; nc = []
                for y, l in loss_carry:
                    if rg > 0: u = min(rg, l); rg -= u; l -= u
                    if l > 0: nc.append((y, l))
                loss_carry = nc
                if rg > 0: eq = max(1e-6, eq - rg * bel1.TAX)
            elif yr_pnl < 0:
                loss_carry.append((yr, -yr_pnl))
            yr_pnl = 0.0

        eq_curve[t - start_idx] = eq

        pp = p_l.query(st_v3[t]); sp = s_l.query(stories[t]); fp = f_l.query(frvp52[t])
        mu_h = 0.4 * pp['mu'] + 0.4 * sp['mu'] + 0.2 * fp['mu']
        var_h = 0.4 * pp['var'] + 0.4 * sp['var'] + 0.2 * fp['var']
        raw_f = mu_h / max(2.0 * var_h, 1e-5)
        base_tgt = 0.0 if mu_h <= 0.0015 else float(np.clip(raw_f, 0.0, 3.0))

        rg_now = reg[t]
        rg_prev = reg[t - 1] if t > 0 else rg_now

        if mode == 'base':
            tgt = base_tgt
            if abs(tgt - cur_pos) < 0.50 and not (tgt == 0.0 and cur_pos != 0.0):
                tgt = cur_pos

        elif mode == 'freeze_rng':
            if rg_now == 'DOWNTREND':
                tgt = 0.0
            elif rg_now == 'RANGE':
                # Freeze inside range! Only adjust on entering range (cap at 1.5x)
                tgt = min(cur_pos, 1.5) if rg_prev != 'RANGE' else cur_pos
            else:  # UPTREND
                tgt = base_tgt
                if abs(tgt - cur_pos) < 0.60 and not (tgt == 0.0 and cur_pos != 0.0):
                    tgt = cur_pos

        elif mode == 'hold_rng15':
            if rg_now == 'DOWNTREND':
                tgt = 0.0
            elif rg_now == 'RANGE':
                tgt = 1.0  # Calm 1.0x inside range box -> ZERO mid-range churn!
            else:  # UPTREND: stay at least 1.0x while support holds, scale up to 3.0x by TRIAD
                tgt = max(1.0, base_tgt)
                if abs(tgt - cur_pos) < 0.60:
                    tgt = cur_pos

        elif mode == 'sm_filter':
            if rg_now == 'DOWNTREND':
                # In downtrend, only allow entry if TRIAD is very strongly positive (e.g. bottoming reclaim)
                tgt = 0.0 if mu_h <= 0.0040 else min(base_tgt, 1.5)
            elif rg_now == 'RANGE':
                # Inside range: huge deadband (1.2x) so it never whipsaws back and forth!
                tgt = base_tgt
                if abs(tgt - cur_pos) < 1.20:
                    tgt = cur_pos
            else:  # UPTREND
                tgt = base_tgt
                if abs(tgt - cur_pos) < 0.60 and not (tgt == 0.0 and cur_pos != 0.0):
                    tgt = cur_pos

        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt; pend_trade = True

    yrs = len(eq_curve) / 252.0
    cagr = (eq_curve[-1] ** (1.0 / yrs) - 1.0) * 100.0
    mdd = abs(float(((eq_curve / np.maximum.accumulate(eq_curve)) - 1.0).min() * 100.0))
    dr = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-12)
    sh = float(np.mean(dr) / max(np.std(dr), 1e-9) * math.sqrt(252))
    cal = cagr / max(mdd, 0.1)

    sub_dates = dates[start_idx:]
    i1y = next((i for i, d in enumerate(sub_dates) if d >= '2025-12-08'), 0)
    r1y = (eq_curve[-1] / eq_curve[i1y] - 1.0) * 100.0
    dd1y = abs(float(((eq_curve[i1y:] / np.maximum.accumulate(eq_curve[i1y:])) - 1.0).min() * 100.0))
    return dict(net=round(float(eq_curve[-1]), 2), cagr=round(cagr, 1), mdd=round(mdd, 1),
                sh=round(sh, 2), cal=round(cal, 2), tr=trades, tr1y=trades_1y,
                r1y=round(r1y, 1), dd1y=round(dd1y, 1))


def main():
    df = vh.load_latest_nq()
    st_v3, _, _ = bel3.extract_mtf_zone_states(df)
    stories = nqs.extract_story_sequence(df, [s[3] for s in st_v3])
    frvp52 = tri.extract_frvp52_states(df, st_v3)
    sm_df = build_human_structure_sm(df)

    # Show 2026 regime transitions
    print('\n=== 2025-12〜2026-12 人間型レジーム状態遷移ログ (UPTREND <-> RANGE <-> DOWNTREND) ===')
    dates = df['date'].tolist(); c = df['close'].to_numpy(float)
    regs = sm_df['regime'].tolist()
    for i in range(1, len(df)):
        if dates[i] >= '2025-12-01' and regs[i] != regs[i - 1]:
            print(f"  {dates[i]} | {regs[i-1]:<9} -> {regs[i]:<9} | NQ={c[i]:8,.1f} | "
                  f"Box=[{sm_df['box_lo'].iat[i]:,.0f} .. {sm_df['box_hi'].iat[i]:,.0f}]")
    print(f"  {dates[-1]} | 現在レジーム: {regs[-1]} | NQ={c[-1]:8,.1f} | "
          f"Box=[{sm_df['box_lo'].iat[-1]:,.0f} .. {sm_df['box_hi'].iat[-1]:,.0f}]")

    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-08)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-08)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-08)', '2016-12-01'),
    ]:
        print('\n' + '=' * 120)
        print(f'  {lbl} | TRIAD-442 vs 人間型レンジ・トレンド状態遷移マシン')
        print('=' * 120)
        for nm, md in [
            ('[Base] TRIAD-442 (現行・レンジ内売買あり)',     'base'),
            ('[SM-1] レンジ内フリーズ＋下落トレンド0x',       'freeze_rng'),
            ('[SM-2] 上昇1〜3x / レンジ1.0x固定 / 下落0x',    'hold_rng15'),
            ('[SM-3] レンジ内不感帯1.2x＋下落トレンド抑制',   'sm_filter'),
        ]:
            r = simulate_with_sm(df, st_v3, stories, frvp52, sm_df, sd, mode=md)
            print(f"  {nm:<40} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                  f"Sh:{r['sh']:.2f} | Cal:{r['cal']:.2f} | Tr:{r['tr']:4d} | 直近1年:{r['r1y']:+5.1f}% (Tr1Y:{r['tr1y']:2d}回)")


if __name__ == '__main__':
    main()
