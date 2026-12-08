"""Empirical verification of Multi-Step Bearish / Distribution Stories (売り側の時系列ストーリー)
on NQ=F (2000-2026, strictly causal, ZERO lookahead, NQ=F daily OHLC ONLY).

3 Multi-Step Bearish Stories:
  1. BEAR_RETEST_FAIL (レジサポ転換・戻り売り確定):
       Broke below SMA50 (or 60d VAL) within last 3..15 bars -> bounced back up toward SMA20/SMA50
       -> rejected with bearish close (close < open & close < SMA20 & close < SMA50)
  2. BULL_TRAP_UTAD (高値ブレイク失敗・ブルトラップ):
       Made a new 20d high within last 2..6 bars -> failed and closed back below prior 20d high & SMA10
       with bearish close
  3. DIST_CASCADE (高値切下げ＋安値更新の連続崩壊):
       Confirmed Lower High (sh1 < sh2) -> then broke below prior confirmed swing low (c < sl1)
       with SMA10 < SMA20 sloping down

Tests:
  - 26-year empirical +10d Mean, P(Up>+1.5%), P(Dn<-1.5%) for each Sell Story
  - Walk-forward impact on TRIAD-442 (20Y / 16.8Y / 10Y):
      (1) Purely added to Pillar 2 Bayesian Story Ledger (zero hardcoded exit)
      (2) Used as Flat De-Risking signal
      (3) Used as -0.5x Short signal (testing if story-based shorting works on NQ=F)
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


def extract_stories_with_sell(df: pd.DataFrame, mtf_zone_bits: list[int]) -> tuple[list[tuple[str, int, int]], np.ndarray]:
    n = len(df)
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)

    sma10 = pd.Series(c).rolling(10).mean().to_numpy(float)
    sma20 = pd.Series(c).rolling(20).mean().to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    sma100 = pd.Series(c).rolling(100).mean().to_numpy(float)
    hi20_prev = pd.Series(h).rolling(20).max().shift(1).to_numpy(float)
    hi30 = pd.Series(h).rolling(30).max().shift(1).to_numpy(float)
    lo30 = pd.Series(l).rolling(30).min().shift(1).to_numpy(float)
    lr = np.diff(np.log(c), prepend=np.log(c[0]))
    vol20 = pd.Series(lr).rolling(20).std(ddof=1).to_numpy(float) * math.sqrt(252.0)

    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    stories: list[tuple[str, int, int]] = []
    sell_story_flag = np.zeros(n, dtype=int)  # 1=BEAR_RETEST_FAIL, 2=BULL_TRAP_UTAD, 3=DIST_CASCADE

    # Track recent causal events for multi-step sell sequences
    last_sma50_break_t = -999
    last_bo20_t = -999
    last_bo20_lvl = 0.0
    k = 3

    for t in range(n):
        if t >= 2 * k:
            p = t - k
            win_h = h[p - k:p + k + 1]
            win_l = l[p - k:p + k + 1]
            if h[p] == np.max(win_h) and h[p] > h[p - 1] and h[p] >= h[p + 1]:
                swing_highs.append((p, float(h[p])))
                if len(swing_highs) > 12: swing_highs.pop(0)
            if l[p] == np.min(win_l) and l[p] < l[p - 1] and l[p] <= l[p + 1]:
                swing_lows.append((p, float(l[p])))
                if len(swing_lows) > 12: swing_lows.pop(0)

        b_w = 1 if (np.isfinite(sma100[t]) and c[t] >= sma100[t]) else 0
        b_vol = 1 if (np.isfinite(vol20[t]) and vol20[t] <= 0.25) else 0

        if t < 100 or len(swing_highs) < 2 or len(swing_lows) < 2:
            stories.append(('NEUTRAL', b_w, b_vol))
            continue

        # Track Step-1 events causally
        if c[t - 1] >= sma50[t - 1] and c[t] < sma50[t]:
            last_sma50_break_t = t
        if np.isfinite(hi20_prev[t]) and h[t] > hi20_prev[t] and c[t] > hi20_prev[t]:
            last_bo20_t = t
            last_bo20_lvl = hi20_prev[t]

        sh1_i, sh1 = swing_highs[-1]; sh2_i, sh2 = swing_highs[-2]
        sl1_i, sl1 = swing_lows[-1]; sl2_i, sl2 = swing_lows[-2]
        ma10_up = sma10[t] > sma10[t - 2]
        ma20_up = sma20[t] > sma20[t - 2]
        ma20_slope10 = abs(sma20[t] / sma20[t - 10] - 1.0)
        z_fresh = mtf_zone_bits[t]

        # --- Multi-Step Sell Story 1: BEAR_RETEST_FAIL ---
        # Broke SMA50 3..18 bars ago -> bounced toward SMA20/SMA50 -> rejected bearish
        bear_retest_fail = False
        if 3 <= (t - last_sma50_break_t) <= 18 and c[t] < sma50[t] and c[t] < sma20[t]:
            # Was there a bounce/retest attempt in last 3 bars touching near SMA20 or SMA50?
            recent_hi = float(np.max(h[t - 2:t + 1]))
            retested = (recent_hi >= sma20[t] * 0.992) or (recent_hi >= sma50[t] * 0.990)
            if retested and c[t] < o[t] and c[t] < c[t - 1]:
                bear_retest_fail = True
                sell_story_flag[t] = 1

        # --- Multi-Step Sell Story 2: BULL_TRAP_UTAD ---
        # Broke 20d high 2..6 bars ago -> failed back below breakout level & SMA10 with bearish close
        bull_trap_utad = False
        if 2 <= (t - last_bo20_t) <= 6 and c[t] < last_bo20_lvl * 0.995 and c[t] < sma10[t] and c[t] < o[t]:
            bull_trap_utad = True
            if sell_story_flag[t] == 0:
                sell_story_flag[t] = 2

        # --- Multi-Step Sell Story 3: DIST_CASCADE (LH + LL confirmed breakdown) ---
        dist_cascade = False
        if (t - sh2_i) <= 50 and sh1 < sh2 * 0.995 and c[t] < sl1 * 0.997 and sma10[t] < sma20[t] and not ma20_up:
            dist_cascade = True
            if sell_story_flag[t] == 0:
                sell_story_flag[t] = 3

        # Existing buy/neutral stories
        trap_reclaim = False
        if t - sl1_i <= 35:
            swept = (l[t] < sl1 * 0.998) or (l[t - 1] < sl1 * 0.998)
            if swept and (c[t] > sl1 * 1.001) and (c[t] > o[t]):
                trap_reclaim = True

        inv_hs_bo = inv_hs_rs = False
        head_i, head_p = (sl1_i, sl1) if sl1 <= sl2 else (sl2_i, sl2)
        if (t - head_i) <= 45 and head_p < sma50[head_i] and sh1_i > head_i:
            min_after_sh = float(np.min(l[sh1_i:t + 1]))
            if min_after_sh > head_p * 1.003 and c[t] > head_p * 1.01 and min_after_sh < sh1 * 0.985:
                if c[t] > sh1 * 0.998 or (c[t] >= sma20[t] and ma10_up and ma20_up):
                    inv_hs_bo = True
                else:
                    inv_hs_rs = True

        hs_top = False
        if (t - sh2_i) <= 45 and sh2 > sma50[sh2_i] and sh1 < sh2 * 0.997:
            if (not ma20_up) and c[t] < sma20[t] and (c[t] < sl1 * 1.005 or c[t] < sma50[t]):
                hs_top = True

        is_range = False; box_pos = 0.5
        if np.isfinite(hi30[t]) and np.isfinite(lo30[t]):
            box_w = (hi30[t] - lo30[t]) / max(c[t], 1e-6)
            if ma20_slope10 < 0.012 and 0.025 <= box_w <= 0.12 and lo30[t] <= c[t] <= hi30[t]:
                is_range = True
                box_pos = (c[t] - lo30[t]) / max(hi30[t] - lo30[t], 1e-6)

        if dist_cascade:
            story = 'DIST_CASCADE'
        elif bear_retest_fail:
            story = 'BEAR_RETEST_FAIL'
        elif bull_trap_utad:
            story = 'BULL_TRAP_UTAD'
        elif trap_reclaim:
            story = 'TRAP_RECLAIM'
        elif inv_hs_bo:
            story = 'INV_HS_BO'
        elif hs_top:
            story = 'HS_TOP'
        elif inv_hs_rs:
            story = 'INV_HS_RS'
        elif c[t] >= sma50[t] and (sh1 >= sh2 * 0.995 or sl1 >= sl2 * 0.995):
            story = 'BULL_PULLBACK' if z_fresh >= 1 else 'BULL_TREND'
        elif is_range:
            story = 'RANGE_LOW' if box_pos <= 0.40 else 'RANGE_HIGH'
        elif c[t] < sma50[t] and (sh1 < sh2 or sl1 < sl2) and not ma20_up:
            story = 'BEAR_TREND'
        else:
            story = 'NEUTRAL'

        stories.append((story, b_w, b_vol))

    return stories, sell_story_flag


def sim_sell_stories(
    df: pd.DataFrame, st_v3: list[tuple], stories: list[tuple], frvp52: list[tuple],
    sell_flag: np.ndarray, eval_start: str, overlay: str = 'none',
) -> dict:
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float); c = df['close'].to_numpy(float)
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
    trades = 0; eq_curve = np.zeros(n - start_idx)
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
        tgt = 0.0 if mu_h <= 0.0015 else float(np.clip(raw_f, 0.0, 3.0))

        if overlay == 'sell_flat' and sell_flag[t] in (1, 3):
            tgt = 0.0
        elif overlay == 'sell_short' and sell_flag[t] in (1, 3) and mu_h < 0.0:
            tgt = -0.5

        if abs(tgt - cur_pos) < 0.50 and not (tgt <= 0.0 and cur_pos > 0.0):
            tgt = cur_pos
        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt; pend_trade = True

    yrs = len(eq_curve) / 252.0
    cagr = (eq_curve[-1] ** (1.0 / yrs) - 1.0) * 100.0
    mdd = abs(float(((eq_curve / np.maximum.accumulate(eq_curve)) - 1.0).min() * 100.0))
    dr = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-12)
    sh = float(np.mean(dr) / max(np.std(dr), 1e-9) * math.sqrt(252))
    cal = cagr / max(mdd, 0.1)
    return dict(net=round(float(eq_curve[-1]), 2), cagr=round(cagr, 1), mdd=round(mdd, 1),
                sh=round(sh, 2), cal=round(cal, 2), tr=trades, s_ledger=s_l)


def main():
    df = vh.load_latest_nq()
    st_v3, _, _ = bel3.extract_mtf_zone_states(df)
    stories_base = nqs.extract_story_sequence(df, [s[3] for s in st_v3])
    stories_sell, sell_flag = extract_stories_with_sell(df, [s[3] for s in st_v3])
    frvp52 = tri.extract_frvp52_states(df, st_v3)

    r_tmp = sim_sell_stories(df, st_v3, stories_sell, frvp52, sell_flag, '2007-01-03')
    led = r_tmp['s_ledger']
    print('\n=== 26-YEAR EMPIRICAL STATS: MULTI-STEP SELL STORIES (+10 Trading Days) ===')
    for k in ('BEAR_RETEST_FAIL', 'BULL_TRAP_UTAD', 'DIST_CASCADE', 'HS_TOP'):
        rec = led.p_stats.get(k)
        if rec and rec[0] > 0:
            n_ = rec[0]
            print(f"  {k:<18} | N={int(n_):4d} | Mean +10d: {rec[1]/n_*100:+6.2f}% | "
                  f"P(Up>+1.5%): {rec[3]/n_*100:5.1f}% | P(Dn<-1.5%): {rec[5]/n_*100:5.1f}%")

    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 112)
        print(f'  {lbl} | TRIAD-442 (0..3x) 売りストーリー統合検証')
        print('=' * 112)
        for name, r in [
            ('[Base TRIAD-442] (現行)',
             sim_sell_stories(df, st_v3, stories_base, frvp52, np.zeros(len(df), int), sd, overlay='none')),
            ('[+売りストーリーをベイズ学習に追加のみ]',
             sim_sell_stories(df, st_v3, stories_sell, frvp52, sell_flag, sd, overlay='none')),
            ('[+売りストーリー(戻り売り/崩壊)で即ノーポジ]',
             sim_sell_stories(df, st_v3, stories_sell, frvp52, sell_flag, sd, overlay='sell_flat')),
            ('[+売りストーリー＋負期待値で -0.5xショート]',
             sim_sell_stories(df, st_v3, stories_sell, frvp52, sell_flag, sd, overlay='sell_short')),
        ]:
            print(f"  {name:<44} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | "
                  f"MaxDD:{r['mdd']:5.1f}% | Sh:{r['sh']:.2f} | Cal:{r['cal']:.2f} | Tr:{r['tr']:4d}")


if __name__ == '__main__':
    main()
