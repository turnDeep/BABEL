"""Empirical verification of Double Top (早期売り/減速) & Double Bottom (早期反転)
added to NQ-BEL TRIAD (strictly NQ=F daily OHLC ONLY, zero lookahead, 2000-2026).

Tests:
  1) Empirical 26-year +10d stats of causal DOUBLE_TOP (forming / neckline break) & DOUBLE_BOTTOM
  2) [TRIAD+DTDB-Story]: Adding DOUBLE_TOP & DOUBLE_BOTTOM into Pillar 2 (Story Ledger)
  3) [TRIAD+DT-EarlyTrim]: Adding causal Double-Top Early De-Risking (cap leverage at 0.5x or 0.0x
     when Double Top breaks neckline or rejects 2nd peak below SMA10)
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


def extract_story_with_dtdb(df: pd.DataFrame, mtf_zone_bits: list[int]) -> tuple[list[tuple[str, int, int]], np.ndarray, np.ndarray]:
    """Strictly causal Story sequence INCLUDING Double Top & Double Bottom + early-warning flags."""
    n = len(df)
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)

    sma10 = pd.Series(c).rolling(10).mean().to_numpy(float)
    sma20 = pd.Series(c).rolling(20).mean().to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    sma100 = pd.Series(c).rolling(100).mean().to_numpy(float)
    hi30 = pd.Series(h).rolling(30).max().shift(1).to_numpy(float)
    lo30 = pd.Series(l).rolling(30).min().shift(1).to_numpy(float)
    lr = np.diff(np.log(c), prepend=np.log(c[0]))
    vol20 = pd.Series(lr).rolling(20).std(ddof=1).to_numpy(float) * math.sqrt(252.0)

    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    stories: list[tuple[str, int, int]] = []
    dt_alert = np.zeros(n, dtype=int)  # 1 = Double Top early rejection, 2 = Double Top neckline break
    db_alert = np.zeros(n, dtype=int)  # 1 = Double Bottom confirmed bounce
    k = 3

    for t in range(n):
        if t >= 2 * k:
            p = t - k
            win_h = h[p - k:p + k + 1]
            win_l = l[p - k:p + k + 1]
            if h[p] == np.max(win_h) and h[p] > h[p - 1] and h[p] >= h[p + 1]:
                swing_highs.append((p, float(h[p])))
                if len(swing_highs) > 12:
                    swing_highs.pop(0)
            if l[p] == np.min(win_l) and l[p] < l[p - 1] and l[p] <= l[p + 1]:
                swing_lows.append((p, float(l[p])))
                if len(swing_lows) > 12:
                    swing_lows.pop(0)

        b_w = 1 if (np.isfinite(sma100[t]) and c[t] >= sma100[t]) else 0
        b_vol = 1 if (np.isfinite(vol20[t]) and vol20[t] <= 0.25) else 0

        if t < 100 or len(swing_highs) < 2 or len(swing_lows) < 2:
            stories.append(('NEUTRAL', b_w, b_vol))
            continue

        sh1_i, sh1 = swing_highs[-1]
        sh2_i, sh2 = swing_highs[-2]
        sl1_i, sl1 = swing_lows[-1]
        sl2_i, sl2 = swing_lows[-2]

        ma10_up = sma10[t] > sma10[t - 2]
        ma20_up = sma20[t] > sma20[t - 2]
        ma20_slope10 = abs(sma20[t] / sma20[t - 10] - 1.0)
        z_fresh = mtf_zone_bits[t]

        # --- Causal DOUBLE TOP (M-Top) Detection ---
        # Case A: Two confirmed swing highs within ±1.8%, 5..50 bars apart, with valley >= 2.0% deep
        is_dt_break = False
        is_dt_reject = False
        if 5 <= (sh1_i - sh2_i) <= 50 and (t - sh1_i) <= 15:
            diff_h = abs(sh1 / sh2 - 1.0)
            if diff_h <= 0.018:
                valley = float(np.min(l[sh2_i:sh1_i + 1]))
                depth_v = 1.0 - valley / max(sh1, sh2)
                if depth_v >= 0.020:
                    if c[t] < valley * 0.998:
                        is_dt_break = True
                        dt_alert[t] = 2
                    elif c[t] < sma10[t] and c[t] < o[t] and not ma10_up:
                        is_dt_reject = True
                        dt_alert[t] = 1
        # Case B: Live 2nd peak testing sh1 (within ±1.5% of sh1, 5..45 bars later) & immediate bearish rejection
        if not is_dt_break and not is_dt_reject and 5 <= (t - sh1_i) <= 45:
            valley_live = float(np.min(l[sh1_i:t]))
            if (1.0 - valley_live / sh1) >= 0.020:
                near_top = (h[t] >= sh1 * 0.985 or h[t - 1] >= sh1 * 0.985) and (c[t] <= sh1 * 1.003)
                rej_bar = (c[t] < o[t]) and (c[t] < l[t - 1] or c[t] < sma10[t])
                if near_top and rej_bar:
                    is_dt_reject = True
                    dt_alert[t] = 1

        # --- Causal DOUBLE BOTTOM (W-Bottom) Detection ---
        is_db_bo = False
        if 5 <= (sl1_i - sl2_i) <= 50 and (t - sl1_i) <= 15:
            diff_l = abs(sl1 / sl2 - 1.0)
            if diff_l <= 0.018:
                peak_w = float(np.max(h[sl2_i:sl1_i + 1]))
                if (peak_w / min(sl1, sl2) - 1.0) >= 0.020:
                    if c[t] > sma10[t] and c[t] > o[t] and (c[t] >= peak_w * 0.995 or ma10_up):
                        is_db_bo = True
                        db_alert[t] = 1
        if not is_db_bo and 5 <= (t - sl1_i) <= 45:
            peak_live = float(np.max(h[sl1_i:t]))
            if (peak_live / sl1 - 1.0) >= 0.020:
                near_bot = (l[t] <= sl1 * 1.015 or l[t - 1] <= sl1 * 1.015) and (c[t] >= sl1 * 0.997)
                bounce_bar = (c[t] > o[t]) and (c[t] > h[t - 1])
                if near_bot and bounce_bar:
                    is_db_bo = True
                    db_alert[t] = 1

        # Existing stories
        trap_reclaim = False
        if t - sl1_i <= 35:
            swept = (l[t] < sl1 * 0.998) or (l[t - 1] < sl1 * 0.998)
            reclaimed = (c[t] > sl1 * 1.001) and (c[t] > o[t])
            if swept and reclaimed:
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

        if is_dt_break:
            story = 'DT_BREAK'
        elif is_dt_reject:
            story = 'DT_REJECT'
        elif is_db_bo:
            story = 'DOUBLE_BOTTOM'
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

    return stories, dt_alert, db_alert


def simulate_triad_dtdb(
    df: pd.DataFrame,
    point_states: list[tuple],
    stories: list[tuple[str, int, int]],
    frvp_states: list[tuple[str, int, int]],
    dt_alert: np.ndarray,
    eval_start: str,
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
    max_lev: float = 3.0,
    dt_cap_mode: str = 'none',  # 'none' | 'break_flat' | 'break_half' | 'any_cap1'
) -> dict:
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    H = bel1.HORIZON
    p_ledger = bel1.BayesianExperienceLedger(m0=20.0, m1=15.0)
    s_ledger = nqs.StoryBayesianLedger(m0=20.0, m1=15.0)
    f_ledger = nqs.StoryBayesianLedger(m0=20.0, m1=15.0)
    for t in range(100 + H, start_idx):
        ret_h = o[t] / o[t - H + 1] - 1.0
        p_ledger.update(point_states[t - H], ret_h)
        s_ledger.update(stories[t - H], ret_h)
        if t - H >= 252:
            f_ledger.update(frvp_states[t - H], ret_h)

    eq = 1.0; cur_pos = 0.0; yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0; in_mkt = 0
    eq_curve = np.zeros(n - start_idx)
    pend_pos = 0.0; pend_trade = False
    wp, ws, wf = weights

    for t in range(start_idx, n):
        dt = dates[t]; yr = int(dt[:4])
        if t - H >= 100:
            ret_h = o[t] / o[t - H + 1] - 1.0
            p_ledger.update(point_states[t - H], ret_h)
            s_ledger.update(stories[t - H], ret_h)
            if t - H >= 252:
                f_ledger.update(frvp_states[t - H], ret_h)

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
        if cur_pos > 0.05: in_mkt += 1

        pp = p_ledger.query(point_states[t])
        sp = s_ledger.query(stories[t])
        fp = f_ledger.query(frvp_states[t])
        mu_h = wp * pp['mu'] + ws * sp['mu'] + wf * fp['mu']
        var_h = wp * pp['var'] + ws * sp['var'] + wf * fp['var']
        raw_f = mu_h / max(2.0 * var_h, 1e-5)
        tgt = 0.0 if mu_h <= 0.0015 else float(np.clip(raw_f, 0.0, max_lev))

        # Double-Top Early De-Risking Overlay
        if dt_cap_mode == 'break_flat' and dt_alert[t] == 2:
            tgt = 0.0
        elif dt_cap_mode == 'break_half' and dt_alert[t] == 2:
            tgt = min(tgt, 0.5 * max_lev)
        elif dt_cap_mode == 'any_cap1' and dt_alert[t] >= 1:
            tgt = 0.0 if dt_alert[t] == 2 else min(tgt, 1.0)

        if abs(tgt - cur_pos) < 0.50 and not (tgt == 0.0 and cur_pos != 0.0):
            tgt = cur_pos
        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt; pend_trade = True

    yrs = len(eq_curve) / 252.0
    cagr = (eq_curve[-1] ** (1.0 / yrs) - 1.0) * 100.0
    mdd = abs(float(((eq_curve / np.maximum.accumulate(eq_curve)) - 1.0).min() * 100.0))
    dr = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-12)
    sharpe = float(np.mean(dr) / max(np.std(dr), 1e-9) * math.sqrt(252))
    calmar = cagr / max(mdd, 0.1)
    return dict(net=round(float(eq_curve[-1]), 2), cagr=round(cagr, 1), mdd=round(mdd, 1),
                sh=round(sharpe, 2), cal=round(calmar, 2), tr=trades, s_ledger=s_ledger)


def main():
    df = vh.load_latest_nq()
    st_v3_bin, _, _ = bel3.extract_mtf_zone_states(df)
    stories_base = nqs.extract_story_sequence(df, [s[3] for s in st_v3_bin])
    stories_dtdb, dt_alert, db_alert = extract_story_with_dtdb(df, [s[3] for s in st_v3_bin])
    frvp52 = tri.extract_frvp52_states(df, st_v3_bin)

    # Empirical stats of DT / DB over 26 years
    r_tmp = simulate_triad_dtdb(df, st_v3_bin, stories_dtdb, frvp52, dt_alert, '2007-01-03')
    led = r_tmp['s_ledger']
    print('\n=== 26-YEAR EMPIRICAL STATS: DOUBLE TOP & DOUBLE BOTTOM (+10 Trading Days) ===')
    for k in ('DT_BREAK', 'DT_REJECT', 'DOUBLE_BOTTOM', 'INV_HS_BO', 'HS_TOP'):
        rec = led.p_stats.get(k)
        if rec and rec[0] > 0:
            n_ = rec[0]
            print(f"  {k:<15} | N={int(n_):4d} | Mean +10d: {rec[1]/n_*100:+6.2f}% | "
                  f"P(Up>+1.5%): {rec[3]/n_*100:5.1f}% | P(Dn<-1.5%): {rec[5]/n_*100:5.1f}%")

    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 112)
        print(f'  {lbl} | Kelly 0..3.0x (TRIAD-442)')
        print('=' * 112)
        for name, r in [
            ('[Base TRIAD-442] (DT/DBなし)',
             simulate_triad_dtdb(df, st_v3_bin, stories_base, frvp52, np.zeros(len(df), int), sd, dt_cap_mode='none')),
            ('[+DT/DB 学習のみ] (Story台帳に追加)',
             simulate_triad_dtdb(df, st_v3_bin, stories_dtdb, frvp52, dt_alert, sd, dt_cap_mode='none')),
            ('[+DT ネック割れ即撤退] (break_flat)',
             simulate_triad_dtdb(df, st_v3_bin, stories_dtdb, frvp52, dt_alert, sd, dt_cap_mode='break_flat')),
            ('[+DT ネック割れ半減]   (break_half)',
             simulate_triad_dtdb(df, st_v3_bin, stories_dtdb, frvp52, dt_alert, sd, dt_cap_mode='break_half')),
            ('[+DT 早期減速+即撤退]  (any_cap1)',
             simulate_triad_dtdb(df, st_v3_bin, stories_dtdb, frvp52, dt_alert, sd, dt_cap_mode='any_cap1')),
        ]:
            print(f"  {name:44s} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | "
                  f"MaxDD:{r['mdd']:5.1f}% | Sh:{r['sh']:.2f} | Cal:{r['cal']:.2f} | Tr:{r['tr']:4d}")


if __name__ == '__main__':
    main()
