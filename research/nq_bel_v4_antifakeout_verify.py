"""Pure NQ=F Sequential Bayesian Experience Ledger v4 (NQ-BEL v4):
Tests strictly causal Anti-Fakeout (ダマシ・往復ビンタ防止) upgrades on top of v3:
  1. Schmitt-Trigger Hysteresis on SMA100 (±1.0%), SMA50 (±0.8%), Vol20 (23%/27%)
  2. MTF Zone Latch (holds fresh 1D/1W HQ demand signal for 5 trading days unless zone breaks)
  3. Bull-Trap / Upper-Wick Rejection filter on 20d high breakouts (no buying shooting stars)
  4. Execution Anti-Whipsaw: 2-day confirmation on Flat<->Long flips (except panic drop >2.5%)
     + wider Kelly deadband (0.50x) to eliminate daily micro-churn
Strictly NQ=F daily OHLC ONLY, ZERO lookahead, Japan futures 20.315% tax + 2 bps slippage.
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


def extract_antifakeout_states(
    df: pd.DataFrame, latch_days: int = 5,
) -> tuple[list[tuple], list[tuple], np.ndarray]:
    """Strictly causal 5-bit state with Schmitt hysteresis, zone latch, and bull-trap filter."""
    n = len(df)
    dates = pd.to_datetime(df['date'])
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)

    sma10 = pd.Series(c).rolling(10).mean().to_numpy(float)
    sma20 = pd.Series(c).rolling(20).mean().to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    sma100 = pd.Series(c).rolling(100).mean().to_numpy(float)
    hi20_prev = pd.Series(h).rolling(20).max().shift(1).to_numpy(float)

    lr = np.diff(np.log(c), prepend=np.log(c[0]))
    vol20 = pd.Series(lr).rolling(20).std(ddof=1).to_numpy(float) * math.sqrt(252.0)

    d_zones: list[dict] = []
    d_bear_fvgs: list[dict] = []
    w_bars: list[tuple[float, float, float, float]] = []
    w_zones: list[dict] = []
    w_bear_fvgs: list[dict] = []
    cur_wk = None
    wk_o = wk_h = wk_l = wk_c = 0.0

    # Schmitt-trigger persistent bits
    b_w_state = 0
    b_st_state = 0
    b_vol_state = 1

    # Zone latches: (remaining_days, invalidation_low)
    d_latch_rem = 0; d_latch_lo = 0.0
    w_latch_rem = 0; w_latch_lo = 0.0

    states_bin: list[tuple] = []
    states_tri: list[tuple] = []

    for t in range(n):
        iso = dates.iloc[t].isocalendar()
        wk_id = (int(iso.year), int(iso.week))

        # 1) Causal weekly bar rollover
        if cur_wk is None:
            cur_wk = wk_id
            wk_o, wk_h, wk_l, wk_c = o[t], h[t], l[t], c[t]
        elif wk_id != cur_wk:
            w_bars.append((wk_o, wk_h, wk_l, wk_c))
            wt = len(w_bars) - 1
            wo, wh, wl, wc = w_bars[wt]

            nw_z = []
            for z in w_zones:
                age_w = wt - z['birth']
                max_w = 13 if z['kind'] == 'OB' else (26 if z['kind'] == 'FVG' else 4)
                if age_w > max_w or wc < z['lo'] * 0.995:
                    continue
                if wl <= z['hi'] and wh >= z['lo'] and (wt - z['last_touch'] >= 2):
                    z['touches'] += 1
                    z['last_touch'] = wt
                if z['touches'] <= 2:
                    nw_z.append(z)
            w_zones = nw_z

            nw_bf = []
            for bf in w_bear_fvgs:
                if wt - bf['birth'] > 26:
                    continue
                if wc > bf['hi'] * 1.002:
                    w_zones.append(dict(kind='IFVG', birth=wt, lo=bf['lo'], hi=bf['hi'], touches=0, last_touch=wt))
                else:
                    nw_bf.append(bf)
            w_bear_fvgs = nw_bf

            if wt >= 3:
                if wl > w_bars[wt - 2][1] and (wl - w_bars[wt - 2][1]) / wc >= 0.002:
                    w_zones.append(dict(kind='FVG', birth=wt, lo=w_bars[wt - 2][1], hi=wl, touches=0, last_touch=wt))
                if wh < w_bars[wt - 2][2] and (w_bars[wt - 2][2] - wh) / wc >= 0.002:
                    w_bear_fvgs.append(dict(birth=wt, lo=wh, hi=w_bars[wt - 2][2]))
                if wt >= 8 and w_bars[wt - 3][3] < w_bars[wt - 3][0]:
                    imp = max(w_bars[wt - 2][3], w_bars[wt - 1][3], wc) / w_bars[wt - 3][3] - 1.0
                    prev_hi = max(w_bars[k][1] for k in range(wt - 8, wt - 3))
                    if imp >= 0.045 and max(w_bars[wt - 2][3], w_bars[wt - 1][3], wc) > prev_hi:
                        w_zones.append(dict(kind='OB', birth=wt, lo=w_bars[wt - 3][2], hi=w_bars[wt - 3][1], touches=0, last_touch=wt))

            cur_wk = wk_id
            wk_o, wk_h, wk_l, wk_c = o[t], h[t], l[t], c[t]
        else:
            wk_h = max(wk_h, h[t]); wk_l = min(wk_l, l[t]); wk_c = c[t]

        # 2) Weekly HQ touch + Latch
        if w_latch_rem > 0:
            if c[t] < w_latch_lo * 0.995:
                w_latch_rem = 0
            else:
                w_latch_rem -= 1
        for z in w_zones:
            if z['touches'] >= 2:
                continue
            lo, hi = z['lo'], z['hi']
            hit = False
            if z['kind'] in ('OB', 'IFVG'):
                hit = (l[t] <= hi * 1.005 and l[t] >= lo * 0.998 and c[t] >= lo)
            else:
                hit = (l[t] <= hi * 1.005 and h[t] >= lo * 0.995 and c[t] >= lo)
            if hit:
                w_latch_rem = latch_days
                w_latch_lo = lo
                break
        w_hq = 1 if w_latch_rem > 0 else 0

        # 3) Daily HQ touch + Latch
        if d_latch_rem > 0:
            if c[t] < d_latch_lo * 0.995:
                d_latch_rem = 0
            else:
                d_latch_rem -= 1
        nd_z = []
        for z in d_zones:
            age = t - z['birth']
            max_d = 5 if z['kind'] in ('FVG', 'IFVG') else 20
            if age > max_d or c[t] < z['lo'] * 0.995:
                continue
            lo, hi = z['lo'], z['hi']
            width = max(hi - lo, 1e-6)
            if l[t] <= hi and h[t] >= lo:
                depth = (hi - l[t]) / width
                is_sweep = (l[t] < lo and c[t] >= lo)
                is_ce = (0.30 <= depth <= 0.70 and c[t] >= lo)
                is_ifvg_top = (z['kind'] == 'IFVG' and depth < 0.30 and c[t] >= hi)
                if (is_sweep or is_ce or is_ifvg_top) and c[t] >= hi * 0.998 and z['touches'] < 2:
                    d_latch_rem = latch_days
                    d_latch_lo = lo
                if t - z['last_touch'] >= 3:
                    z['touches'] += 1
                    z['last_touch'] = t
            if z['touches'] <= 2:
                nd_z.append(z)
        d_zones = nd_z
        d_hq = 1 if d_latch_rem > 0 else 0

        nd_bf = []
        for bf in d_bear_fvgs:
            if t - bf['birth'] > 20:
                continue
            if c[t] > bf['hi'] * 1.002:
                d_zones.append(dict(kind='IFVG', birth=t, lo=bf['lo'], hi=bf['hi'], touches=0, last_touch=t))
            else:
                nd_bf.append(bf)
        d_bear_fvgs = nd_bf

        if t >= 3:
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) / c[t] >= 0.002:
                d_zones.append(dict(kind='FVG', birth=t, lo=h[t - 2], hi=l[t], touches=0, last_touch=t))
            if h[t] < l[t - 2] and (l[t - 2] - h[t]) / c[t] >= 0.002:
                d_bear_fvgs.append(dict(birth=t, lo=h[t], hi=l[t - 2]))
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= 0.025 and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    d_zones.append(dict(kind='OB', birth=t, lo=l[t - 3], hi=h[t - 3], touches=0, last_touch=t))

        # 4) Schmitt-Trigger Hysteresis on Trend, Structure & Vol (kills fakeout flip-flops!)
        if np.isfinite(sma100[t]):
            if b_w_state == 0 and c[t] >= sma100[t] * 1.010:
                b_w_state = 1
            elif b_w_state == 1 and c[t] <= sma100[t] * 0.990:
                b_w_state = 0

        # Bull-trap filter: ignore 20d breakout if upper wick > 60% of candle range (shooting star)
        rng = max(h[t] - l[t], 1e-6)
        up_wick_ratio = (h[t] - max(o[t], c[t])) / rng
        clean_bo = (np.isfinite(hi20_prev[t]) and c[t] > hi20_prev[t] and up_wick_ratio < 0.60)
        if np.isfinite(sma50[t]):
            if b_st_state == 0 and (c[t] >= sma50[t] * 1.008 or clean_bo):
                b_st_state = 1
            elif b_st_state == 1 and c[t] <= sma50[t] * 0.992 and not clean_bo:
                b_st_state = 0

        if np.isfinite(vol20[t]):
            if b_vol_state == 0 and vol20[t] <= 0.23:
                b_vol_state = 1
            elif b_vol_state == 1 and vol20[t] >= 0.27:
                b_vol_state = 0

        b_ma = 1 if (t >= 3 and np.isfinite(sma20[t - 3]) and sma10[t] > sma10[t - 3] and sma20[t] > sma20[t - 3]) else 0

        z_bin = 1 if (w_hq == 1 or d_hq == 1) else 0
        z_tri = 2 if w_hq == 1 else (1 if d_hq == 1 else 0)
        states_bin.append((b_w_state, b_ma, b_st_state, z_bin, b_vol_state))
        states_tri.append((b_w_state, b_ma, b_st_state, z_tri, b_vol_state))

    return states_bin, states_tri, vol20


def simulate_antifakeout(
    df: pd.DataFrame, states: list[tuple], eval_start: str,
    mode: str = 'kelly', max_lev: float = 2.0,
    confirm_days: int = 2, deadband: float = 0.50,
) -> dict:
    """Strictly causal walk-forward simulator with 2-day fakeout confirmation + wider deadband."""
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    H = bel1.HORIZON
    ledger = bel1.BayesianExperienceLedger(m0=20.0, m1=15.0)
    for t in range(100 + H, start_idx):
        ledger.update(states[t - H], o[t] / o[t - H + 1] - 1.0)

    eq = 1.0; cur_pos = 0.0; yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0; in_mkt = 0
    eq_curve = np.zeros(n - start_idx)
    lev_hist = np.zeros(n - start_idx)
    pend_pos = 0.0; pend_trade = False

    # Confirmation counters for Flat <-> In-Market transitions
    enter_streak = 0
    exit_streak = 0
    last_post = {}

    for t in range(start_idx, n):
        dt = dates[t]; yr = int(dt[:4])
        if t - H >= 100:
            ledger.update(states[t - H], o[t] / o[t - H + 1] - 1.0)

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
        lev_hist[t - start_idx] = cur_pos
        if cur_pos > 0.05: in_mkt += 1

        post = ledger.query(states[t])
        last_post = post
        mu_h, var_h, t_st = post['mu'], post['var'], post['t_stat']
        day_ret = (c[t] / c[t - 1] - 1.0) if t > 0 else 0.0
        panic_drop = (day_ret <= -0.025)  # Bypass exit confirmation on -2.5% crash bar

        if mode == 'long_flat':
            want_in = (mu_h > 0.0035 and t_st > 0.6)
            want_out = (mu_h < 0.0)
            if cur_pos == 0.0:
                enter_streak = enter_streak + 1 if want_in else 0
                exit_streak = 0
                tgt = max_lev if enter_streak >= confirm_days else 0.0
            else:
                exit_streak = exit_streak + 1 if want_out else 0
                enter_streak = 0
                tgt = 0.0 if (exit_streak >= confirm_days or (want_out and panic_drop)) else cur_pos
        else:
            raw_f = mu_h / max(2.0 * var_h, 1e-5)
            want_in = (mu_h > 0.0020)
            want_out = (mu_h <= 0.0010)
            if cur_pos == 0.0:
                enter_streak = enter_streak + 1 if want_in else 0
                exit_streak = 0
                tgt = float(np.clip(raw_f, 0.0, max_lev)) if enter_streak >= confirm_days else 0.0
            else:
                if want_out:
                    exit_streak += 1
                    tgt = 0.0 if (exit_streak >= confirm_days or panic_drop) else cur_pos
                else:
                    exit_streak = 0
                    cand = float(np.clip(raw_f, 0.0, max_lev))
                    tgt = cand if abs(cand - cur_pos) >= deadband else cur_pos

        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt; pend_trade = True

    yrs = len(eq_curve) / 252.0
    cagr = (eq_curve[-1] ** (1.0 / yrs) - 1.0) * 100.0
    mdd = abs(float(((eq_curve / np.maximum.accumulate(eq_curve)) - 1.0).min() * 100.0))
    dr = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-12)
    sharpe = float(np.mean(dr) / max(np.std(dr), 1e-9) * math.sqrt(252))
    calmar = cagr / max(mdd, 0.1)
    return dict(
        net=round(float(eq_curve[-1]), 2), cagr=round(cagr, 1), mdd=round(mdd, 1),
        sharpe=round(sharpe, 2), calmar=round(calmar, 2),
        trades=trades, avg_lev=round(float(np.mean(lev_hist)), 2),
        in_mkt_pct=round(in_mkt / len(eq_curve) * 100.0, 1),
        last_post=last_post, last_state=states[-1],
    )


def main():
    df = vh.load_latest_nq()
    st_v3_bin, st_v3_tri, vol20 = bel3.extract_mtf_zone_states(df)
    st_v4_bin, st_v4_tri, _ = extract_antifakeout_states(df, latch_days=5)

    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 118)
        print(f'  {lbl} | NQ=F ONLY | Anti-Fakeout Comparison')
        print('=' * 118)
        rows = [
            ('[v3-Tri] 1.0x Long/Flat (No Anti-Fakeout)',   bel1.simulate_nq_bel(df, st_v3_tri, vol20, sd, mode='long_flat', max_lev=1.0)),
            ('[v4-Tri] 1.0x Long/Flat (Anti-Fakeout)',      simulate_antifakeout(df, st_v4_tri, sd, mode='long_flat', max_lev=1.0, confirm_days=2)),
            ('[v3-Bin] Kelly 0..2.0x  (No Anti-Fakeout)',   bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='kelly', max_lev=2.0)),
            ('[v4-Bin] Kelly 0..2.0x  (Anti-Fakeout)',      simulate_antifakeout(df, st_v4_bin, sd, mode='kelly', max_lev=2.0, confirm_days=2, deadband=0.50)),
            ('[v3-Bin] Kelly 0..3.0x  (No Anti-Fakeout)',   bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='kelly', max_lev=3.0)),
            ('[v4-Bin] Kelly 0..3.0x  (Anti-Fakeout)',      simulate_antifakeout(df, st_v4_bin, sd, mode='kelly', max_lev=3.0, confirm_days=2, deadband=0.50)),
            ('[v4-Tri] Kelly 0..3.0x  (Anti-Fakeout)',      simulate_antifakeout(df, st_v4_tri, sd, mode='kelly', max_lev=3.0, confirm_days=2, deadband=0.50)),
        ]
        for name, r in rows:
            print(
                f"  {name:46s} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                f"Sh:{r['sharpe']:4.2f} | Cal:{r['calmar']:4.2f} | Tr:{r['trades']:4d} | AvgL:{r['avg_lev']:4.2f}x | Mkt:{r['in_mkt_pct']:4.1f}%"
            )


if __name__ == '__main__':
    main()
