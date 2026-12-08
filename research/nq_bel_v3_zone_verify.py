"""Pure NQ=F Sequential Bayesian Experience Ledger v3 (NQ-BEL v3):
Adds strictly causal Multi-Timeframe (1D + 1W) OB / FVG / IFVG Expiry + Depth Quality
to the Full-Memory Hierarchical Empirical Bayes Ledger (NQ=F daily OHLC ONLY, ZERO lookahead).

Comparison:
  - Baseline [v1]: Naive unlimited-age daily OB/FVG bit
  - [v3-Bin]: Binary High-Quality MTF Zone bit (Fresh 1D CE/Sweep+Reclaim OR Fresh 1W Inside-Band)
  - [v3-Tri]: 3-level MTF Zone state (0=None/Stale, 1=Fresh 1D HQ, 2=Fresh 1W HQ)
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


def extract_mtf_zone_states(df: pd.DataFrame) -> tuple[list[tuple], list[tuple], np.ndarray]:
    """Strictly causal 5-bit state extraction with MTF (1D + 1W) zone expiry & depth."""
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

    # Causal Daily zone trackers
    d_zones: list[dict] = []      # kind in {'FVG', 'OB', 'IFVG'}
    d_bear_fvgs: list[dict] = []

    # Causal Weekly bar builder (only emits a completed weekly bar when ISO week changes!)
    w_bars: list[tuple[float, float, float, float]] = []  # (o, h, l, c)
    w_zones: list[dict] = []
    w_bear_fvgs: list[dict] = []
    cur_wk = None
    wk_o = wk_h = wk_l = wk_c = 0.0

    states_bin: list[tuple] = []
    states_tri: list[tuple] = []

    for t in range(n):
        iso = dates.iloc[t].isocalendar()
        wk_id = (int(iso.year), int(iso.week))

        # --- 1) Strictly causal Weekly bar completion when week rolls over ---
        if cur_wk is None:
            cur_wk = wk_id
            wk_o, wk_h, wk_l, wk_c = o[t], h[t], l[t], c[t]
        elif wk_id != cur_wk:
            # Previous week is now 100% completed BEFORE day t!
            w_bars.append((wk_o, wk_h, wk_l, wk_c))
            wt = len(w_bars) - 1
            wo, wh, wl, wc = w_bars[wt]

            # Update weekly zone invalidation / touch count at week close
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

            # Check weekly Bearish FVG -> Bullish IFVG flip
            nw_bf = []
            for bf in w_bear_fvgs:
                if wt - bf['birth'] > 26:
                    continue
                if wc > bf['hi'] * 1.002:
                    w_zones.append(dict(kind='IFVG', birth=wt, lo=bf['lo'], hi=bf['hi'], touches=0, last_touch=wt))
                else:
                    nw_bf.append(bf)
            w_bear_fvgs = nw_bf

            # Detect new weekly zones from completed weekly bars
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

            # Start new week with day t
            cur_wk = wk_id
            wk_o, wk_h, wk_l, wk_c = o[t], h[t], l[t], c[t]
        else:
            wk_h = max(wk_h, h[t])
            wk_l = min(wk_l, l[t])
            wk_c = c[t]

        # --- 2) Evaluate Weekly High-Quality Zone touch on day t ---
        # Empirical rule: Weekly OB (<=13w) / FVG (<=26w) / IFVG (<=4w), touches<=2,
        # price touches inside [lo, hi] (for OB/IFVG: NO lower-edge break; for FVG: close >= lo)
        w_hq = 0
        for z in w_zones:
            if z['touches'] >= 2:
                continue
            lo, hi = z['lo'], z['hi']
            if z['kind'] in ('OB', 'IFVG'):
                # Clean inside-band touch (upper/mid/lower edge without piercing lo)
                if l[t] <= hi * 1.005 and l[t] >= lo * 0.998 and c[t] >= lo:
                    w_hq = 1
                    break
            else:  # Weekly FVG: inside-band OR wick-sweep with close >= lo
                if l[t] <= hi * 1.005 and h[t] >= lo * 0.995 and c[t] >= lo:
                    w_hq = 1
                    break

        # --- 3) Evaluate & update Daily High-Quality Zone on day t ---
        # Empirical rule: Daily FVG/IFVG (<=5d) or OB (<=20d), touches<=2,
        # depth is CE (30-70%) OR Sweep+Reclaim (low < lo & close >= lo) OR IFVG upper edge,
        # AND close >= band top (reclaimed_hi)
        d_hq = 0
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
                    d_hq = 1
                if t - z['last_touch'] >= 3:
                    z['touches'] += 1
                    z['last_touch'] = t
            if z['touches'] <= 2:
                nd_z.append(z)
        d_zones = nd_z

        # Bearish FVG -> Bullish IFVG (daily)
        nd_bf = []
        for bf in d_bear_fvgs:
            if t - bf['birth'] > 20:
                continue
            if c[t] > bf['hi'] * 1.002:
                d_zones.append(dict(kind='IFVG', birth=t, lo=bf['lo'], hi=bf['hi'], touches=0, last_touch=t))
            else:
                nd_bf.append(bf)
        d_bear_fvgs = nd_bf

        # Detect new daily zones at bar t
        if t >= 3:
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) / c[t] >= 0.002:
                d_zones.append(dict(kind='FVG', birth=t, lo=h[t - 2], hi=l[t], touches=0, last_touch=t))
            if h[t] < l[t - 2] and (l[t - 2] - h[t]) / c[t] >= 0.002:
                d_bear_fvgs.append(dict(birth=t, lo=h[t], hi=l[t - 2]))
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= 0.025 and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    d_zones.append(dict(kind='OB', birth=t, lo=l[t - 3], hi=h[t - 3], touches=0, last_touch=t))

        b_w = 1 if (np.isfinite(sma100[t]) and c[t] >= sma100[t]) else 0
        b_ma = 1 if (t >= 2 and np.isfinite(sma20[t - 2]) and sma10[t] > sma10[t - 2] and sma20[t] > sma20[t - 2]) else 0
        b_st = 1 if (np.isfinite(sma50[t]) and (c[t] >= sma50[t] or (np.isfinite(hi20_prev[t]) and c[t] > hi20_prev[t]))) else 0
        b_vol = 1 if (np.isfinite(vol20[t]) and vol20[t] <= 0.25) else 0

        z_bin = 1 if (w_hq == 1 or d_hq == 1) else 0
        z_tri = 2 if w_hq == 1 else (1 if d_hq == 1 else 0)

        states_bin.append((b_w, b_ma, b_st, z_bin, b_vol))
        states_tri.append((b_w, b_ma, b_st, z_tri, b_vol))

    return states_bin, states_tri, vol20


def main():
    df = vh.load_latest_nq()
    st_v1, vol20 = bel1.extract_nq_states(df)
    st_bin, st_tri, _ = extract_mtf_zone_states(df)

    print(f'Active Fresh MTF Zone days: Bin={sum(s[3] for s in st_bin)}/{len(st_bin)} '
          f'(1W HQ={sum(1 for s in st_tri if s[3]==2)}, 1D HQ={sum(1 for s in st_tri if s[3]==1)}) '
          f'vs v1 naive={sum(s[3] for s in st_v1)}/{len(st_v1)}')

    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 116)
        print(f'  {lbl} | NQ=F ONLY | Futures 20.315% Tax')
        print('=' * 116)
        for name, st, kw in [
            ('[v1 Baseline] 1.0x Long/Flat (Naive Zone)',       st_v1,  dict(mode='long_flat', max_lev=1.0)),
            ('[v3-Bin]      1.0x Long/Flat (MTF Expiry+Depth)', st_bin, dict(mode='long_flat', max_lev=1.0)),
            ('[v3-Tri]      1.0x Long/Flat (0/1D/1W HQ)',       st_tri, dict(mode='long_flat', max_lev=1.0)),
            ('[v1 Baseline] Kelly 0..2.0x  (Naive Zone)',       st_v1,  dict(mode='kelly',     max_lev=2.0)),
            ('[v3-Bin]      Kelly 0..2.0x  (MTF Expiry+Depth)', st_bin, dict(mode='kelly',     max_lev=2.0)),
            ('[v3-Tri]      Kelly 0..2.0x  (0/1D/1W HQ)',       st_tri, dict(mode='kelly',     max_lev=2.0)),
            ('[v1 Baseline] Kelly 0..3.0x  (Naive Zone)',       st_v1,  dict(mode='kelly',     max_lev=3.0)),
            ('[v3-Bin]      Kelly 0..3.0x  (MTF Expiry+Depth)', st_bin, dict(mode='kelly',     max_lev=3.0)),
            ('[v3-Tri]      Kelly 0..3.0x  (0/1D/1W HQ)',       st_tri, dict(mode='kelly',     max_lev=3.0)),
        ]:
            r = bel1.simulate_nq_bel(df, st, vol20, sd, **kw)
            print(
                f"  {name:48s} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                f"Sh:{r['sharpe']:4.2f} | Cal:{r['calmar']:4.2f} | Tr:{r['trades']:4d} | AvgL:{r['avg_lev']:4.2f}x | Mkt:{r['in_mkt_pct']:4.1f}%"
            )
            if sd == '2007-01-03' and name == '[v3-Tri]      Kelly 0..3.0x  (0/1D/1W HQ)':
                lp = r['last_post']; ls = r['last_state']
                print('\n  === LIVE NQ-BEL v3-Tri READING (2026-12-07 Close) ===')
                print(f'  State (W_Trend, 10/20UP, Struct, MTF_Zone[0/1D/1W], CalmVol): {ls}')
                print(f'  Historical Matches: Exact N={lp["n_s"]} | Parent 3-bit N={lp["n_p"]}')
                print(f'  Posterior +10d Expected Return: {lp["mu"]*100:+.2f}% | Win Prob: {lp["win_p"]*100:.1f}% | t-stat: {lp["t_stat"]:+.2f}')
                raw_k = lp['mu'] / max(2.0 * lp['var'], 1e-5)
                print(f'  Recommended Bayesian Kelly Size (0..3x): {max(0.0, min(3.0, raw_k)) if lp["mu"] > 0.0015 else 0.0:.2f}x\n')


if __name__ == '__main__':
    main()
