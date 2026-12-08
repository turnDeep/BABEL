"""Empirical verification of Pseudo-FRVP (Volume Profile: POC, VAH, VAL, HVN, LVN)
across Daily-swing (20d / 60d) and Weekly-macro (26w=130d / 52w=252d) windows on NQ=F (2000-2026).

Strictly causal: at day t, FRVP is built ONLY from bars [t - win .. t - 1] (zero lookahead).
Distributes each bar's volume (fallback to TPO=1 if volume==0) across its [low, high] range
into N_BINS price buckets.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd

SCRATCH = pathlib.Path(r'C:\Users\plane\.gemini\antigravity\brain\752e9438-3e84-4526-ad81-4c00edadf9e4\scratch')
sys.path.insert(0, str(SCRATCH))
import verify_ihs_ob_resistance as vh


def compute_frvp_features(df: pd.DataFrame, win: int, n_bins: int = 32) -> pd.DataFrame:
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)
    if 'volume' in df.columns:
        v = df['volume'].fillna(0.0).to_numpy(float)
        v = np.where(v > 0, v, 1.0)
    else:
        v = np.ones(len(df), dtype=float)

    n = len(df)
    poc = np.full(n, np.nan)
    vah = np.full(n, np.nan)
    val = np.full(n, np.nan)
    vol_pct = np.full(n, np.nan)  # percentile rank [0..1] of current close's bin volume (HVN vs LVN)
    zone_pos = [''] * n           # ABOVE_VAH, UPPER_VA, LOWER_VA, BELOW_VAL

    for t in range(win, n):
        hi_w = h[t - win:t]
        lo_w = l[t - win:t]
        v_w = v[t - win:t]
        p_min = float(np.min(lo_w))
        p_max = float(np.max(hi_w))
        if p_max <= p_min * 1.0005:
            continue

        edges = np.linspace(p_min, p_max, n_bins + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        prof = np.zeros(n_bins, dtype=float)

        # Vectorized range-overlap volume distribution across bins
        # Overlap of [lo_w, hi_w] with each bin [edges[k], edges[k+1]]
        b_lo = edges[:-1][None, :]
        b_hi = edges[1:][None, :]
        ov = np.maximum(0.0, np.minimum(hi_w[:, None], b_hi) - np.maximum(lo_w[:, None], b_lo))
        bar_span = np.maximum(hi_w - lo_w, 1e-6)[:, None]
        frac = ov / bar_span
        # For tiny zero-range bars, assign to nearest bin
        row_sum = frac.sum(axis=1, keepdims=True)
        prof = (frac / np.where(row_sum > 0, row_sum, 1.0) * v_w[:, None]).sum(axis=0)

        tot = prof.sum()
        if tot <= 0:
            continue

        poc_i = int(np.argmax(prof))
        poc[t] = mids[poc_i]

        # Standard 70% Value Area expanding outward from POC
        acc = prof[poc_i]
        lo_i = hi_i = poc_i
        target = 0.70 * tot
        while acc < target and (lo_i > 0 or hi_i < n_bins - 1):
            left_v = prof[lo_i - 1] if lo_i > 0 else -1.0
            right_v = prof[hi_i + 1] if hi_i < n_bins - 1 else -1.0
            if right_v >= left_v and hi_i < n_bins - 1:
                hi_i += 1; acc += prof[hi_i]
            elif lo_i > 0:
                lo_i -= 1; acc += prof[lo_i]
            else:
                break
        val[t] = edges[lo_i]
        vah[t] = edges[hi_i + 1]

        # Current close bin & HVN/LVN density rank
        ct = c[t]
        if ct > vah[t]:
            zone_pos[t] = '1_ABOVE_VAH'
        elif ct >= poc[t]:
            zone_pos[t] = '2_UPPER_VA(POC..VAH)'
        elif ct >= val[t]:
            zone_pos[t] = '3_LOWER_VA(VAL..POC)'
        else:
            zone_pos[t] = '4_BELOW_VAL'

        b_idx = int(np.clip(np.searchsorted(edges, ct) - 1, 0, n_bins - 1))
        if ct < p_min or ct > p_max:
            vol_pct[t] = 0.0  # Uncharted price discovery = ultra-thin LVN
        else:
            vol_pct[t] = float(np.mean(prof <= prof[b_idx]))

    return pd.DataFrame(dict(poc=poc, vah=vah, val=val, vol_pct=vol_pct, zone_pos=zone_pos))


def main():
    df = vh.load_latest_nq()
    c = df['close'].to_numpy(float)
    has_vol = 'volume' in df.columns and (df['volume'].fillna(0) > 0).mean() > 0.5
    print(f"NQ=F rows={len(df)} | Volume data available: {has_vol} "
          f"(non-zero={(df['volume'].fillna(0) > 0).mean()*100:.1f}%)" if 'volume' in df.columns else f"rows={len(df)} | TPO mode")

    fwd_h = 10
    fwd_ret = np.full(len(df), np.nan)
    fwd_ret[:-fwd_h] = c[fwd_h:] / c[:-fwd_h] - 1.0
    fwd_abs = np.abs(fwd_ret)

    for lbl, win in [
        ('短期・日足スイング FRVP (20営業日 ≈ 1ヶ月)', 20),
        ('中期・日足四半期 FRVP   (60営業日 ≈ 3ヶ月)', 60),
        ('長期・週足半年 FRVP    (130営業日 ≈ 26週)', 130),
        ('超長期・週足1年 FRVP   (252営業日 ≈ 52週)', 252),
    ]:
        fp = compute_frvp_features(df, win=win)
        valid = np.isfinite(fwd_ret) & (fp['zone_pos'] != '')
        sub = fp[valid].copy()
        sub['ret'] = fwd_ret[valid]
        sub['abs'] = fwd_abs[valid]

        print('\n' + '=' * 102)
        print(f'  {lbl} | Forward +10営業日 成績 (NQ=F 2000-2026)')
        print('=' * 102)
        print('  [価格帯ポジション vs Value Area (70%出来高帯)]')
        for zp in ['1_ABOVE_VAH', '2_UPPER_VA(POC..VAH)', '3_LOWER_VA(VAL..POC)', '4_BELOW_VAL']:
            b = sub[sub['zone_pos'] == zp]
            if len(b) == 0:
                continue
            print(f"    {zp:<24}: N={len(b):4d} | Mean +10d: {b['ret'].mean()*100:+5.2f}% | "
                  f"上昇勝率: {(b['ret']>0).mean()*100:5.1f}% | 平均変動幅: {b['abs'].mean()*100:4.2f}%")

        print('  [出来高の厚み: HVN (厚い帯) vs MID vs LVN (薄い帯/真空地帯)]')
        for dlbl, cond in [
            ('HVN (出来高上位25%・厚い壁)', sub['vol_pct'] >= 0.75),
            ('MID (中庸 25%..75%)',         (sub['vol_pct'] >= 0.25) & (sub['vol_pct'] < 0.75)),
            ('LVN (出来高下位25%・薄い帯)', sub['vol_pct'] < 0.25),
        ]:
            b = sub[cond]
            print(f"    {dlbl:<28}: N={len(b):4d} | Mean +10d: {b['ret'].mean()*100:+5.2f}% | "
                  f"上昇勝率: {(b['ret']>0).mean()*100:5.1f}% | 平均変動幅: {b['abs'].mean()*100:4.2f}%")

        # Live 2026-12-07 reading
        last = fp.iloc[-1]
        ct = c[-1]
        thick = 'HVN(厚い)' if last['vol_pct'] >= 0.75 else ('LVN(薄い)' if last['vol_pct'] < 0.25 else 'MID(中庸)')
        print(f"  >> [2026-12-07 現在値 {ct:,.1f}] VAL={last['val']:,.1f} | POC={last['poc']:,.1f} | "
              f"VAH={last['vah']:,.1f} | 位置={last['zone_pos']} | 厚み={thick} ({last['vol_pct']*100:.0f}%tile)")


if __name__ == '__main__':
    main()
