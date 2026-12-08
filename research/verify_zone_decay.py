"""Empirical verification of OB / FVG / IFVG validity period (age decay & touch decay) on NQ=F (2000-2026).

Strictly causal: zones are detected only after confirmation bar closes, and tracked forward
by age buckets (bars since creation) and touch count (1st touch vs 2nd+ touch).
Tests both Daily (1D) and Weekly (1W) timeframes on NQ=F.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd

SCRATCH = pathlib.Path(r'C:\Users\plane\.gemini\antigravity\brain\752e9438-3e84-4526-ad81-4c00edadf9e4\scratch')
sys.path.insert(0, str(SCRATCH))
import verify_ihs_ob_resistance as vh


def resample_weekly(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d['dt'] = pd.to_datetime(d['date'])
    d = d.set_index('dt')
    w = d.resample('W-FRI').agg(
        open=('open', 'first'),
        high=('high', 'max'),
        low=('low', 'min'),
        close=('close', 'last'),
    ).dropna().reset_index()
    w['date'] = w['dt'].dt.strftime('%Y-%m-%d')
    return w


def analyze_zones(df: pd.DataFrame, tf: str, fwd_h: int, age_buckets: list[tuple[str, int, int]]):
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)
    n = len(df)

    # Track Bullish OB, Bullish FVG, and Bullish IFVG (Bearish FVG broken upward -> support)
    # Each zone: dict(kind, birth, lo, hi, touches, last_touch, alive)
    zones: list[dict] = []
    bear_fvgs: list[dict] = []  # candidates to flip into Bullish IFVG

    # Results: list of dicts(kind, age, touch_num, ret_fwd, held)
    events: list[dict] = []

    min_imp = 0.025 if tf == '1D' else 0.045
    max_age = age_buckets[-1][2]

    for t in range(n - fwd_h):
        # 1) Check existing Bullish zones for touches / breaks (only if t > birth + 1)
        next_zones = []
        for z in zones:
            age = t - z['birth']
            if age > max_age:
                continue
            # Decisive close below zone invalidates it
            if c[t] < z['lo'] * 0.995:
                continue
            # Touch event: low dips into [lo*0.995, hi*1.005] and not touching consecutive bars
            if l[t] <= z['hi'] * 1.005 and h[t] >= z['lo'] * 0.995:
                if t - z['last_touch'] >= 3:
                    z['touches'] += 1
                    z['last_touch'] = t
                    ret = c[t + fwd_h] / c[t] - 1.0
                    # Held = lowest close over next fwd_h bars stays >= zone lo * 0.99
                    held = float(np.min(c[t + 1:t + fwd_h + 1])) >= z['lo'] * 0.99
                    events.append(dict(
                        kind=z['kind'], age=age, touch=z['touches'], ret=ret, held=held,
                    ))
            next_zones.append(z)
        zones = next_zones

        # 2) Check Bearish FVGs for upward close-break -> becomes Bullish IFVG
        next_bf = []
        for bf in bear_fvgs:
            if t - bf['birth'] > max_age:
                continue
            if c[t] > bf['hi'] * 1.002:
                # Flipped to Bullish IFVG!
                zones.append(dict(
                    kind='IFVG', birth=t, lo=bf['lo'], hi=bf['hi'],
                    touches=0, last_touch=t,
                ))
            else:
                next_bf.append(bf)
        bear_fvgs = next_bf

        # 3) Detect new zones causally at bar t
        if t >= 3:
            # Bullish FVG: l[t] > h[t-2]
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) / c[t] >= 0.002:
                zones.append(dict(
                    kind='FVG', birth=t, lo=h[t - 2], hi=l[t],
                    touches=0, last_touch=t,
                ))
            # Bearish FVG: h[t] < l[t-2] (for IFVG tracking)
            if h[t] < l[t - 2] and (l[t - 2] - h[t]) / c[t] >= 0.002:
                bear_fvgs.append(dict(
                    kind='BEAR_FVG', birth=t, lo=h[t], hi=l[t - 2],
                ))
            # Bullish OB: bearish candle at t-3 followed by strong impulse + BOS
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= min_imp and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    zones.append(dict(
                        kind='OB', birth=t, lo=l[t - 3], hi=h[t - 3],
                        touches=0, last_touch=t,
                    ))

    ev_df = pd.DataFrame(events)
    unit = '日' if tf == '1D' else '週'
    print(f'\n{"=" * 96}')
    print(f'  NQ=F {tf} (2000-2026) | Forward Return +{fwd_h}{unit} | Touch-1 (初回タッチ) Age Decay')
    print(f'{"=" * 96}')

    # Baseline unconditional forward return
    base_rets = c[fwd_h:] / c[:-fwd_h] - 1.0
    print(f'  [Baseline 全期間無条件 +{fwd_h}{unit}] Mean: {np.mean(base_rets)*100:+.2f}% | '
          f'Win(>0): {np.mean(base_rets > 0)*100:.1f}%\n')

    for kind in ('FVG', 'OB', 'IFVG'):
        sub1 = ev_df[(ev_df['kind'] == kind) & (ev_df['touch'] == 1)]
        print(f'  --- {kind} (初回タッチ / Unmitigated) ---')
        for lbl, lo_a, hi_a in age_buckets:
            b = sub1[(sub1['age'] >= lo_a) & (sub1['age'] <= hi_a)]
            if len(b) == 0:
                print(f'    Age {lbl:<14}: N=   0')
                continue
            mu = b['ret'].mean() * 100.0
            win = (b['ret'] > 0).mean() * 100.0
            hold = b['held'].mean() * 100.0
            print(f'    Age {lbl:<14}: N={len(b):4d} | Mean +{fwd_h}{unit}: {mu:+5.2f}% | '
                  f'上昇勝率: {win:5.1f}% | ゾーン維持率: {hold:5.1f}%')

        # Compare Touch 1 vs Touch 2 vs Touch 3+
        print(f'  --- {kind} タッチ回数別 (全年齢) ---')
        for tc_lbl, cond in [
            ('1回目 (初回)', ev_df['touch'] == 1),
            ('2回目',        ev_df['touch'] == 2),
            ('3回目以降',    ev_df['touch'] >= 3),
        ]:
            b = ev_df[(ev_df['kind'] == kind) & cond]
            if len(b) == 0:
                continue
            print(f'    {tc_lbl:<14}: N={len(b):4d} | Mean +{fwd_h}{unit}: {b["ret"].mean()*100:+5.2f}% | '
                  f'上昇勝率: {(b["ret"]>0).mean()*100:5.1f}% | ゾーン維持率: {b["held"].mean()*100:5.1f}%')
        print()


def main():
    df_d = vh.load_latest_nq()
    df_w = resample_weekly(df_d)

    analyze_zones(
        df_d, tf='1D', fwd_h=10,
        age_buckets=[
            ('1-5営業日',     1,   5),
            ('6-20営業日',    6,  20),
            ('21-60営業日',  21,  60),
            ('61-120営業日', 61, 120),
            ('121-250営業日',121, 250),
            ('251営業日超',  251, 750),
        ],
    )

    analyze_zones(
        df_w, tf='1W', fwd_h=4,
        age_buckets=[
            ('1-4週',     1,   4),
            ('5-13週',    5,  13),
            ('14-26週',  14,  26),
            ('27-52週',  27,  52),
            ('53-104週', 53, 104),
            ('105週超', 105, 260),
        ],
    )


if __name__ == '__main__':
    main()
