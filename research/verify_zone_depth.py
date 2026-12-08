"""Empirical verification of OB / FVG / IFVG penetration depth on NQ=F (2000-2026):
  1. Upper Edge Touch (Shallow: 0%..25% into band from top)
  2. Mid / CE 50% Touch (25%..75% into band)
  3. Lower Edge Touch (Deep: 75%..100% into band, low >= lo)
  4. Wick Sweep & Reclaim (low < lo, but close >= lo)
  5. Bearish Close Break (close < lo -> invalidated)
Tests both Daily (1D, valid age <= 20d) and Weekly (1W, valid age <= 26w) on NQ=F.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd

SCRATCH = pathlib.Path(r'C:\Users\plane\.gemini\antigravity\brain\752e9438-3e84-4526-ad81-4c00edadf9e4\scratch')
sys.path.insert(0, str(SCRATCH))
import verify_ihs_ob_resistance as vh
import verify_zone_decay as vzd


def analyze_depth(df: pd.DataFrame, tf: str, fwd_h: int, max_age: int):
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)
    n = len(df)

    zones: list[dict] = []
    bear_fvgs: list[dict] = []
    events: list[dict] = []
    min_imp = 0.025 if tf == '1D' else 0.045

    for t in range(n - fwd_h):
        next_zones = []
        for z in zones:
            age = t - z['birth']
            if age > max_age:
                continue
            lo, hi = z['lo'], z['hi']
            width = max(hi - lo, 1e-6)

            # Check if bar touches or crosses the zone (coming from above or interacting)
            if l[t] <= hi and h[t] >= lo and (t - z['last_touch'] >= 3):
                # Classify penetration depth
                if c[t] < lo:
                    cat = '5_実体下抜け(無効化)'
                elif l[t] < lo and c[t] >= lo:
                    cat = '4_下端ヒゲ貫通→回収(Sweep)'
                else:
                    # depth = 0 at top (hi), 1 at bottom (lo)
                    depth = (hi - l[t]) / width
                    if depth < 0.30:
                        cat = '1_上端タッチ(0-30%)'
                    elif depth < 0.70:
                        cat = '2_中央CEタッチ(30-70%)'
                    else:
                        cat = '3_下端タッチ(70-100%)'

                z['touches'] += 1
                z['last_touch'] = t
                ret = c[t + fwd_h] / c[t] - 1.0
                # Also check close position relative to zone: close above hi (strong bounce) vs inside
                reclaimed_hi = c[t] >= hi
                events.append(dict(
                    kind=z['kind'], touch=z['touches'], cat=cat,
                    ret=ret, reclaimed_hi=reclaimed_hi,
                ))

            # Keep zone alive only if close stayed >= lo
            if c[t] >= lo:
                next_zones.append(z)
        zones = next_zones

        # Bearish FVG -> Bullish IFVG
        next_bf = []
        for bf in bear_fvgs:
            if t - bf['birth'] > max_age:
                continue
            if c[t] > bf['hi'] * 1.002:
                zones.append(dict(kind='IFVG', birth=t, lo=bf['lo'], hi=bf['hi'], touches=0, last_touch=t))
            else:
                next_bf.append(bf)
        bear_fvgs = next_bf

        if t >= 3:
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) / c[t] >= 0.002:
                zones.append(dict(kind='FVG', birth=t, lo=h[t - 2], hi=l[t], touches=0, last_touch=t))
            if h[t] < l[t - 2] and (l[t - 2] - h[t]) / c[t] >= 0.002:
                bear_fvgs.append(dict(kind='BEAR_FVG', birth=t, lo=h[t], hi=l[t - 2]))
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= min_imp and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    zones.append(dict(kind='OB', birth=t, lo=l[t - 3], hi=h[t - 3], touches=0, last_touch=t))

    ev = pd.DataFrame(events)
    unit = '日' if tf == '1D' else '週'
    base_rets = c[fwd_h:] / c[:-fwd_h] - 1.0
    print(f'\n{"=" * 96}')
    print(f'  NQ=F {tf} (有効期限 <= {max_age}{unit}, 初回〜2回目タッチ) | 帯の侵入深度別 +{fwd_h}{unit} 成績')
    print(f'  [Baseline 無条件 +{fwd_h}{unit}] Mean: {np.mean(base_rets)*100:+.2f}% | Win: {np.mean(base_rets>0)*100:.1f}%')
    print(f'{"=" * 96}')

    sub = ev[ev['touch'] <= 2]
    cats = [
        '1_上端タッチ(0-30%)',
        '2_中央CEタッチ(30-70%)',
        '3_下端タッチ(70-100%)',
        '4_下端ヒゲ貫通→回収(Sweep)',
        '5_実体下抜け(無効化)',
    ]

    print('\n  [ALL: FVG + OB + IFVG 合算]')
    for cat in cats:
        b = sub[sub['cat'] == cat]
        if len(b) == 0:
            continue
        print(f'    {cat:<26}: N={len(b):4d} | Mean +{fwd_h}{unit}: {b["ret"].mean()*100:+5.2f}% | '
              f'上昇勝率: {(b["ret"]>0).mean()*100:5.1f}%')

    for kind in ('FVG', 'OB', 'IFVG'):
        print(f'\n  [{kind} 個別]')
        sk = sub[sub['kind'] == kind]
        for cat in cats:
            b = sk[sk['cat'] == cat]
            if len(b) == 0:
                continue
            print(f'    {cat:<26}: N={len(b):4d} | Mean +{fwd_h}{unit}: {b["ret"].mean()*100:+5.2f}% | '
                  f'上昇勝率: {(b["ret"]>0).mean()*100:5.1f}%')

    # Also check: Inside band close vs Reclaimed above band top (close >= hi)
    print(f'\n  [重要比較: 終値が「帯の上まで反発確定 (Close >= 上端)」 vs 「帯の中で引け (下端 <= Close < 上端)」]')
    valid = sub[sub['cat'] != '5_実体下抜け(無効化)']
    for lbl, flag in [('終値 >= 帯の上端 (反発確定)', True), ('終値が帯の内部 (押し込まれ中)', False)]:
        b = valid[valid['reclaimed_hi'] == flag]
        if len(b) == 0:
            continue
        print(f'    {lbl:<32}: N={len(b):4d} | Mean +{fwd_h}{unit}: {b["ret"].mean()*100:+5.2f}% | '
              f'上昇勝率: {(b["ret"]>0).mean()*100:5.1f}%')


def main():
    df_d = vh.load_latest_nq()
    df_w = vzd.resample_weekly(df_d)
    analyze_depth(df_d, tf='1D', fwd_h=10, max_age=20)
    analyze_depth(df_w, tf='1W', fwd_h=4, max_age=26)


if __name__ == '__main__':
    main()
