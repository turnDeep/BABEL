"""Deep Empirical Analysis of Early-Exit Structural Breakdowns on NQ=F (2000-2026):
  1. Day-by-day forensic trace of NQ-BEL TRIAD during the 2026 Oct-Dec decline
  2. 26-year Precision vs False-Positive (Bull-Trend Destruction) audit of 5 early-exit signals:
       S1: HS_TOP (Lower High + close < SMA20)
       S2: 20-day Range Breakdown (close < prev 20d low)
       S3: Fresh Daily OB / FVG Bearish Close Break
       S4: 60d VAL (Quarterly Value Area) Breakdown
       S5: 50-day SMA Breakdown
     Plus Confluence (Count >= 2, Count >= 3, Count >= 4)
  3. Out-of-sample Walk-Forward impact on NQ-BEL TRIAD (20Y / 16.8Y / 10Y / 2026 Fall)
     to answer honestly: does early exit help, hurt bull trends, or overfit?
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
import verify_frvp_edge as vfr


def compute_5_exit_signals(df: pd.DataFrame, stories: list[tuple]) -> pd.DataFrame:
    n = len(df)
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)

    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    lo20_prev = pd.Series(l).rolling(20).min().shift(1).to_numpy(float)
    fp60 = vfr.compute_frvp_features(df, win=60, n_bins=32)
    val60 = fp60['val'].to_numpy(float)

    # Track fresh daily OB/FVG (age <= 20d) and flag day when close breaks below lo
    zones: list[tuple[int, float, float]] = []  # (birth, lo, hi)
    s3_ob_break = np.zeros(n, dtype=int)
    for t in range(n):
        broke = 0
        nz = []
        for b, lo, hi in zones:
            if t - b > 20:
                continue
            if c[t] < lo * 0.998:
                broke = 1
                continue
            nz.append((b, lo, hi))
        zones = nz
        s3_ob_break[t] = broke

        if t >= 3:
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) / c[t] >= 0.002:
                zones.append((t, h[t - 2], l[t]))
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= 0.025 and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    zones.append((t, l[t - 3], h[t - 3]))

    s1_hs = np.array([1 if s[0] == 'HS_TOP' else 0 for s in stories], dtype=int)
    s2_rng = np.where(np.isfinite(lo20_prev) & (c < lo20_prev), 1, 0)
    s4_val = np.where(np.isfinite(val60) & (c < val60), 1, 0)
    s5_sma = np.where(np.isfinite(sma50) & (c < sma50), 1, 0)

    out = pd.DataFrame(dict(
        s1_hs=s1_hs, s2_rng=s2_rng, s3_ob=s3_ob_break, s4_val=s4_val, s5_sma=s5_sma,
    ))
    out['cnt'] = out.sum(axis=1)
    return out


def sim_with_exit_rule(
    df: pd.DataFrame, st_v3: list[tuple], stories: list[tuple], frvp52: list[tuple],
    sigs: pd.DataFrame, eval_start: str, rule: str = 'base',
) -> dict:
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    H = bel1.HORIZON
    p_l = bel1.BayesianExperienceLedger(20.0, 15.0)
    s_l = nqs.StoryBayesianLedger(20.0, 15.0)
    f_l = nqs.StoryBayesianLedger(20.0, 15.0)
    for t in range(100 + H, start_idx):
        rh = o[t] / o[t - H + 1] - 1.0
        p_l.update(st_v3[t - H], rh)
        s_l.update(stories[t - H], rh)
        if t - H >= 252:
            f_l.update(frvp52[t - H], rh)

    eq = 1.0; cur_pos = 0.0; yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0
    eq_curve = np.zeros(n - start_idx)
    pos_curve = np.zeros(n - start_idx)
    pend_pos = 0.0; pend_trade = False

    cnt = sigs['cnt'].to_numpy(int)
    s1 = sigs['s1_hs'].to_numpy(int)
    s2 = sigs['s2_rng'].to_numpy(int)
    s3 = sigs['s3_ob'].to_numpy(int)
    s4 = sigs['s4_val'].to_numpy(int)
    s5 = sigs['s5_sma'].to_numpy(int)

    for t in range(start_idx, n):
        dt = dates[t]; yr = int(dt[:4])
        if t - H >= 100:
            rh = o[t] / o[t - H + 1] - 1.0
            p_l.update(st_v3[t - H], rh)
            s_l.update(stories[t - H], rh)
            if t - H >= 252:
                f_l.update(frvp52[t - H], rh)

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
        pos_curve[t - start_idx] = cur_pos

        pp = p_l.query(st_v3[t]); sp = s_l.query(stories[t]); fp = f_l.query(frvp52[t])
        mu_h = 0.4 * pp['mu'] + 0.4 * sp['mu'] + 0.2 * fp['mu']
        var_h = 0.4 * pp['var'] + 0.4 * sp['var'] + 0.2 * fp['var']
        raw_f = mu_h / max(2.0 * var_h, 1e-5)
        tgt = 0.0 if mu_h <= 0.0015 else float(np.clip(raw_f, 0.0, 3.0))

        # Apply early-exit cap rules
        if rule == 'cnt2_cap1' and cnt[t] >= 2:
            tgt = min(tgt, 1.0)
        elif rule == 'cnt3_cap1' and cnt[t] >= 3:
            tgt = min(tgt, 1.0)
        elif rule == 'cnt3_flat' and cnt[t] >= 3:
            tgt = 0.0
        elif rule == 'cnt4_flat' and cnt[t] >= 4:
            tgt = 0.0
        elif rule == 's1_hs_flat' and s1[t] == 1:
            tgt = 0.0
        elif rule == 's2_rng_cap1' and s2[t] == 1:
            tgt = min(tgt, 1.0)
        elif rule == 's4_val_cap1' and s4[t] == 1:
            tgt = min(tgt, 1.0)
        elif rule == 'graduated':
            # Continuous risk budget: 3+ warnings -> cap 1.0x, 4+ warnings -> 0.0x
            if cnt[t] >= 4:
                tgt = 0.0
            elif cnt[t] >= 3:
                tgt = min(tgt, 1.0)

        if abs(tgt - cur_pos) < 0.50 and not (tgt == 0.0 and cur_pos != 0.0):
            tgt = cur_pos
        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt; pend_trade = True

    yrs = len(eq_curve) / 252.0
    cagr = (eq_curve[-1] ** (1.0 / yrs) - 1.0) * 100.0
    mdd = abs(float(((eq_curve / np.maximum.accumulate(eq_curve)) - 1.0).min() * 100.0))
    dr = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-12)
    sh = float(np.mean(dr) / max(np.std(dr), 1e-9) * math.sqrt(252))
    cal = cagr / max(mdd, 0.1)

    # 2026 Fall (2026-10-01 .. end) performance
    sub_dates = dates[start_idx:]
    i26 = next((i for i, d in enumerate(sub_dates) if d >= '2026-10-01'), None)
    r26 = (eq_curve[-1] / eq_curve[i26] - 1.0) * 100.0 if i26 is not None else 0.0
    dd26 = abs(float(((eq_curve[i26:] / np.maximum.accumulate(eq_curve[i26:])) - 1.0).min() * 100.0)) if i26 is not None else 0.0

    return dict(net=round(float(eq_curve[-1]), 2), cagr=round(cagr, 1), mdd=round(mdd, 1),
                sh=round(sh, 2), cal=round(cal, 2), tr=trades, r26=round(r26, 1), dd26=round(dd26, 1),
                dates=sub_dates, eq=eq_curve, pos=pos_curve)


def main():
    df = vh.load_latest_nq()
    st_v3, _, _ = bel3.extract_mtf_zone_states(df)
    stories = nqs.extract_story_sequence(df, [s[3] for s in st_v3])
    frvp52 = tri.extract_frvp52_states(df, st_v3)
    sigs = compute_5_exit_signals(df, stories)

    c = df['close'].to_numpy(float)
    n = len(df)
    fwd20 = np.full(n, np.nan); fwd20[:-20] = c[20:] / c[:-20] - 1.0
    # Max drawdown over next 20 days
    fwd20_min = np.full(n, np.nan)
    for t in range(n - 20):
        fwd20_min[t] = float(np.min(c[t + 1:t + 21]) / c[t] - 1.0)

    print('\n' + '=' * 108)
    print('  1) 26年間 実測: 各「早期手じまいシグナル」の的中率 vs 上昇トレンド破壊率（ダマシ率）')
    print('=' * 108)
    print(f"  {'シグナル':<30} | {'発生日数':>6} | {'20日後平均':>8} | {'本物の下落(<-5%)':>14} | {'ダマシ上昇(>+3%)':>14}")
    print('  ' + '-' * 88)
    valid = np.isfinite(fwd20) & (np.arange(n) >= 252)
    for lbl, mask in [
        ('S1: 三尊/高値切下げ(HS_TOP)',   sigs['s1_hs'] == 1),
        ('S2: 20日レンジ安値割れ',          sigs['s2_rng'] == 1),
        ('S3: 鮮度OB/FVG実体割れ',         sigs['s3_ob'] == 1),
        ('S4: 60日VAL(厚い帯下限)割れ',    sigs['s4_val'] == 1),
        ('S5: 50日SMA割れ',               sigs['s5_sma'] == 1),
        ('--- 複合: 2つ以上同時点灯 ---',   sigs['cnt'] >= 2),
        ('--- 複合: 3つ以上同時点灯 ---',   sigs['cnt'] >= 3),
        ('--- 複合: 4つ以上同時点灯 ---',   sigs['cnt'] >= 4),
    ]:
        m = valid & mask.to_numpy()
        if m.sum() == 0: continue
        mu20 = float(np.mean(fwd20[m])) * 100.0
        tp_crash = float(np.mean(fwd20_min[m] <= -0.05)) * 100.0
        fp_rally = float(np.mean(fwd20[m] >= 0.03)) * 100.0
        print(f"  {lbl:<30} | {int(m.sum()):6d} | {mu20:+7.2f}% | {tp_crash:13.1f}% | {fp_rally:13.1f}%")

    # 2) Walk-Forward impact on NQ-BEL TRIAD
    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 114)
        print(f'  2) {lbl} | TRIAD-442 (0..3x) への早期手じまいルール追加テスト')
        print('=' * 114)
        for nm, rl in [
            ('[Base] TRIAD-442 (追加ルールなし)',      'base'),
            ('[+S1] 三尊(HS_TOP)で即ノーポジ',          's1_hs_flat'),
            ('[+S2] 20日レンジ割れで1.0x制限',         's2_rng_cap1'),
            ('[+S4] 60日VAL割れで1.0x制限',            's4_val_cap1'),
            ('[+複合2] 2つ以上同時点灯で1.0x制限',      'cnt2_cap1'),
            ('[+複合3] 3つ以上同時点灯で1.0x制限',      'cnt3_cap1'),
            ('[+複合3] 3つ以上同時点灯で即ノーポジ',     'cnt3_flat'),
            ('[+複合4] 4つ以上同時点灯で即ノーポジ',     'cnt4_flat'),
            ('[+段階] 3つで1.0x制限 / 4つで即ノーポジ',  'graduated'),
        ]:
            r = sim_with_exit_rule(df, st_v3, stories, frvp52, sigs, sd, rule=rl)
            print(f"  {nm:<38} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                  f"Sh:{r['sh']:.2f} | Cal:{r['cal']:.2f} | 2026秋:{r['r26']:+6.1f}% (DD-{r['dd26']:4.1f}%)")

    # 3) Forensic trace of 2026 Oct-Dec decline on Base TRIAD
    r_base = sim_with_exit_rule(df, st_v3, stories, frvp52, sigs, '2007-01-03', rule='base')
    print('\n=== 3) 2026年10月〜12月 下落局面の Base TRIAD ポジション推移（抜粋） ===')
    idx_map = {d: i for i, d in enumerate(df['date'].tolist())}
    for i, d in enumerate(r_base['dates']):
        if d >= '2026-10-08':
            gi = idx_map[d]
            if i == len(r_base['dates']) - 1 or (i > 0 and abs(r_base['pos'][i] - r_base['pos'][i - 1]) > 0.05) or sigs['cnt'].iat[gi] >= 3:
                print(f"  {d} | NQ={c[gi]:8,.1f} | Pos={r_base['pos'][i]:.2f}x | Story={stories[gi][0]:<12} | "
                      f"警戒数={sigs['cnt'].iat[gi]}/5 (HS={sigs['s1_hs'].iat[gi]},Rng={sigs['s2_rng'].iat[gi]},"
                      f"OB={sigs['s3_ob'].iat[gi]},VAL={sigs['s4_val'].iat[gi]},S50={sigs['s5_sma'].iat[gi]})")


if __name__ == '__main__':
    main()
