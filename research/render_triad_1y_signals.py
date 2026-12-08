"""Render 1-year (2025-12 .. 2026-12) NQ=F daily candlestick chart with exact
walk-forward Buy / Scale-Up / Scale-Down / Full-Exit signals of NQ-BEL TRIAD-442.
Saves: nq_bel_triad_1y_signals.png in artifact directory.
"""
from __future__ import annotations

import pathlib
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BRAIN = pathlib.Path(r'C:\Users\plane\.gemini\antigravity\brain\752e9438-3e84-4526-ad81-4c00edadf9e4')
SCRATCH = BRAIN / 'scratch'
sys.path.insert(0, str(SCRATCH))

import verify_ihs_ob_resistance as vh
import nq_bayesian_ledger_verify as bel1
import nq_bel_v3_zone_verify as bel3
import nq_story_verify as nqs
import nq_bel_triad_verify as tri
import verify_frvp_edge as vfr

plt.rcParams['font.sans-serif'] = ['Meiryo', 'Yu Gothic', 'MS Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def run_triad_full_trace(df: pd.DataFrame):
    st_v3, _, _ = bel3.extract_mtf_zone_states(df)
    stories = nqs.extract_story_sequence(df, [s[3] for s in st_v3])
    frvp52 = tri.extract_frvp52_states(df, st_v3)
    fp52_raw = vfr.compute_frvp_features(df, win=252, n_bins=32)

    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= '2007-01-03')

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
    pend_pos = 0.0; pend_trade = False

    pos_arr = np.full(n, np.nan)
    eq_arr = np.full(n, np.nan)
    mu_arr = np.full(n, np.nan)
    actions: list[tuple[int, str, float, float, float, str]] = []  # (t, act, prev, new, exec_px, story)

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
                if cur_pos == 0.0 and pend_pos > 0.0:
                    act = 'ENTRY'
                elif cur_pos > 0.0 and pend_pos == 0.0:
                    act = 'EXIT'
                elif pend_pos > cur_pos:
                    act = 'ADD'
                else:
                    act = 'TRIM'
                actions.append((t, act, cur_pos, pend_pos, o[t], stories[t - 1][0]))
                cur_pos = pend_pos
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

        pos_arr[t] = cur_pos
        eq_arr[t] = eq

        pp = p_l.query(st_v3[t]); sp = s_l.query(stories[t]); fp = f_l.query(frvp52[t])
        mu_h = 0.4 * pp['mu'] + 0.4 * sp['mu'] + 0.2 * fp['mu']
        var_h = 0.4 * pp['var'] + 0.4 * sp['var'] + 0.2 * fp['var']
        mu_arr[t] = mu_h
        raw_f = mu_h / max(2.0 * var_h, 1e-5)
        tgt = 0.0 if mu_h <= 0.0015 else float(np.clip(raw_f, 0.0, 3.0))
        if abs(tgt - cur_pos) < 0.50 and not (tgt == 0.0 and cur_pos != 0.0):
            tgt = cur_pos
        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt; pend_trade = True

    return pos_arr, eq_arr, mu_arr, actions, fp52_raw


def main():
    df = vh.load_latest_nq()
    pos_arr, eq_arr, mu_arr, actions, fp52_raw = run_triad_full_trace(df)

    # Slice last 1 year (~252 trading days: from 2025-12-08 .. latest)
    i0 = next(i for i, d in enumerate(df['date'].tolist()) if d >= '2025-12-08')
    sub = df.iloc[i0:].copy().reset_index(drop=True)
    m = len(sub)
    x = np.arange(m)

    o = sub['open'].to_numpy(float)
    h = sub['high'].to_numpy(float)
    l = sub['low'].to_numpy(float)
    c = sub['close'].to_numpy(float)
    dates = sub['date'].tolist()

    # Full-series SMAs sliced cleanly
    c_full = df['close'].to_numpy(float)
    sma20 = pd.Series(c_full).rolling(20).mean().to_numpy(float)[i0:]
    sma50 = pd.Series(c_full).rolling(50).mean().to_numpy(float)[i0:]
    sma100 = pd.Series(c_full).rolling(100).mean().to_numpy(float)[i0:]

    pos1y = pos_arr[i0:]
    eq1y = eq_arr[i0:] / eq_arr[i0]
    bh1y = c / c[0]

    # Filter actions in 1Y window
    act1y = [(t - i0, act, prev, new, px, st) for (t, act, prev, new, px, st) in actions if t >= i0]

    print(f'=== 直近1年 ({dates[0]} .. {dates[-1]}) NQ-BEL TRIAD-442 売買ログ ({len(act1y)}回) ===')
    for xi, act, prev, new, px, st in act1y:
        jp = {'ENTRY': '新規買', 'EXIT': '全決済', 'ADD': '買増し', 'TRIM': '一部売'}[act]
        print(f"  {dates[xi]} | {jp} | {prev:.2f}x -> {new:.2f}x | 始値={px:8,.1f} | 前日Story={st}")
    print(f'\n1年間リターン: TRIAD={(eq1y[-1]-1)*100:+.1f}% vs NQ=F 1x B&H={(bh1y[-1]-1)*100:+.1f}%')

    # --- Plot ---
    fig = plt.figure(figsize=(16, 11.5), facecolor='#0d1117')
    gs = fig.add_gridspec(3, 1, height_ratios=[3.4, 1.0, 1.2], hspace=0.16)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor('#0d1117')
        ax.tick_params(colors='#8b949e', labelsize=9.5)
        ax.grid(True, color='#21262d', lw=0.7, alpha=0.8)
        for sp_ in ax.spines.values():
            sp_.set_color('#30363d')

    # Background shading for Flat (0.0x) periods
    in_flat = False; f_start = 0
    for i in range(m):
        if pos1y[i] <= 0.01 and not in_flat:
            in_flat = True; f_start = i
        elif pos1y[i] > 0.01 and in_flat:
            ax1.axvspan(f_start - 0.5, i - 0.5, color='#8b949e', alpha=0.10)
            in_flat = False
    if in_flat:
        ax1.axvspan(f_start - 0.5, m - 0.5, color='#8b949e', alpha=0.10)

    # Candlesticks
    for i in range(m):
        up = c[i] >= o[i]
        col = '#26a69a' if up else '#ef5350'
        ax1.plot([i, i], [l[i], h[i]], color=col, lw=0.9, zorder=2)
        body_lo = min(o[i], c[i])
        body_h = max(abs(c[i] - o[i]), (h[i] - l[i]) * 0.05)
        ax1.add_patch(Rectangle((i - 0.34, body_lo), 0.68, body_h, facecolor=col, edgecolor=col, lw=0.6, zorder=3))

    # Moving averages
    ax1.plot(x, sma20, color='#00e5ff', lw=1.1, alpha=0.85, label='20SMA', zorder=4)
    ax1.plot(x, sma50, color='#ff9800', lw=1.4, alpha=0.9, label='50SMA', zorder=4)
    ax1.plot(x, sma100, color='#bc8cff', lw=1.4, ls='--', alpha=0.9, label='100SMA (≒20週線)', zorder=4)

    # Latest 52W FRVP reference lines
    val52 = float(fp52_raw['val'].iloc[-1])
    poc52 = float(fp52_raw['poc'].iloc[-1])
    ax1.axhline(poc52, color='#ffd54f', lw=0.9, ls=':', alpha=0.75)
    ax1.text(2, poc52 + 120, f'52週FRVP POC: {poc52:,.0f}', color='#ffd54f', fontsize=8.5, alpha=0.85)
    ax1.axhline(val52, color='#58a6ff', lw=0.9, ls=':', alpha=0.75)
    ax1.text(2, val52 - 350, f'52週FRVP VAL: {val52:,.0f}', color='#58a6ff', fontsize=8.5, alpha=0.85)

    # Plot Trade Signals
    yrng = float(np.max(h) - np.min(l))
    e_x, e_y, ex_x, ex_y, ad_x, ad_y, tr_x, tr_y = [], [], [], [], [], [], [], []
    last_lbl_x = {'ENTRY': -99, 'EXIT': -99}

    for xi, act, prev, new, px, st in act1y:
        if act == 'ENTRY':
            e_x.append(xi); e_y.append(l[xi] - yrng * 0.025)
            if xi - last_lbl_x['ENTRY'] >= 10:
                ax1.annotate(f'買 {new:.1f}x', xy=(xi, l[xi] - yrng * 0.025),
                             xytext=(0, -16), textcoords='offset points',
                             ha='center', va='top', color='#00ff88', fontsize=8.2, fontweight='bold',
                             bbox=dict(boxstyle='round,pad=0.18', fc='#0d1117', ec='#00ff88', lw=0.7, alpha=0.85))
                last_lbl_x['ENTRY'] = xi
        elif act == 'EXIT':
            ex_x.append(xi); ex_y.append(h[xi] + yrng * 0.025)
            if xi - last_lbl_x['EXIT'] >= 10:
                ax1.annotate('全決済 0x', xy=(xi, h[xi] + yrng * 0.025),
                             xytext=(0, 14), textcoords='offset points',
                             ha='center', va='bottom', color='#ff4d6d', fontsize=8.2, fontweight='bold',
                             bbox=dict(boxstyle='round,pad=0.18', fc='#0d1117', ec='#ff4d6d', lw=0.7, alpha=0.85))
                last_lbl_x['EXIT'] = xi
        elif act == 'ADD':
            ad_x.append(xi); ad_y.append(l[xi] - yrng * 0.018)
        elif act == 'TRIM':
            tr_x.append(xi); tr_y.append(h[xi] + yrng * 0.018)

    if e_x:  ax1.scatter(e_x,  e_y,  marker='^', s=115, color='#00ff88', edgecolors='#ffffff', lw=0.8, zorder=7, label='▲ 新規買い (0x→Long)')
    if ex_x: ax1.scatter(ex_x, ex_y, marker='v', s=115, color='#ff4d6d', edgecolors='#ffffff', lw=0.8, zorder=7, label='▼ 全決済 (Long→0x)')
    if ad_x: ax1.scatter(ad_x, ad_y, marker='^', s=48,  color='#00e5ff', alpha=0.85, zorder=6, label='▲ 買い増し (Scale-Up)')
    if tr_x: ax1.scatter(tr_x, tr_y, marker='v', s=48,  color='#ffb74d', alpha=0.85, zorder=6, label='▼ 一部利確/縮小 (Scale-Down)')

    ax1.set_ylim(np.min(l) - yrng * 0.11, np.max(h) + yrng * 0.11)
    ax1.set_xlim(-3, m + 4)
    ax1.set_ylabel('NQ=F 価格', color='#c9d1d9', fontsize=10.5)
    ax1.set_title(f'① NQ=F 日足ローソク足 ＋ NQ-BEL TRIAD-442 売買シグナル ({dates[0]} 〜 {dates[-1]} | 灰帯=ノーポジ期間)',
                  color='#e6edf3', fontsize=12.5, fontweight='bold', loc='left', pad=8)
    ax1.legend(loc='upper left', ncol=4, facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3', fontsize=8.6)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # --- Panel 2: Position Size (0..3x) ---
    ax2.step(x, pos1y, where='post', color='#00e5ff', lw=1.8)
    ax2.fill_between(x, pos1y, 0, step='post', color='#00e5ff', alpha=0.18)
    ax2.set_ylim(-0.15, 3.35)
    ax2.set_yticks([0, 1, 2, 3])
    ax2.set_ylabel('レバ倍率', color='#c9d1d9', fontsize=10)
    ax2.set_title('② ポジションサイズ推移 (0.0x=ノーポジ 〜 3.0x=最大ロング)',
                  color='#e6edf3', fontsize=11, fontweight='bold', loc='left', pad=5)
    plt.setp(ax2.get_xticklabels(), visible=False)

    # --- Panel 3: 1-Year Equity Curve ---
    ax3.plot(x, eq1y, color='#00e5ff', lw=2.0, label=f'NQ-BEL TRIAD-442: {(eq1y[-1]-1)*100:+.1f}%')
    ax3.plot(x, bh1y, color='#8b949e', lw=1.4, ls='--', label=f'NQ=F 1.0x ガチホ: {(bh1y[-1]-1)*100:+.1f}%')
    ax3.axhline(1.0, color='#30363d', lw=0.9)
    ax3.set_ylabel('1年資産倍率', color='#c9d1d9', fontsize=10)
    ax3.set_title('③ 直近1年 資産推移比較 (初期=1.00x・税引後)',
                  color='#e6edf3', fontsize=11, fontweight='bold', loc='left', pad=5)
    ax3.legend(loc='upper left', facecolor='#161b22', edgecolor='#30363d', labelcolor='#e6edf3', fontsize=9)

    # Monthly x-ticks
    tick_pos, tick_lbl = [], []
    seen_ym = set()
    for i, d in enumerate(dates):
        ym = d[:7]
        if ym not in seen_ym:
            seen_ym.add(ym)
            tick_pos.append(i)
            tick_lbl.append(ym)
    ax3.set_xticks(tick_pos)
    ax3.set_xticklabels(tick_lbl, rotation=0, fontsize=9)

    fig.suptitle('NQ=F 直近1年 ローソク足 売買シグナル検証 — NQ-BEL TRIAD-442 (完全ウォークフォワード)',
                 color='#ffffff', fontsize=14, fontweight='bold', y=0.985)

    out_png = BRAIN / 'nq_bel_triad_1y_signals.png'
    fig.savefig(out_png, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close(fig)
    print(f'Saved PNG -> {out_png}')


if __name__ == '__main__':
    main()
