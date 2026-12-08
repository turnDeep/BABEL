"""NQ-BEL TRIAD: 3-Pillar Strictly Causal Bayesian Experience Ensemble on NQ=F ONLY.

Pillar 1 (Point + MTF Zone): 5-bit (W_Trend, 10/20UP, Struct, Fresh_MTF_OB/FVG/IFVG, CalmVol)
Pillar 2 (Story Sequence)  : Multi-bar human episodes (INV_HS, HS_TOP, RANGE, TRAP, BULL/BEAR)
Pillar 3 (Pseudo-FRVP 52W) : Strictly causal 252-day Volume/TPO Profile (VA_pos x HVN/MID/LVN)

Strictly NQ=F daily OHLC ONLY (2000-09-18 .. 2026-12-07), ZERO lookahead,
Japan futures 20.315% annual net tax + 3y loss carryforward, 2 bps one-way slippage.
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
import verify_frvp_edge as vfr


def extract_frvp52_states(df: pd.DataFrame, st_v3: list[tuple]) -> list[tuple[str, int, int]]:
    """Build strictly causal 52W (252d) Pseudo-FRVP state key: (va_density_label, b_w, b_vol)."""
    fp = vfr.compute_frvp_features(df, win=252, n_bins=32)
    keys: list[tuple[str, int, int]] = []
    for t in range(len(df)):
        b_w = st_v3[t][0]
        b_vol = st_v3[t][4]
        zp = fp['zone_pos'].iat[t]
        vp = fp['vol_pct'].iat[t]
        if not zp or not np.isfinite(vp):
            lbl = 'WARMUP'
        else:
            dens = 'HVN' if vp >= 0.75 else ('LVN' if vp < 0.25 else 'MID')
            # Compact 2-level label so sample count per bucket stays large (>100)
            short_zp = zp.split('_')[1]  # ABOVE, UPPER, LOWER, BELOW
            lbl = f'{short_zp}_{dens}'
        keys.append((lbl, b_w, b_vol))
    return keys


def simulate_triad(
    df: pd.DataFrame,
    point_states: list[tuple],
    stories: list[tuple[str, int, int]],
    frvp_states: list[tuple[str, int, int]],
    eval_start: str,
    weights: tuple[float, float, float] = (0.4, 0.4, 0.2),
    mode: str = 'kelly',
    max_lev: float = 3.0,
    deadband: float = 0.50,
) -> dict:
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    H = bel1.HORIZON
    p_ledger = bel1.BayesianExperienceLedger(m0=20.0, m1=15.0)
    s_ledger = nqs.StoryBayesianLedger(m0=20.0, m1=15.0)
    f_ledger = nqs.StoryBayesianLedger(m0=20.0, m1=15.0)  # same hierarchical ledger for FRVP states

    # Warmup strictly causally (FRVP52W becomes valid at t=252)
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
    lev_hist = np.zeros(n - start_idx)
    pend_pos = 0.0; pend_trade = False
    wp, ws, wf = weights
    last_diag = {}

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
        lev_hist[t - start_idx] = cur_pos
        if cur_pos > 0.05: in_mkt += 1

        pp = p_ledger.query(point_states[t])
        sp = s_ledger.query(stories[t])
        fp = f_ledger.query(frvp_states[t])

        mu_h = wp * pp['mu'] + ws * sp['mu'] + wf * fp['mu']
        var_h = wp * pp['var'] + ws * sp['var'] + wf * fp['var']
        t_st = wp * pp['t_stat'] + ws * sp['t_stat'] + wf * fp['t_stat']

        if mode == 'long_flat':
            if cur_pos == 0.0 and mu_h > 0.0035 and t_st > 0.6:
                tgt = max_lev
            elif cur_pos > 0.0 and mu_h < 0.0:
                tgt = 0.0
            else:
                tgt = cur_pos
        else:
            raw_f = mu_h / max(2.0 * var_h, 1e-5)
            tgt = 0.0 if mu_h <= 0.0015 else float(np.clip(raw_f, 0.0, max_lev))
            if abs(tgt - cur_pos) < deadband and not (tgt == 0.0 and cur_pos != 0.0):
                tgt = cur_pos

        if t == n - 1:
            last_diag = dict(
                p_state=point_states[t], p_mu=pp['mu'],
                s_state=stories[t], s_mu=sp['mu'],
                f_state=frvp_states[t], f_mu=fp['mu'], f_n=fp['n_s'],
                mu_comb=mu_h, t_comb=t_st, tgt=tgt,
            )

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
        last=last_diag,
    )


def main():
    df = vh.load_latest_nq()
    st_v3_bin, _, _ = bel3.extract_mtf_zone_states(df)
    stories = nqs.extract_story_sequence(df, [s[3] for s in st_v3_bin])
    frvp52 = extract_frvp52_states(df, st_v3_bin)

    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 116)
        print(f'  {lbl} | NQ=F ONLY | HYBRID (2-Pillar) vs TRIAD (3-Pillar + 52W FRVP)')
        print('=' * 116)
        for name, kw in [
            ('[HYBRID]    1.0x Long/Flat (0.5P + 0.5S)',             dict(weights=(0.50, 0.50, 0.00), mode='long_flat', max_lev=1.0)),
            ('[TRIAD-442] 1.0x Long/Flat (0.4P + 0.4S + 0.2F)',    dict(weights=(0.40, 0.40, 0.20), mode='long_flat', max_lev=1.0)),
            ('[TRIAD-EQ]  1.0x Long/Flat (1/3 P + 1/3 S + 1/3 F)', dict(weights=(1/3,  1/3,  1/3),  mode='long_flat', max_lev=1.0)),
            ('[HYBRID]    Kelly 0..2.0x  (0.5P + 0.5S)',           dict(weights=(0.50, 0.50, 0.00), mode='kelly',     max_lev=2.0)),
            ('[TRIAD-442] Kelly 0..2.0x  (0.4P + 0.4S + 0.2F)',    dict(weights=(0.40, 0.40, 0.20), mode='kelly',     max_lev=2.0)),
            ('[TRIAD-EQ]  Kelly 0..2.0x  (1/3 P + 1/3 S + 1/3 F)', dict(weights=(1/3,  1/3,  1/3),  mode='kelly',     max_lev=2.0)),
            ('[HYBRID]    Kelly 0..3.0x  (0.5P + 0.5S)',           dict(weights=(0.50, 0.50, 0.00), mode='kelly',     max_lev=3.0)),
            ('[TRIAD-442] Kelly 0..3.0x  (0.4P + 0.4S + 0.2F)',    dict(weights=(0.40, 0.40, 0.20), mode='kelly',     max_lev=3.0)),
            ('[TRIAD-EQ]  Kelly 0..3.0x  (1/3 P + 1/3 S + 1/3 F)', dict(weights=(1/3,  1/3,  1/3),  mode='kelly',     max_lev=3.0)),
        ]:
            r = simulate_triad(df, st_v3_bin, stories, frvp52, sd, **kw)
            print(
                f"  {name:50s} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                f"Sh:{r['sharpe']:4.2f} | Cal:{r['calmar']:4.2f} | Tr:{r['trades']:4d} | AvgL:{r['avg_lev']:4.2f}x | Mkt:{r['in_mkt_pct']:4.1f}%"
            )
            if sd == '2007-01-03' and name == '[TRIAD-442] Kelly 0..3.0x  (0.4P + 0.4S + 0.2F)':
                ld = r['last']
                print('\n  === LIVE NQ-BEL TRIAD READING (2026-12-07 Close) ===')
                print(f'  Pillar 1 (Point+MTF) : {ld["p_state"]} -> +10d mu = {ld["p_mu"]*100:+.2f}%')
                print(f'  Pillar 2 (Story)     : {ld["s_state"]} -> +10d mu = {ld["s_mu"]*100:+.2f}%')
                print(f'  Pillar 3 (52W FRVP)  : {ld["f_state"]} (N={ld["f_n"]}) -> +10d mu = {ld["f_mu"]*100:+.2f}%')
                print(f'  Fused 3-Pillar +10d mu = {ld["mu_comb"]*100:+.2f}% (t={ld["t_comb"]:+.2f}) -> Recommended Size: {ld["tgt"]:.2f}x\n')


if __name__ == '__main__':
    main()
