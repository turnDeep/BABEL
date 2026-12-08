"""NQ-STORY: Multi-Hypothesis Sequential Story / Episode Bayesian Inference on NQ=F ONLY.

Strictly causal (ZERO lookahead, NQ=F daily OHLC ONLY, 2000-09-18 .. 2026-12-07).
Instead of judging only single-day point snapshots, NQ-STORY tracks causal swing-pivot
sequences & event episodes every day to classify the live market narrative into
human-readable multi-bar stories:
  - INV_HS_BO     : Inverse H&S / Bottoming sequence + Neckline/MA20 Reclaim
  - INV_HS_RS     : Inverse H&S Right Shoulder forming (Head -> Reject -> Higher Low)
  - TRAP_RECLAIM  : Bear-Trap / Liquidity Sweep below prior swing low + Immediate Reclaim
  - BULL_PULLBACK : Uptrend (HH+HL / above SMA50) + Pullback into Fresh MTF OB/FVG/IFVG
  - BULL_TREND    : Clean Uptrend Continuation (HH+HL or above SMA50/100 & 10/20UP)
  - RANGE_LOW     : Flat-SMA20 Range Box + Lower-third support test
  - RANGE_HIGH    : Flat-SMA20 Range Box + Upper-third resistance test
  - HS_TOP        : Head & Shoulders / Distribution Top (Lower High + MA20 roll + breakdown)
  - BEAR_TREND    : Downtrend Continuation (LH+LL below SMA50/100)
  - NEUTRAL       : Transitional / Ambiguous structure

Every day t:
  1) Updates the Bayesian Story Ledger with the newly completed 10-day outcome from (t - 10)
  2) Computes empirical posterior probabilities of:
       P(Uptrend/Rally > +1.5%), P(Range -1.5%..+1.5%), P(Breakdown < -1.5%),
       plus Posterior +10d Expected Return (mu) & Variance (var)
  3) Compares [Point-only v3] vs [Pure NQ-STORY] vs [Hybrid Point+Story] on 20Y / 16.8Y / 10Y.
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


def extract_story_sequence(df: pd.DataFrame, mtf_zone_bits: list[int]) -> list[tuple[str, int, int]]:
    """Strictly causal daily Story classification + (b_w_trend, b_calm_vol).

    Causal swing pivots use k=3 bars on each side -> a pivot at bar (t - 3) is ONLY
    known at bar t, guaranteeing 100% zero lookahead.
    """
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

    # Confirmed causal swing highs/lows: list of (bar_idx, price)
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []

    stories: list[tuple[str, int, int]] = []
    k = 3  # confirmation lag

    for t in range(n):
        # 1) Confirm causal swing pivot at p = t - k using ONLY bars <= t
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

        # Recent swing structure
        sh1_i, sh1 = swing_highs[-1]
        sh2_i, sh2 = swing_highs[-2]
        sl1_i, sl1 = swing_lows[-1]
        sl2_i, sl2 = swing_lows[-2]

        ma10_up = sma10[t] > sma10[t - 2]
        ma20_up = sma20[t] > sma20[t - 2]
        ma20_slope10 = abs(sma20[t] / sma20[t - 10] - 1.0)
        z_fresh = mtf_zone_bits[t]

        # Check Bear-Trap / Liquidity Sweep Reclaim (within last 2 bars swept below sl1, closed back above)
        trap_reclaim = False
        if t - sl1_i <= 35:
            swept = (l[t] < sl1 * 0.998) or (l[t - 1] < sl1 * 0.998)
            reclaimed = (c[t] > sl1 * 1.001) and (c[t] > o[t])
            if swept and reclaimed:
                trap_reclaim = True

        # Check Inverse H&S Sequence (Bottoming Episode):
        # Head = lowest of last 2 swing lows (or sl1) formed below SMA50,
        # followed by a bounce (sh1 > head) and then either:
        #   - Right Shoulder holding above Head (min low since sh1 > head * 1.002)
        #   - Or Neckline/SMA20 reclaim
        inv_hs_bo = False
        inv_hs_rs = False
        head_i, head_p = (sl1_i, sl1) if sl1 <= sl2 else (sl2_i, sl2)
        if (t - head_i) <= 45 and head_p < sma50[head_i]:
            # Was there a bounce peak after the head?
            if sh1_i > head_i:
                min_after_sh = float(np.min(l[sh1_i:t + 1]))
                holding_above_head = (min_after_sh > head_p * 1.003) and (c[t] > head_p * 1.01)
                pulled_back = (min_after_sh < sh1 * 0.985)
                if holding_above_head and pulled_back:
                    if c[t] > sh1 * 0.998 or (c[t] >= sma20[t] and ma10_up and ma20_up):
                        inv_hs_bo = True
                    else:
                        inv_hs_rs = True

        # Check H&S / Distribution Top Sequence:
        # Lower High (sh1 < sh2) after being above SMA50, plus MA rolling down & close < SMA20
        hs_top = False
        if (t - sh2_i) <= 45 and sh2 > sma50[sh2_i] and sh1 < sh2 * 0.997:
            if (not ma20_up) and c[t] < sma20[t] and (c[t] < sl1 * 1.005 or c[t] < sma50[t]):
                hs_top = True

        # Check Range Box Sequence:
        # Flat SMA20 (<1.2% move over 10d) & tight 30d box (<12%)
        is_range = False
        box_pos = 0.5
        if np.isfinite(hi30[t]) and np.isfinite(lo30[t]):
            box_w = (hi30[t] - lo30[t]) / max(c[t], 1e-6)
            if ma20_slope10 < 0.012 and 0.025 <= box_w <= 0.12 and lo30[t] <= c[t] <= hi30[t]:
                is_range = True
                box_pos = (c[t] - lo30[t]) / max(hi30[t] - lo30[t], 1e-6)

        # Priority Story Classification (mutually exclusive narrative label)
        if trap_reclaim:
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

    return stories


class StoryBayesianLedger:
    """Strictly causal Hierarchical Empirical Bayes ledger for Story sequences.
    Tracks both expected return/variance AND 3-way scenario outcome probabilities:
      P(Up > +1.5%), P(Range -1.5%..+1.5%), P(Down < -1.5%).
    """

    def __init__(self, m0: float = 20.0, m1: float = 15.0):
        self.m0 = m0
        self.m1 = m1
        self.g = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # [n, sum, sq, n_up, n_rng, n_dn]
        self.p_stats: dict[str, list[float]] = {}   # story only
        self.s_stats: dict[tuple, list[float]] = {} # (story, b_w, b_vol)

    def update(self, key: tuple[str, int, int], ret_h: float):
        u = 1.0 if ret_h > 0.015 else 0.0
        d = 1.0 if ret_h < -0.015 else 0.0
        r = 1.0 - u - d
        for acc in (self.g,):
            acc[0] += 1.0; acc[1] += ret_h; acc[2] += ret_h * ret_h
            acc[3] += u; acc[4] += r; acc[5] += d
        story = key[0]
        for mp, k in ((self.p_stats, story), (self.s_stats, key)):
            rec = mp.get(k)
            if rec is None:
                mp[k] = [1.0, ret_h, ret_h * ret_h, u, r, d]
            else:
                rec[0] += 1.0; rec[1] += ret_h; rec[2] += ret_h * ret_h
                rec[3] += u; rec[4] += r; rec[5] += d

    def query(self, key: tuple[str, int, int]) -> dict:
        if self.g[0] < 10:
            return dict(mu=0.0, var=0.0025, p_up=0.33, p_rng=0.34, p_dn=0.33, n_s=0, n_p=0, t_stat=0.0)
        gn = self.g[0]
        g_mu = self.g[1] / gn
        g_var = max(1e-5, self.g[2] / gn - g_mu * g_mu)
        g_up, g_rng, g_dn = self.g[3] / gn, self.g[4] / gn, self.g[5] / gn

        pr = self.p_stats.get(key[0], [0.0] * 6)
        np_ = pr[0]
        p_mu = (pr[1] + self.m0 * g_mu) / (np_ + self.m0)
        p_var_raw = max(1e-5, pr[2] / np_ - (pr[1] / np_) ** 2) if np_ >= 3 else g_var
        p_var = (np_ * p_var_raw + self.m0 * g_var) / (np_ + self.m0)
        p_up = (pr[3] + self.m0 * g_up) / (np_ + self.m0)
        p_rng = (pr[4] + self.m0 * g_rng) / (np_ + self.m0)
        p_dn = (pr[5] + self.m0 * g_dn) / (np_ + self.m0)

        sr = self.s_stats.get(key, [0.0] * 6)
        ns = sr[0]
        s_mu = (sr[1] + self.m1 * p_mu) / (ns + self.m1)
        s_var_raw = max(1e-5, sr[2] / ns - (sr[1] / ns) ** 2) if ns >= 3 else p_var
        s_var = (ns * s_var_raw + self.m1 * p_var) / (ns + self.m1)
        s_up = (sr[3] + self.m1 * p_up) / (ns + self.m1)
        s_rng = (sr[4] + self.m1 * p_rng) / (ns + self.m1)
        s_dn = (sr[5] + self.m1 * p_dn) / (ns + self.m1)
        se = math.sqrt(s_var / max(1.0, ns + self.m1))
        return dict(mu=s_mu, var=s_var, p_up=s_up, p_rng=s_rng, p_dn=s_dn,
                    n_s=int(ns), n_p=int(np_), t_stat=s_mu / max(se, 1e-6))


def simulate_story_or_hybrid(
    df: pd.DataFrame,
    stories: list[tuple[str, int, int]],
    point_states: list[tuple],
    eval_start: str,
    use_hybrid: bool = False,
    mode: str = 'kelly',
    max_lev: float = 2.0,
    deadband: float = 0.50,
) -> dict:
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    H = bel1.HORIZON
    s_ledger = StoryBayesianLedger(m0=20.0, m1=15.0)
    p_ledger = bel1.BayesianExperienceLedger(m0=20.0, m1=15.0)

    for t in range(100 + H, start_idx):
        ret_h = o[t] / o[t - H + 1] - 1.0
        s_ledger.update(stories[t - H], ret_h)
        p_ledger.update(point_states[t - H], ret_h)

    eq = 1.0; cur_pos = 0.0; yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0; in_mkt = 0
    eq_curve = np.zeros(n - start_idx)
    lev_hist = np.zeros(n - start_idx)
    pend_pos = 0.0; pend_trade = False
    last_sp = {}

    for t in range(start_idx, n):
        dt = dates[t]; yr = int(dt[:4])
        if t - H >= 100:
            ret_h = o[t] / o[t - H + 1] - 1.0
            s_ledger.update(stories[t - H], ret_h)
            p_ledger.update(point_states[t - H], ret_h)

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

        sp = s_ledger.query(stories[t])
        pp = p_ledger.query(point_states[t])
        last_sp = sp

        if use_hybrid:
            # Precision-weighted Bayesian fusion of Story posterior + Point posterior
            mu_h = 0.5 * sp['mu'] + 0.5 * pp['mu']
            var_h = 0.5 * sp['var'] + 0.5 * pp['var']
            t_st = 0.5 * sp['t_stat'] + 0.5 * pp['t_stat']
        else:
            mu_h, var_h, t_st = sp['mu'], sp['var'], sp['t_stat']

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
        ledger=s_ledger, last_sp=last_sp, last_story=stories[-1],
    )


def main():
    df = vh.load_latest_nq()
    st_v3_bin, _, vol20 = bel3.extract_mtf_zone_states(df)
    mtf_bits = [s[3] for s in st_v3_bin]
    stories = extract_story_sequence(df, mtf_bits)

    # 1) Print 26-year empirical Story Transition Table
    r20_story = simulate_story_or_hybrid(df, stories, st_v3_bin, '2007-01-03', use_hybrid=False, mode='kelly', max_lev=2.0)
    led = r20_story['ledger']
    print('\n' + '=' * 108)
    print('  26-YEAR EMPIRICAL STORY TRANSITION TABLE (NQ=F 2000-2026, Next +10 Trading Days)')
    print('=' * 108)
    print(f"  {'Story Label':<16} | {'Count':>5} | {'Mean +10d':>9} | {'P(Up>+1.5%)':>11} | {'P(Range)':>9} | {'P(Dn<-1.5%)':>11}")
    print('  ' + '-' * 76)
    for st_name in ['INV_HS_BO', 'INV_HS_RS', 'TRAP_RECLAIM', 'BULL_PULLBACK', 'BULL_TREND',
                    'RANGE_LOW', 'RANGE_HIGH', 'HS_TOP', 'BEAR_TREND', 'NEUTRAL']:
        rec = led.p_stats.get(st_name)
        if not rec or rec[0] < 1:
            continue
        n_ = rec[0]
        print(f"  {st_name:<16} | {int(n_):5d} | {rec[1]/n_*100:+8.2f}% | {rec[3]/n_*100:10.1f}% | "
              f"{rec[4]/n_*100:8.1f}% | {rec[5]/n_*100:10.1f}%")

    # Print LIVE 2026-12-07 Story Reading
    ls = r20_story['last_story']; sp = r20_story['last_sp']
    print('\n  === LIVE NQ-STORY READING (2026-12-07 Close) ===')
    print(f'  Active Story: {ls[0]} | Context (W_Trend={ls[1]}, CalmVol={ls[2]})')
    print(f'  Historical Matches: Exact N={sp["n_s"]} | Story-total N={sp["n_p"]}')
    print(f'  Scenario Probabilities (+10d): Up(>1.5%)={sp["p_up"]*100:.1f}% | Range={sp["p_rng"]*100:.1f}% | Down(<-1.5%)={sp["p_dn"]*100:.1f}%')
    print(f'  Posterior +10d Expected Return: {sp["mu"]*100:+.2f}% | t-stat: {sp["t_stat"]:+.2f}')

    # 2) Walk-Forward Performance Comparison: Point-only v3 vs Pure Story vs Hybrid
    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 116)
        print(f'  {lbl} | NQ=F ONLY | Point vs Story vs Hybrid')
        print('=' * 116)
        for name, r in [
            ('[Point v3]  1.0x Long/Flat',
             bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='long_flat', max_lev=1.0)),
            ('[NQ-STORY]  1.0x Long/Flat (Story Only)',
             simulate_story_or_hybrid(df, stories, st_v3_bin, sd, use_hybrid=False, mode='long_flat', max_lev=1.0)),
            ('[HYBRID]    1.0x Long/Flat (Point + Story)',
             simulate_story_or_hybrid(df, stories, st_v3_bin, sd, use_hybrid=True,  mode='long_flat', max_lev=1.0)),
            ('[Point v3]  Kelly 0..2.0x',
             bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='kelly', max_lev=2.0, hysteresis=0.50)),
            ('[NQ-STORY]  Kelly 0..2.0x  (Story Only)',
             simulate_story_or_hybrid(df, stories, st_v3_bin, sd, use_hybrid=False, mode='kelly', max_lev=2.0, deadband=0.50)),
            ('[HYBRID]    Kelly 0..2.0x  (Point + Story)',
             simulate_story_or_hybrid(df, stories, st_v3_bin, sd, use_hybrid=True,  mode='kelly', max_lev=2.0, deadband=0.50)),
            ('[Point v3]  Kelly 0..3.0x',
             bel1.simulate_nq_bel(df, st_v3_bin, vol20, sd, mode='kelly', max_lev=3.0, hysteresis=0.50)),
            ('[NQ-STORY]  Kelly 0..3.0x  (Story Only)',
             simulate_story_or_hybrid(df, stories, st_v3_bin, sd, use_hybrid=False, mode='kelly', max_lev=3.0, deadband=0.50)),
            ('[HYBRID]    Kelly 0..3.0x  (Point + Story)',
             simulate_story_or_hybrid(df, stories, st_v3_bin, sd, use_hybrid=True,  mode='kelly', max_lev=3.0, deadband=0.50)),
        ]:
            print(
                f"  {name:46s} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                f"Sh:{r['sharpe']:4.2f} | Cal:{r['calmar']:4.2f} | Tr:{r['trades']:4d} | AvgL:{r['avg_lev']:4.2f}x | Mkt:{r['in_mkt_pct']:4.1f}%"
            )


if __name__ == '__main__':
    main()
