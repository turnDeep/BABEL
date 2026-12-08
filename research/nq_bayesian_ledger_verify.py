"""Pure NQ=F Sequential Bayesian Experience Ledger (NQ-BEL) Walk-Forward Verification.

Strictly uses NQ=F daily OHLC ONLY (2000-09-18 .. 2026-12-07) — ZERO external data, ZERO lookahead!
Every trading day t:
  1) Extracts 5 discrete multi-timeframe structural state bits from NQ=F up to day t:
       (b_w_trend, b_d_ma_up, b_struct, b_ob_fvg, b_calm_vol)
  2) Adds the newly completed H=10-day experience from day (t - H) into the Experience Ledger
  3) Computes Hierarchical Empirical Bayes posterior expected return & variance for today's state
  4) Decides position (Flat / Long / Short / Fractional Kelly) executed at day (t + 1) Open
     with realistic futures slippage (2 bps one-way) and Japan 20.315% futures tax (separate annual netting).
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

SLIP = 0.0002   # 2 bps one-way for NQ=F E-mini futures
TAX = 0.20315   # Japan futures separate taxation (申告分離課税 20.315%, 3y loss carryforward)
HORIZON = 10    # 10 trading days (2 weeks) experience horizon


def extract_nq_states(df: pd.DataFrame) -> tuple[list[tuple[int, int, int, int, int]], np.ndarray]:
    n = len(df)
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)

    sma10 = pd.Series(c).rolling(10).mean().to_numpy(float)
    sma20 = pd.Series(c).rolling(20).mean().to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    sma100 = pd.Series(c).rolling(100).mean().to_numpy(float)  # ~20W weekly trend
    hi20_prev = pd.Series(h).rolling(20).max().shift(1).to_numpy(float)

    lr = np.diff(np.log(c), prepend=np.log(c[0]))
    vol20 = pd.Series(lr).rolling(20).std(ddof=1).to_numpy(float) * math.sqrt(252.0)

    # Strictly causal unmitigated Bullish OB / FVG tracker
    active_zones: list[tuple[float, float]] = []  # (lo, hi)
    states: list[tuple[int, int, int, int, int]] = []

    for t in range(n):
        # Update causal zones using ONLY bars <= t
        if t >= 3:
            # Causal Bullish FVG formed at t-2..t: l[t] > h[t-2]
            if l[t] > h[t - 2]:
                active_zones.append((h[t - 2], l[t]))
            # Causal Bullish OB confirmed at t (bearish bar at t-3 followed by >=2.5% 3-bar impulse)
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= 0.025 and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    active_zones.append((l[t - 3], h[t - 3]))

        # Prune broken zones (decisively broken below lo * 0.995) & keep latest 25 active zones
        if active_zones:
            active_zones = [(lo, hi) for (lo, hi) in active_zones if c[t] >= lo * 0.995][-25:]

        # Check if price is currently near/testing an unmitigated Bullish OB/FVG (within +3% above zone)
        at_demand = 0
        for lo, hi in active_zones:
            if lo * 0.99 <= l[t] <= hi * 1.03:
                at_demand = 1
                break

        b_w = 1 if (np.isfinite(sma100[t]) and c[t] >= sma100[t]) else 0
        b_ma = 1 if (t >= 2 and np.isfinite(sma20[t - 2]) and sma10[t] > sma10[t - 2] and sma20[t] > sma20[t - 2]) else 0
        b_st = 1 if (np.isfinite(sma50[t]) and (c[t] >= sma50[t] or (np.isfinite(hi20_prev[t]) and c[t] > hi20_prev[t]))) else 0
        b_vol = 1 if (np.isfinite(vol20[t]) and vol20[t] <= 0.25) else 0

        states.append((b_w, b_ma, b_st, at_demand, b_vol))

    return states, vol20


class BayesianExperienceLedger:
    """Hierarchical Empirical Bayes online experience tracker (strictly causal)."""

    def __init__(self, m0: float = 20.0, m1: float = 15.0):
        self.m0 = m0
        self.m1 = m1
        self.g_n = 0; self.g_sum = 0.0; self.g_sq = 0.0
        self.p_stats: dict[tuple, list[float]] = {}  # parent 3-bit -> [n, sum, sq, wins]
        self.s_stats: dict[tuple, list[float]] = {}  # full 5-bit -> [n, sum, sq, wins]

    def update(self, state: tuple[int, int, int, int, int], ret_h: float):
        self.g_n += 1; self.g_sum += ret_h; self.g_sq += ret_h * ret_h
        p = state[:3]
        for mp, key in ((self.p_stats, p), (self.s_stats, state)):
            rec = mp.get(key)
            if rec is None:
                mp[key] = [1.0, ret_h, ret_h * ret_h, 1.0 if ret_h > 0 else 0.0]
            else:
                rec[0] += 1.0; rec[1] += ret_h; rec[2] += ret_h * ret_h
                if ret_h > 0: rec[3] += 1.0

    def query(self, state: tuple[int, int, int, int, int]) -> dict:
        if self.g_n < 10:
            return dict(mu=0.0, var=0.0025, win_p=0.5, n_s=0, n_p=0, t_stat=0.0)
        g_mu = self.g_sum / self.g_n
        g_var = max(1e-5, self.g_sq / self.g_n - g_mu * g_mu)

        p = state[:3]
        pr = self.p_stats.get(p, [0.0, 0.0, 0.0, 0.0])
        np_, sp_, sqp_, wp_ = pr
        p_mu = (sp_ + self.m0 * g_mu) / (np_ + self.m0)
        p_var_raw = max(1e-5, (sqp_ / np_ - (sp_ / np_) ** 2)) if np_ >= 3 else g_var
        p_var = (np_ * p_var_raw + self.m0 * g_var) / (np_ + self.m0)
        p_win = (wp_ + self.m0 * 0.52) / (np_ + self.m0)

        sr = self.s_stats.get(state, [0.0, 0.0, 0.0, 0.0])
        ns, ss, sqs, ws = sr
        s_mu = (ss + self.m1 * p_mu) / (ns + self.m1)
        s_var_raw = max(1e-5, (sqs / ns - (ss / ns) ** 2)) if ns >= 3 else p_var
        s_var = (ns * s_var_raw + self.m1 * p_var) / (ns + self.m1)
        s_win = (ws + self.m1 * p_win) / (ns + self.m1)
        se = math.sqrt(s_var / max(1.0, ns + self.m1))
        return dict(mu=s_mu, var=s_var, win_p=s_win, n_s=int(ns), n_p=int(np_), t_stat=s_mu / max(se, 1e-6))


def simulate_nq_bel(
    df: pd.DataFrame, states: list[tuple], vol20: np.ndarray,
    eval_start: str, mode: str = 'long_flat', max_lev: float = 1.0,
    allow_short: bool = False, hysteresis: float = 0.25,
) -> dict:
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)

    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)
    ledger = BayesianExperienceLedger(m0=20.0, m1=15.0)

    # Warm up ledger strictly causally using ONLY outcomes completed BEFORE start_idx
    for t in range(100 + HORIZON, start_idx):
        obs_t = t - HORIZON
        ret_h = o[t] / o[obs_t + 1] - 1.0  # tradable open-to-open H-day return
        ledger.update(states[obs_t], ret_h)

    eq = 1.0
    cur_pos = 0.0  # leverage on NQ=F (e.g. -1.0 .. +3.0)
    yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0
    in_mkt_days = 0
    short_days = 0
    eq_curve = np.zeros(n - start_idx, dtype=float)
    lev_hist = np.zeros(n - start_idx, dtype=float)

    pend_pos = 0.0
    pend_trade = False
    last_post = {}

    for t in range(start_idx, n):
        dt = dates[t]; yr = int(dt[:4])

        # 1) Add newly completed H-day experience from (t - H) to ledger (ZERO lookahead!)
        obs_t = t - HORIZON
        if obs_t >= 100:
            ret_h = o[t] / o[obs_t + 1] - 1.0
            ledger.update(states[obs_t], ret_h)

        # 2) Mark-to-market overnight gap (prev close -> today open)
        if t > start_idx:
            r_on = o[t] / c[t - 1] - 1.0
            pnl_on = eq * cur_pos * r_on
            eq = max(1e-6, eq + pnl_on)
            yr_pnl += pnl_on

        # 3) Execute pending position change at today's Open
        if pend_trade:
            delta_l = abs(pend_pos - cur_pos)
            if delta_l > 1e-4:
                cost = eq * delta_l * SLIP
                eq = max(1e-6, eq - cost)
                yr_pnl -= cost
                cur_pos = pend_pos
                trades += 1
            pend_trade = False

        # 4) Mark-to-market intraday (today open -> today close)
        r_id = c[t] / o[t] - 1.0
        pnl_id = eq * cur_pos * r_id
        eq = max(1e-6, eq + pnl_id)
        yr_pnl += pnl_id

        # 5) Year-end futures tax settlement (20.315% separate taxation + 3y carryforward)
        is_ye = (t == n - 1) or (dates[t + 1][:4] != dt[:4])
        if is_ye:
            loss_carry = [(y, l) for (y, l) in loss_carry if (yr - y) <= 3 and l > 0]
            if yr_pnl > 0:
                rg = yr_pnl; nc = []
                for y, l in loss_carry:
                    if rg > 0: u = min(rg, l); rg -= u; l -= u
                    if l > 0: nc.append((y, l))
                loss_carry = nc
                if rg > 0:
                    eq = max(1e-6, eq - rg * TAX)
            elif yr_pnl < 0:
                loss_carry.append((yr, -yr_pnl))
            yr_pnl = 0.0

        eq_curve[t - start_idx] = eq
        lev_hist[t - start_idx] = cur_pos
        if abs(cur_pos) > 0.05: in_mkt_days += 1
        if cur_pos < -0.05: short_days += 1

        # 6) EOD Bayesian Decision for Day t+1 Open
        if mode == 'bh':
            if t == start_idx:
                pend_pos = max_lev; pend_trade = True
            continue

        post = ledger.query(states[t])
        last_post = post
        mu_h = post['mu']
        var_h = post['var']
        t_st = post['t_stat']

        if mode == 'long_flat':
            # Enter long if posterior expected 10d return > +0.35% (t > 0.5), exit to flat if < 0.0%
            if cur_pos == 0.0 and mu_h > 0.0035 and t_st > 0.6:
                tgt = max_lev
            elif cur_pos > 0.0 and mu_h < 0.0:
                tgt = 0.0
            else:
                tgt = cur_pos
        elif mode == 'long_short':
            if mu_h > 0.0035 and t_st > 0.6:
                tgt = max_lev
            elif allow_short and mu_h < -0.0040 and t_st < -0.8:
                tgt = -0.5 * max_lev
            elif abs(mu_h) < 0.0015:
                tgt = 0.0
            else:
                tgt = cur_pos
        else:  # 'kelly': Fractional Bayesian Kelly sized by posterior mu / (gamma * var)
            # Annualize/scale 10d Kelly: f* = mu_h / (gamma * var_h)
            gamma = 2.0
            raw_f = mu_h / max(gamma * var_h, 1e-5)
            # Only hold when positive expected edge; otherwise flat (or capped short if allowed)
            if mu_h <= 0.0015:
                tgt = max(-0.5, raw_f) if (allow_short and mu_h < -0.004 and t_st < -0.8) else 0.0
            else:
                tgt = float(np.clip(raw_f, 0.0, max_lev))
            # Hysteresis deadband to prevent daily churn
            if abs(tgt - cur_pos) < hysteresis and not (tgt == 0.0 and cur_pos != 0.0):
                tgt = cur_pos

        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt
            pend_trade = True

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
        in_mkt_pct=round(in_mkt_days / len(eq_curve) * 100.0, 1),
        short_pct=round(short_days / len(eq_curve) * 100.0, 1),
        last_post=last_post, last_state=states[-1],
    )


def main():
    df = vh.load_latest_nq()
    states, vol20 = extract_nq_states(df)

    configs = [
        ('Ref: NQ=F 1.0x Buy & Hold',                    dict(mode='bh',         max_lev=1.0)),
        ('Ref: NQ=F 2.0x Buy & Hold (Futures Margin)',   dict(mode='bh',         max_lev=2.0)),
        ('[BEL-1] 1.0x Long / Flat (No Short)',          dict(mode='long_flat',  max_lev=1.0)),
        ('[BEL-2] 1.0x Long / Flat / -0.5x Short',       dict(mode='long_short', max_lev=1.0, allow_short=True)),
        ('[BEL-3] Bayesian Kelly 0.0x .. 2.0x (Long)',   dict(mode='kelly',      max_lev=2.0, allow_short=False)),
        ('[BEL-4] Bayesian Kelly 0.0x .. 3.0x (Long)',   dict(mode='kelly',      max_lev=3.0, allow_short=False)),
        ('[BEL-5] Bayesian Kelly -0.5x .. 3.0x (L/S)',   dict(mode='kelly',      max_lev=3.0, allow_short=True)),
    ]

    for lbl, sd in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07 | Warmup 2000-2006 | Futures 20.315% Tax)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07 | Futures 20.315% Tax)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07 | Futures 20.315% Tax)', '2016-12-01'),
    ]:
        print('\n' + '=' * 116)
        print(f'  {lbl}')
        print('=' * 116)
        for name, kw in configs:
            r = simulate_nq_bel(df, states, vol20, sd, **kw)
            print(
                f"  {name:46s} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']:5.1f}% | MaxDD:{r['mdd']:5.1f}% | "
                f"Sh:{r['sharpe']:4.2f} | Cal:{r['calmar']:4.2f} | Tr:{r['trades']:4d} | AvgL:{r['avg_lev']:4.2f}x | Mkt:{r['in_mkt_pct']:4.1f}%"
            )
            if name == '[BEL-4] Bayesian Kelly 0.0x .. 3.0x (Long)' and sd == '2007-01-03':
                lp = r['last_post']; ls = r['last_state']
                print('\n  === LIVE BAYESIAN EXPERIENCE LEDGER READING (2026-12-07 Close) ===')
                print(f'  State (W_Trend, 10/20UP, Struct>=50/20H, At_OB/FVG, CalmVol<=25%): {ls}')
                print(f'  Historical Matches: Exact 5-bit N={lp["n_s"]} | Parent 3-bit N={lp["n_p"]}')
                print(f'  Posterior +10d Expected Return: {lp["mu"]*100:+.2f}% | Win Prob: {lp["win_p"]*100:.1f}% | t-stat: {lp["t_stat"]:+.2f}')
                raw_k = lp['mu'] / max(2.0 * lp['var'], 1e-5)
                print(f'  Recommended Bayesian Kelly Size (0..3x): {max(0.0, min(3.0, raw_k)) if lp["mu"] > 0.0015 else 0.0:.2f}x')


if __name__ == '__main__':
    main()
