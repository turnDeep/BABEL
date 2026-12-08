"""Pure NQ=F Sequential Bayesian Experience Ledger v2 (NQ-BEL v2) Verification.

Strictly NQ=F daily OHLC ONLY (2000-09-18 .. 2026-12-07) — ZERO external data, ZERO lookahead.
Upgrades over v1 (all strictly causal online learning):
  1. Exponentially-Weighted Hierarchical Empirical Bayes (forgetting factor lambda=0.9992/day, ~3.5y half-life)
  2. Multi-horizon experience blend (H=10d + H=20d)
  3. Conservative Bayesian Kelly using max(posterior_var, NQ_own_downside_semivar_20d)
  4. Posterior EMA smoothing (3d) + position deadband (0.35x) to kill 1-day whipsaws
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

SLIP = 0.0002
TAX = 0.20315


class DecayingBayesianLedger:
    """Strictly causal exponentially-weighted Hierarchical Empirical Bayes ledger."""

    def __init__(self, m0: float = 15.0, m1: float = 12.0, decay: float = 0.9992):
        self.m0 = m0
        self.m1 = m1
        self.decay = decay
        self.g = [0.0, 0.0, 0.0, 0.0]  # [n_eff, sum, sq, wins]
        self.p_stats: dict[tuple, list[float]] = {}
        self.s_stats: dict[tuple, list[float]] = {}

    def step_decay(self):
        d = self.decay
        self.g[0] *= d; self.g[1] *= d; self.g[2] *= d; self.g[3] *= d
        for mp in (self.p_stats, self.s_stats):
            for rec in mp.values():
                rec[0] *= d; rec[1] *= d; rec[2] *= d; rec[3] *= d

    def update(self, state: tuple[int, int, int, int, int], ret_h: float):
        w_win = 1.0 if ret_h > 0 else 0.0
        self.g[0] += 1.0; self.g[1] += ret_h; self.g[2] += ret_h * ret_h; self.g[3] += w_win
        p = state[:3]
        for mp, key in ((self.p_stats, p), (self.s_stats, state)):
            rec = mp.get(key)
            if rec is None:
                mp[key] = [1.0, ret_h, ret_h * ret_h, w_win]
            else:
                rec[0] += 1.0; rec[1] += ret_h; rec[2] += ret_h * ret_h; rec[3] += w_win

    def query(self, state: tuple[int, int, int, int, int]) -> dict:
        if self.g[0] < 10.0:
            return dict(mu=0.0, var=0.0025, win_p=0.5, n_s=0.0, n_p=0.0, t_stat=0.0)
        g_mu = self.g[1] / self.g[0]
        g_var = max(1e-5, self.g[2] / self.g[0] - g_mu * g_mu)

        p = state[:3]
        pr = self.p_stats.get(p, [0.0, 0.0, 0.0, 0.0])
        np_, sp_, sqp_, wp_ = pr
        p_mu = (sp_ + self.m0 * g_mu) / (np_ + self.m0)
        p_var_raw = max(1e-5, (sqp_ / np_ - (sp_ / np_) ** 2)) if np_ >= 3.0 else g_var
        p_var = (np_ * p_var_raw + self.m0 * g_var) / (np_ + self.m0)
        p_win = (wp_ + self.m0 * 0.53) / (np_ + self.m0)

        sr = self.s_stats.get(state, [0.0, 0.0, 0.0, 0.0])
        ns, ss, sqs, ws = sr
        s_mu = (ss + self.m1 * p_mu) / (ns + self.m1)
        s_var_raw = max(1e-5, (sqs / ns - (ss / ns) ** 2)) if ns >= 3.0 else p_var
        s_var = (ns * s_var_raw + self.m1 * p_var) / (ns + self.m1)
        s_win = (ws + self.m1 * p_win) / (ns + self.m1)
        se = math.sqrt(s_var / max(1.0, ns + self.m1))
        return dict(mu=s_mu, var=s_var, win_p=s_win, n_s=ns, n_p=np_, t_stat=s_mu / max(se, 1e-6))


def compute_downside_semivol(close: np.ndarray, win: int = 20) -> np.ndarray:
    lr = np.diff(np.log(close), prepend=np.log(close[0]))
    neg_sq = np.where(lr < 0.0, lr * lr, 0.0)
    # 2x downside semivariance (annualized) -> matches variance for symmetric dist, penalizes crashes
    dvar = pd.Series(neg_sq).rolling(win).mean().to_numpy(float) * 2.0 * 252.0
    return np.sqrt(np.maximum(dvar, 1e-6))


def simulate_v2(
    df: pd.DataFrame, states: list[tuple], dsv20: np.ndarray,
    eval_start: str, max_lev: float = 2.0, gamma: float = 2.0,
    decay: float = 0.9992, ema_span: int = 3, deadband: float = 0.35,
    mode: str = 'kelly',
) -> dict:
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    c = df['close'].to_numpy(float)
    start_idx = next(i for i, d in enumerate(dates) if d >= eval_start)

    H1, H2 = 10, 20
    L1 = DecayingBayesianLedger(m0=15.0, m1=12.0, decay=decay)
    L2 = DecayingBayesianLedger(m0=15.0, m1=12.0, decay=decay)

    for t in range(100 + H2, start_idx):
        L1.step_decay(); L2.step_decay()
        L1.update(states[t - H1], o[t] / o[t - H1 + 1] - 1.0)
        L2.update(states[t - H2], o[t] / o[t - H2 + 1] - 1.0)

    eq = 1.0; cur_pos = 0.0; yr_pnl = 0.0
    loss_carry: list[tuple[int, float]] = []
    trades = 0; in_mkt = 0
    eq_curve = np.zeros(n - start_idx)
    lev_hist = np.zeros(n - start_idx)
    pend_pos = 0.0; pend_trade = False

    alpha = 2.0 / (ema_span + 1.0)
    mu_ema = 0.0
    last_info = {}

    for t in range(start_idx, n):
        dt = dates[t]; yr = int(dt[:4])
        L1.step_decay(); L2.step_decay()
        if t - H1 >= 100:
            L1.update(states[t - H1], o[t] / o[t - H1 + 1] - 1.0)
        if t - H2 >= 100:
            L2.update(states[t - H2], o[t] / o[t - H2 + 1] - 1.0)

        if t > start_idx:
            pnl_on = eq * cur_pos * (o[t] / c[t - 1] - 1.0)
            eq = max(1e-6, eq + pnl_on); yr_pnl += pnl_on

        if pend_trade:
            dl = abs(pend_pos - cur_pos)
            if dl > 1e-4:
                cost = eq * dl * SLIP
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
                if rg > 0: eq = max(1e-6, eq - rg * TAX)
            elif yr_pnl < 0:
                loss_carry.append((yr, -yr_pnl))
            yr_pnl = 0.0

        eq_curve[t - start_idx] = eq
        lev_hist[t - start_idx] = cur_pos
        if cur_pos > 0.05: in_mkt += 1

        p1 = L1.query(states[t])
        p2 = L2.query(states[t])
        # Annualized posterior expected return & variance (blend 10d and 20d)
        mu_ann = 0.5 * (p1['mu'] * (252.0 / H1)) + 0.5 * (p2['mu'] * (252.0 / H2))
        var_hist_ann = 0.5 * (p1['var'] * (252.0 / H1)) + 0.5 * (p2['var'] * (252.0 / H2))
        dsv = float(dsv20[t]) if np.isfinite(dsv20[t]) else 0.22
        var_eff_ann = max(var_hist_ann, dsv * dsv)

        mu_ema = mu_ann if t == start_idx else (alpha * mu_ann + (1.0 - alpha) * mu_ema)
        last_info = dict(
            state=states[t], mu10=p1['mu'], mu20=p2['mu'], win10=p1['win_p'], win20=p2['win_p'],
            n10=p1['n_s'], n20=p2['n_s'], mu_ann=mu_ann, mu_ema=mu_ema, dsv=dsv,
            var_eff=var_eff_ann,
        )

        if mode == 'long_flat':
            if cur_pos == 0.0 and mu_ema > 0.06:
                tgt = max_lev
            elif cur_pos > 0.0 and mu_ema < 0.0:
                tgt = 0.0
            else:
                tgt = cur_pos
        else:
            if mu_ema <= 0.02:
                tgt = 0.0
            else:
                raw_f = mu_ema / max(gamma * var_eff_ann, 0.01)
                tgt = float(np.clip(raw_f, 0.0, max_lev))
            if abs(tgt - cur_pos) < deadband and not (tgt == 0.0 and cur_pos != 0.0):
                tgt = cur_pos

        last_info['tgt'] = tgt
        if abs(tgt - cur_pos) > 1e-4:
            pend_pos = tgt; pend_trade = True

    yrs = len(eq_curve) / 252.0
    net = float(eq_curve[-1])
    cagr = net ** (1.0 / yrs) - 1.0
    pk = np.maximum.accumulate(eq_curve)
    mdd = float(np.max(1.0 - eq_curve / pk))
    dr = np.diff(eq_curve) / np.maximum(eq_curve[:-1], 1e-9)
    sh = float(np.mean(dr) / (np.std(dr, ddof=1) + 1e-12) * math.sqrt(252.0))
    cal = cagr / max(mdd, 1e-6)
    return dict(net=net, cagr=cagr, mdd=mdd, sh=sh, cal=cal, tr=trades,
                avg_lev=float(np.mean(lev_hist)), mkt=in_mkt / len(eq_curve), last=last_info)


def main():
    df = vh.load_latest_nq()
    states, _ = bel1.extract_nq_states(df)
    dsv20 = compute_downside_semivol(df['close'].to_numpy(float), 20)

    for label, start in [
        ('20Y WALK-FORWARD (2007-01-03 .. 2026-12-07)', '2007-01-03'),
        ('16.8Y WALK-FORWARD (2010-02-11 .. 2026-12-07)', '2010-02-11'),
        ('10Y WALK-FORWARD (2016-12-01 .. 2026-12-07)', '2016-12-01'),
    ]:
        print('\n' + '=' * 116)
        print(f'  {label} | NQ=F ONLY | Futures 20.315% Tax')
        print('=' * 116)
        for name, kw in [
            ('[v2-A] 1.0x Long / Flat (Decaying Bayes + EMA3)', dict(mode='long_flat', max_lev=1.0)),
            ('[v2-B] Conservative Kelly 0..2.0x (g=1.8, Semivol)', dict(mode='kelly', max_lev=2.0, gamma=1.8)),
            ('[v2-C] Conservative Kelly 0..3.0x (g=1.5, Semivol)', dict(mode='kelly', max_lev=3.0, gamma=1.5)),
            ('[v2-D] Conservative Kelly 0..3.0x (g=1.2, Semivol)', dict(mode='kelly', max_lev=3.0, gamma=1.2)),
        ]:
            r = simulate_v2(df, states, dsv20, start, **kw)
            print(f"  {name:<50} | Net:{r['net']:7.2f}x | CAGR:{r['cagr']*100:5.1f}% | "
                  f"MaxDD:{r['mdd']*100:5.1f}% | Sh:{r['sh']:.2f} | Cal:{r['cal']:.2f} | "
                  f"Tr:{r['tr']:4d} | AvgL:{r['avg_lev']:.2f}x | Mkt:{r['mkt']*100:5.1f}%")
            if start == '2007-01-03' and 'v2-C' in name:
                li = r['last']
                print(f"\n  === LIVE NQ-BEL v2 READING (2026-12-07 Close) ===")
                print(f"  State (W_Trend, 10/20UP, Struct, At_OB/FVG, CalmVol): {li['state']}")
                print(f"  Effective Sample N (decayed): 10d={li['n10']:.1f} | 20d={li['n20']:.1f}")
                print(f"  Posterior +10d: {li['mu10']*100:+.2f}% (Win {li['win10']*100:.1f}%) | "
                      f"+20d: {li['mu20']*100:+.2f}% (Win {li['win20']*100:.1f}%)")
                print(f"  Annualized Posterior Mu: {li['mu_ann']*100:+.1f}% (3d EMA: {li['mu_ema']*100:+.1f}%) | "
                      f"NQ 20d Downside Semivol: {li['dsv']*100:.1f}%")
                print(f"  Recommended NQ=F Position (v2-C, 0..3x): {li['tgt']:.2f}x\n")


if __name__ == '__main__':
    main()
