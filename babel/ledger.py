"""Full-Memory Hierarchical Empirical Bayes Experience Ledgers for BABEL."""
from __future__ import annotations

import math


class PointBayesianLedger:
    """Hierarchical Empirical Bayes ledger for 5-bit Pillar 1 states: Global -> Parent(3-bit) -> Exact(5-bit)."""

    def __init__(self, m0: float = 20.0, m1: float = 15.0):
        self.m0 = m0
        self.m1 = m1
        self.g_n = 0.0
        self.g_sum = 0.0
        self.g_sq = 0.0
        self.p_stats: dict[tuple, list[float]] = {}
        self.s_stats: dict[tuple, list[float]] = {}

    def update(self, state: tuple[int, int, int, int, int], ret_h: float) -> None:
        self.g_n += 1.0
        self.g_sum += ret_h
        self.g_sq += ret_h * ret_h
        p = state[:3]
        for mp, key in ((self.p_stats, p), (self.s_stats, state)):
            rec = mp.get(key)
            if rec is None:
                mp[key] = [1.0, ret_h, ret_h * ret_h, 1.0 if ret_h > 0 else 0.0]
            else:
                rec[0] += 1.0
                rec[1] += ret_h
                rec[2] += ret_h * ret_h
                if ret_h > 0:
                    rec[3] += 1.0

    def query(self, state: tuple[int, int, int, int, int]) -> dict:
        if self.g_n < 10:
            return dict(mu=0.0, var=0.0025, win_p=0.5, n_s=0, n_p=0, t_stat=0.0)
        g_mu = self.g_sum / self.g_n
        g_var = max(1e-5, self.g_sq / self.g_n - g_mu * g_mu)

        p = state[:3]
        np_, sp_, sqp_, wp_ = self.p_stats.get(p, [0.0, 0.0, 0.0, 0.0])
        p_mu = (sp_ + self.m0 * g_mu) / (np_ + self.m0)
        p_var_raw = max(1e-5, (sqp_ / np_ - (sp_ / np_) ** 2)) if np_ >= 3 else g_var
        p_var = (np_ * p_var_raw + self.m0 * g_var) / (np_ + self.m0)
        p_win = (wp_ + self.m0 * 0.52) / (np_ + self.m0)

        ns, ss, sqs, ws = self.s_stats.get(state, [0.0, 0.0, 0.0, 0.0])
        s_mu = (ss + self.m1 * p_mu) / (ns + self.m1)
        s_var_raw = max(1e-5, (sqs / ns - (ss / ns) ** 2)) if ns >= 3 else p_var
        s_var = (ns * s_var_raw + self.m1 * p_var) / (ns + self.m1)
        s_win = (ws + self.m1 * p_win) / (ns + self.m1)
        se = math.sqrt(s_var / max(1.0, ns + self.m1))
        return dict(mu=s_mu, var=s_var, win_p=s_win, n_s=int(ns), n_p=int(np_), t_stat=s_mu / max(se, 1e-6))


class CategoricalBayesianLedger:
    """Hierarchical Empirical Bayes ledger for Story (Pillar 2) & 52W FRVP (Pillar 3).
    Tracks expected return, variance, and 3-way probabilities: P(Up>+1.5%), P(Range), P(Dn<-1.5%).
    """

    def __init__(self, m0: float = 20.0, m1: float = 15.0):
        self.m0 = m0
        self.m1 = m1
        self.g = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.p_stats: dict[str, list[float]] = {}
        self.s_stats: dict[tuple, list[float]] = {}

    def update(self, key: tuple[str, int, int], ret_h: float) -> None:
        u = 1.0 if ret_h > 0.015 else 0.0
        d = 1.0 if ret_h < -0.015 else 0.0
        r = 1.0 - u - d
        self.g[0] += 1.0
        self.g[1] += ret_h
        self.g[2] += ret_h * ret_h
        self.g[3] += u
        self.g[4] += r
        self.g[5] += d

        for mp, k in ((self.p_stats, key[0]), (self.s_stats, key)):
            rec = mp.get(k)
            if rec is None:
                mp[k] = [1.0, ret_h, ret_h * ret_h, u, r, d]
            else:
                rec[0] += 1.0
                rec[1] += ret_h
                rec[2] += ret_h * ret_h
                rec[3] += u
                rec[4] += r
                rec[5] += d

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
        return dict(
            mu=s_mu, var=s_var, p_up=s_up, p_rng=s_rng, p_dn=s_dn,
            n_s=int(ns), n_p=int(np_), t_stat=s_mu / max(se, 1e-6),
        )
