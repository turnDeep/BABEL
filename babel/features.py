"""Strictly causal 3-Pillar feature extractors for BABEL (NQ=F daily OHLC ONLY, zero lookahead).

Pillar 1 (Point + Fresh MTF Zone):
  5-bit tuple (b_w_trend, b_d_ma_up, b_struct, b_mtf_zone, b_calm_vol)
  with empirically verified Daily & Weekly OB/FVG/IFVG lifetimes, touch limits (<=2),
  and penetration depth rules (Daily CE/Sweep+Reclaim vs Weekly inside-band hold).

Pillar 2 (Sequential Story Grammar):
  Multi-bar causal swing-pivot episodes (k=3 lag -> zero lookahead):
  INV_HS_BO, INV_HS_RS, TRAP_RECLAIM, BULL_PULLBACK, BULL_TREND,
  RANGE_LOW, RANGE_HIGH, HS_TOP, BEAR_TREND, NEUTRAL + (b_w_trend, b_calm_vol).

Pillar 3 (52-Week Pseudo-FRVP):
  Strictly causal 252-trading-day TPO/Volume Profile (bars [t-252..t-1]):
  Value Area position (ABOVE/UPPER/LOWER/BELOW) x Density (HVN/MID/LVN) + (b_w_trend, b_calm_vol).

Optional Circuit Breaker:
  5-signal simultaneous structural collapse count (4/5 triggers emergency flat).
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def extract_pillar1_mtf_states(df: pd.DataFrame) -> list[tuple[int, int, int, int, int]]:
    n = len(df)
    dates = pd.to_datetime(df["date"])
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)

    sma10 = pd.Series(c).rolling(10).mean().to_numpy(float)
    sma20 = pd.Series(c).rolling(20).mean().to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    sma100 = pd.Series(c).rolling(100).mean().to_numpy(float)
    hi20_prev = pd.Series(h).rolling(20).max().shift(1).to_numpy(float)
    lr = np.diff(np.log(c), prepend=np.log(c[0]))
    vol20 = pd.Series(lr).rolling(20).std(ddof=1).to_numpy(float) * math.sqrt(252.0)

    d_zones: list[dict] = []
    d_bear_fvgs: list[dict] = []
    w_bars: list[tuple[float, float, float, float]] = []
    w_zones: list[dict] = []
    w_bear_fvgs: list[dict] = []
    cur_wk = None
    wk_o = wk_h = wk_l = wk_c = 0.0

    states: list[tuple[int, int, int, int, int]] = []

    for t in range(n):
        iso = dates.iloc[t].isocalendar()
        wk_id = (int(iso.year), int(iso.week))

        # 1) Strictly causal weekly bar completion on week rollover
        if cur_wk is None:
            cur_wk = wk_id
            wk_o, wk_h, wk_l, wk_c = o[t], h[t], l[t], c[t]
        elif wk_id != cur_wk:
            w_bars.append((wk_o, wk_h, wk_l, wk_c))
            wt = len(w_bars) - 1
            wo, wh, wl, wc = w_bars[wt]

            nw_z = []
            for z in w_zones:
                age_w = wt - z["birth"]
                max_w = 13 if z["kind"] == "OB" else (26 if z["kind"] == "FVG" else 4)
                if age_w > max_w or wc < z["lo"] * 0.995:
                    continue
                if wl <= z["hi"] and wh >= z["lo"] and (wt - z["last_touch"] >= 2):
                    z["touches"] += 1
                    z["last_touch"] = wt
                if z["touches"] <= 2:
                    nw_z.append(z)
            w_zones = nw_z

            nw_bf = []
            for bf in w_bear_fvgs:
                if wt - bf["birth"] > 26:
                    continue
                if wc > bf["hi"] * 1.002:
                    w_zones.append(dict(kind="IFVG", birth=wt, lo=bf["lo"], hi=bf["hi"], touches=0, last_touch=wt))
                else:
                    nw_bf.append(bf)
            w_bear_fvgs = nw_bf

            if wt >= 3:
                if wl > w_bars[wt - 2][1] and (wl - w_bars[wt - 2][1]) / wc >= 0.002:
                    w_zones.append(dict(kind="FVG", birth=wt, lo=w_bars[wt - 2][1], hi=wl, touches=0, last_touch=wt))
                if wh < w_bars[wt - 2][2] and (w_bars[wt - 2][2] - wh) / wc >= 0.002:
                    w_bear_fvgs.append(dict(birth=wt, lo=wh, hi=w_bars[wt - 2][2]))
                if wt >= 8 and w_bars[wt - 3][3] < w_bars[wt - 3][0]:
                    imp = max(w_bars[wt - 2][3], w_bars[wt - 1][3], wc) / w_bars[wt - 3][3] - 1.0
                    prev_hi = max(w_bars[k][1] for k in range(wt - 8, wt - 3))
                    if imp >= 0.045 and max(w_bars[wt - 2][3], w_bars[wt - 1][3], wc) > prev_hi:
                        w_zones.append(dict(kind="OB", birth=wt, lo=w_bars[wt - 3][2], hi=w_bars[wt - 3][1], touches=0, last_touch=wt))

            cur_wk = wk_id
            wk_o, wk_h, wk_l, wk_c = o[t], h[t], l[t], c[t]
        else:
            wk_h = max(wk_h, h[t])
            wk_l = min(wk_l, l[t])
            wk_c = c[t]

        # 2) Weekly high-quality touch (inside-band for OB/IFVG, close>=lo for FVG)
        w_hq = 0
        for z in w_zones:
            if z["touches"] >= 2:
                continue
            lo, hi = z["lo"], z["hi"]
            if z["kind"] in ("OB", "IFVG"):
                if l[t] <= hi * 1.005 and l[t] >= lo * 0.998 and c[t] >= lo:
                    w_hq = 1
                    break
            else:
                if l[t] <= hi * 1.005 and h[t] >= lo * 0.995 and c[t] >= lo:
                    w_hq = 1
                    break

        # 3) Daily high-quality touch (CE 30-70% or Sweep+Reclaim + close>=top)
        d_hq = 0
        nd_z = []
        for z in d_zones:
            age = t - z["birth"]
            max_d = 5 if z["kind"] in ("FVG", "IFVG") else 20
            if age > max_d or c[t] < z["lo"] * 0.995:
                continue
            lo, hi = z["lo"], z["hi"]
            width = max(hi - lo, 1e-6)
            if l[t] <= hi and h[t] >= lo:
                depth = (hi - l[t]) / width
                is_sweep = (l[t] < lo and c[t] >= lo)
                is_ce = (0.30 <= depth <= 0.70 and c[t] >= lo)
                is_ifvg_top = (z["kind"] == "IFVG" and depth < 0.30 and c[t] >= hi)
                if (is_sweep or is_ce or is_ifvg_top) and c[t] >= hi * 0.998 and z["touches"] < 2:
                    d_hq = 1
                if t - z["last_touch"] >= 3:
                    z["touches"] += 1
                    z["last_touch"] = t
            if z["touches"] <= 2:
                nd_z.append(z)
        d_zones = nd_z

        nd_bf = []
        for bf in d_bear_fvgs:
            if t - bf["birth"] > 20:
                continue
            if c[t] > bf["hi"] * 1.002:
                d_zones.append(dict(kind="IFVG", birth=t, lo=bf["lo"], hi=bf["hi"], touches=0, last_touch=t))
            else:
                nd_bf.append(bf)
        d_bear_fvgs = nd_bf

        if t >= 3:
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) / c[t] >= 0.002:
                d_zones.append(dict(kind="FVG", birth=t, lo=h[t - 2], hi=l[t], touches=0, last_touch=t))
            if h[t] < l[t - 2] and (l[t - 2] - h[t]) / c[t] >= 0.002:
                d_bear_fvgs.append(dict(birth=t, lo=h[t], hi=l[t - 2]))
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= 0.025 and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    d_zones.append(dict(kind="OB", birth=t, lo=l[t - 3], hi=h[t - 3], touches=0, last_touch=t))

        b_w = 1 if (np.isfinite(sma100[t]) and c[t] >= sma100[t]) else 0
        b_ma = 1 if (t >= 2 and np.isfinite(sma20[t - 2]) and sma10[t] > sma10[t - 2] and sma20[t] > sma20[t - 2]) else 0
        b_st = 1 if (np.isfinite(sma50[t]) and (c[t] >= sma50[t] or (np.isfinite(hi20_prev[t]) and c[t] > hi20_prev[t]))) else 0
        b_vol = 1 if (np.isfinite(vol20[t]) and vol20[t] <= 0.25) else 0
        z_bin = 1 if (w_hq == 1 or d_hq == 1) else 0
        states.append((b_w, b_ma, b_st, z_bin, b_vol))

    return states


def extract_pillar2_stories(df: pd.DataFrame, mtf_zone_bits: list[int]) -> list[tuple[str, int, int]]:
    n = len(df)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)

    sma10 = pd.Series(c).rolling(10).mean().to_numpy(float)
    sma20 = pd.Series(c).rolling(20).mean().to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    sma100 = pd.Series(c).rolling(100).mean().to_numpy(float)
    hi30 = pd.Series(h).rolling(30).max().shift(1).to_numpy(float)
    lo30 = pd.Series(l).rolling(30).min().shift(1).to_numpy(float)
    lr = np.diff(np.log(c), prepend=np.log(c[0]))
    vol20 = pd.Series(lr).rolling(20).std(ddof=1).to_numpy(float) * math.sqrt(252.0)

    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    stories: list[tuple[str, int, int]] = []
    k = 3

    for t in range(n):
        if t >= 2 * k:
            p = t - k
            if h[p] == np.max(h[p - k:p + k + 1]) and h[p] > h[p - 1] and h[p] >= h[p + 1]:
                swing_highs.append((p, float(h[p])))
                if len(swing_highs) > 12:
                    swing_highs.pop(0)
            if l[p] == np.min(l[p - k:p + k + 1]) and l[p] < l[p - 1] and l[p] <= l[p + 1]:
                swing_lows.append((p, float(l[p])))
                if len(swing_lows) > 12:
                    swing_lows.pop(0)

        b_w = 1 if (np.isfinite(sma100[t]) and c[t] >= sma100[t]) else 0
        b_vol = 1 if (np.isfinite(vol20[t]) and vol20[t] <= 0.25) else 0

        if t < 100 or len(swing_highs) < 2 or len(swing_lows) < 2:
            stories.append(("NEUTRAL", b_w, b_vol))
            continue

        sh1_i, sh1 = swing_highs[-1]
        sh2_i, sh2 = swing_highs[-2]
        sl1_i, sl1 = swing_lows[-1]
        sl2_i, sl2 = swing_lows[-2]
        ma10_up = sma10[t] > sma10[t - 2]
        ma20_up = sma20[t] > sma20[t - 2]
        ma20_slope10 = abs(sma20[t] / sma20[t - 10] - 1.0)

        trap_reclaim = (
            (t - sl1_i <= 35)
            and ((l[t] < sl1 * 0.998) or (l[t - 1] < sl1 * 0.998))
            and (c[t] > sl1 * 1.001)
            and (c[t] > o[t])
        )

        inv_hs_bo = inv_hs_rs = False
        head_i, head_p = (sl1_i, sl1) if sl1 <= sl2 else (sl2_i, sl2)
        if (t - head_i) <= 45 and head_p < sma50[head_i] and sh1_i > head_i:
            min_after_sh = float(np.min(l[sh1_i:t + 1]))
            if min_after_sh > head_p * 1.003 and c[t] > head_p * 1.01 and min_after_sh < sh1 * 0.985:
                if c[t] > sh1 * 0.998 or (c[t] >= sma20[t] and ma10_up and ma20_up):
                    inv_hs_bo = True
                else:
                    inv_hs_rs = True

        hs_top = (
            (t - sh2_i) <= 45
            and sh2 > sma50[sh2_i]
            and sh1 < sh2 * 0.997
            and (not ma20_up)
            and c[t] < sma20[t]
            and (c[t] < sl1 * 1.005 or c[t] < sma50[t])
        )

        is_range = False
        box_pos = 0.5
        if np.isfinite(hi30[t]) and np.isfinite(lo30[t]):
            box_w = (hi30[t] - lo30[t]) / max(c[t], 1e-6)
            if ma20_slope10 < 0.012 and 0.025 <= box_w <= 0.12 and lo30[t] <= c[t] <= hi30[t]:
                is_range = True
                box_pos = (c[t] - lo30[t]) / max(hi30[t] - lo30[t], 1e-6)

        if trap_reclaim:
            story = "TRAP_RECLAIM"
        elif inv_hs_bo:
            story = "INV_HS_BO"
        elif hs_top:
            story = "HS_TOP"
        elif inv_hs_rs:
            story = "INV_HS_RS"
        elif c[t] >= sma50[t] and (sh1 >= sh2 * 0.995 or sl1 >= sl2 * 0.995):
            story = "BULL_PULLBACK" if mtf_zone_bits[t] >= 1 else "BULL_TREND"
        elif is_range:
            story = "RANGE_LOW" if box_pos <= 0.40 else "RANGE_HIGH"
        elif c[t] < sma50[t] and (sh1 < sh2 or sl1 < sl2) and not ma20_up:
            story = "BEAR_TREND"
        else:
            story = "NEUTRAL"

        stories.append((story, b_w, b_vol))

    return stories


def compute_pseudo_frvp(df: pd.DataFrame, win: int = 252, n_bins: int = 32) -> pd.DataFrame:
    """Strictly causal Pseudo-FRVP (TPO/Volume Profile) using ONLY bars [t - win .. t - 1]."""
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    n = len(df)

    poc = np.full(n, np.nan)
    vah = np.full(n, np.nan)
    val = np.full(n, np.nan)
    vol_pct = np.full(n, np.nan)
    zone_pos = [""] * n

    for t in range(win, n):
        hi_w = h[t - win:t]
        lo_w = l[t - win:t]
        p_min = float(np.min(lo_w))
        p_max = float(np.max(hi_w))
        if p_max <= p_min * 1.0005:
            continue

        edges = np.linspace(p_min, p_max, n_bins + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        b_lo = edges[:-1][None, :]
        b_hi = edges[1:][None, :]
        ov = np.maximum(0.0, np.minimum(hi_w[:, None], b_hi) - np.maximum(lo_w[:, None], b_lo))
        span = np.maximum(hi_w - lo_w, 1e-6)[:, None]
        frac = ov / span
        rs = frac.sum(axis=1, keepdims=True)
        prof = (frac / np.where(rs > 0, rs, 1.0)).sum(axis=0)
        tot = prof.sum()
        if tot <= 0:
            continue

        poc_i = int(np.argmax(prof))
        poc[t] = mids[poc_i]
        acc = prof[poc_i]
        lo_i = hi_i = poc_i
        target = 0.70 * tot
        while acc < target and (lo_i > 0 or hi_i < n_bins - 1):
            lv = prof[lo_i - 1] if lo_i > 0 else -1.0
            rv = prof[hi_i + 1] if hi_i < n_bins - 1 else -1.0
            if rv >= lv and hi_i < n_bins - 1:
                hi_i += 1
                acc += prof[hi_i]
            elif lo_i > 0:
                lo_i -= 1
                acc += prof[lo_i]
            else:
                break
        val[t] = edges[lo_i]
        vah[t] = edges[hi_i + 1]

        ct = c[t]
        if ct > vah[t]:
            zone_pos[t] = "ABOVE"
        elif ct >= poc[t]:
            zone_pos[t] = "UPPER"
        elif ct >= val[t]:
            zone_pos[t] = "LOWER"
        else:
            zone_pos[t] = "BELOW"

        b_idx = int(np.clip(np.searchsorted(edges, ct) - 1, 0, n_bins - 1))
        vol_pct[t] = 0.0 if (ct < p_min or ct > p_max) else float(np.mean(prof <= prof[b_idx]))

    return pd.DataFrame(dict(poc=poc, vah=vah, val=val, vol_pct=vol_pct, zone_pos=zone_pos))


def extract_pillar3_frvp52(df: pd.DataFrame, p1_states: list[tuple]) -> tuple[list[tuple[str, int, int]], pd.DataFrame]:
    fp = compute_pseudo_frvp(df, win=252, n_bins=32)
    keys: list[tuple[str, int, int]] = []
    for t in range(len(df)):
        b_w = p1_states[t][0]
        b_vol = p1_states[t][4]
        zp = fp["zone_pos"].iat[t]
        vp = fp["vol_pct"].iat[t]
        if not zp or not np.isfinite(vp):
            lbl = "WARMUP"
        else:
            dens = "HVN" if vp >= 0.75 else ("LVN" if vp < 0.25 else "MID")
            lbl = f"{zp}_{dens}"
        keys.append((lbl, b_w, b_vol))
    return keys, fp


def compute_circuit_breaker_count(df: pd.DataFrame, stories: list[tuple]) -> np.ndarray:
    """Optional 5-signal structural collapse count (4/5 triggers emergency flat)."""
    n = len(df)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    lo20_prev = pd.Series(l).rolling(20).min().shift(1).to_numpy(float)
    val60 = compute_pseudo_frvp(df, win=60, n_bins=32)["val"].to_numpy(float)

    zones: list[tuple[int, float, float]] = []
    s3 = np.zeros(n, dtype=int)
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
        s3[t] = broke
        if t >= 3:
            if l[t] > h[t - 2] and (l[t] - h[t - 2]) / c[t] >= 0.002:
                zones.append((t, h[t - 2], l[t]))
            if t >= 8 and c[t - 3] < o[t - 3]:
                imp = max(c[t - 2], c[t - 1], c[t]) / c[t - 3] - 1.0
                if imp >= 0.025 and max(c[t - 2], c[t - 1], c[t]) > np.max(h[t - 8:t - 3]):
                    zones.append((t, l[t - 3], h[t - 3]))

    s1 = np.array([1 if s[0] == "HS_TOP" else 0 for s in stories], dtype=int)
    s2 = np.where(np.isfinite(lo20_prev) & (c < lo20_prev), 1, 0)
    s4 = np.where(np.isfinite(val60) & (c < val60), 1, 0)
    s5 = np.where(np.isfinite(sma50) & (c < sma50), 1, 0)
    return s1 + s2 + s3 + s4 + s5
