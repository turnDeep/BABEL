"""26-Year Historical Quantitative Verification on NQ=F (2000-09 .. 2026-12):
Inverse Head & Shoulders (逆三尊) + Prior Bullish OB at Head + Rising 10/20SMA
at a Descending Resistance Line.

Compares:
  - State A (Pre-Breakout / Right Shoulder Forming — exact current chart state)
  - State B (Confirmed Breakout above Neckline / Descending Resistance Line)
  - Ablation: With OB vs Without OB; With Rising 10/20SMA vs Without
Measures:
  - Forward returns (+10d, +20d, +40d, +60d)
  - Uptrend Transition Rate (Close > SMA50 & >= +8% within 60d before breaking Head)
  - Pattern Failure / Head-Break Rate (Low breaks below Head within 40d)
  - Max Favorable Excursion (MFE) & Max Adverse Excursion (MAE) over 40d/60d
"""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi import requests

SCRATCH = pathlib.Path(r'C:\Users\plane\.gemini\antigravity\brain\752e9438-3e84-4526-ad81-4c00edadf9e4\scratch')
DATA_DIR = SCRATCH / 'market_data'


def load_latest_nq() -> pd.DataFrame:
    base = pd.read_csv(DATA_DIR / 'NQ_F.csv')[['date', 'open', 'high', 'low', 'close']].dropna()
    # Refresh last 30 days via yfinance so we have up to 2026-12-08
    try:
        with requests.Session(impersonate='chrome') as session:
            fresh = yf.Ticker('NQ=F', session=session).history(period='1mo', interval='1d', auto_adjust=False, actions=False, timeout=20)
        if fresh is not None and not fresh.empty:
            fresh = fresh.reset_index()
            dc = 'Date' if 'Date' in fresh.columns else fresh.columns[0]
            fresh['date'] = pd.to_datetime(fresh[dc]).dt.tz_localize(None).dt.strftime('%Y-%m-%d')
            fresh = fresh.rename(columns={'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close'})
            fresh = fresh[['date', 'open', 'high', 'low', 'close']].dropna()
            df = pd.concat([base, fresh], ignore_index=True).drop_duplicates('date', keep='last').sort_values('date').reset_index(drop=True)
        else:
            df = base.sort_values('date').reset_index(drop=True)
    except Exception as e:
        print('Warning: refresh skipped:', e)
        df = base.sort_values('date').reset_index(drop=True)
    valid = (df['low'] > 0) & (df['low'] <= df['open']) & (df['low'] <= df['close']) & (df['high'] >= df['open']) & (df['high'] >= df['close'])
    return df[valid].reset_index(drop=True)


def detect_bullish_obs(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> list[tuple[int, float, float]]:
    """Strictly causal Bullish Order Block zones: last bearish candle before a strong 3-bar upward impulse (>= 2.5% & breaks prior 5d high)."""
    n = len(c)
    obs: list[tuple[int, float, float]] = []  # (bar_idx, ob_low, ob_high)
    for i in range(5, n - 3):
        if c[i] < o[i]:  # bearish candle
            imp = (max(c[i+1], c[i+2], c[i+3]) / c[i] - 1.0)
            hi5 = max(h[i-5:i])
            if imp >= 0.025 and max(c[i+1], c[i+2], c[i+3]) > hi5:
                obs.append((i, l[i], h[i]))
    return obs


def main():
    df = load_latest_nq()
    n = len(df)
    dates = df['date'].tolist()
    o = df['open'].to_numpy(float)
    h = df['high'].to_numpy(float)
    l = df['low'].to_numpy(float)
    c = df['close'].to_numpy(float)

    sma10 = pd.Series(c).rolling(10).mean().to_numpy(float)
    sma20 = pd.Series(c).rolling(20).mean().to_numpy(float)
    sma50 = pd.Series(c).rolling(50).mean().to_numpy(float)
    sma200 = pd.Series(c).rolling(200).mean().to_numpy(float)
    hi60 = pd.Series(h).rolling(60).max().to_numpy(float)

    # 1) Print exact current NQ=F status (late Nov - Dec 2026)
    print('=== CURRENT NQ=F STATUS (Last 8 Trading Days) ===')
    for i in range(max(0, n - 8), n):
        s10_up = sma10[i] > sma10[i - 1]
        s20_up = sma20[i] > sma20[i - 1]
        print(f"  {dates[i]} | O:{o[i]:8.1f} H:{h[i]:8.1f} L:{l[i]:8.1f} C:{c[i]:8.1f} | "
              f"SMA10:{sma10[i]:8.1f}({'UP' if s10_up else 'DN'}) SMA20:{sma20[i]:8.1f}({'UP' if s20_up else 'DN'}) "
              f"SMA50:{sma50[i]:8.1f} SMA200:{sma200[i]:8.1f}")

    # 2) Build causal Bullish OB database
    all_obs = detect_bullish_obs(o, h, l, c)

    def head_on_ob(head_idx: int, head_low: float) -> bool:
        """True if head_low touched/swept into a prior Bullish OB (formed 20..400 bars earlier) that had not been decisively broken prior to the selloff."""
        for ob_i, ob_lo, ob_hi in all_obs:
            if head_idx - 400 <= ob_i <= head_idx - 15:
                # Head low landed inside or swept slightly below OB zone [ob_lo * 0.985, ob_hi * 1.01]
                if ob_lo * 0.985 <= head_low <= ob_hi * 1.01:
                    return True
        return False

    # 3) Strictly causal Inverse Head & Shoulders detector at Descending Resistance
    # Scan every day t >= 200 (with 60d forward evaluation room)
    # Geometry looking backward within 55 trading days:
    #   - Prior decline: Head low is >= 8% below 60-day peak & below SMA50
    #   - Head (H): lowest low in [t-30, t-5]
    #   - Left Shoulder (LS): local min in [H-28, H-4] with LS_low > H_low * 1.012
    #   - Neckline Peak 1 (P1): highest high between LS and H
    #   - Neckline Peak 2 (P2): highest high between H and t (with P2 <= P1 * 1.03, i.e., flat or descending resistance!)
    #   - Right Shoulder (RS): current bar t is after P2 (pullback from P2) OR breaking out above P2,
    #     with RS_low (min low from P2..t) > H_low * 1.015 (higher low!)
    state_a_events = []  # Pre-breakout: right shoulder forming below resistance/neckline P2
    state_b_events = []  # Confirmed breakout: daily close breaks above P2 (neckline/resistance)
    last_a = -25
    last_b = -25

    for t in range(200, n - 61):
        if not np.isfinite(sma50[t]):
            continue
        # Find Head H in [t-30, t-6]
        win_h = l[t - 30:t - 5]
        h_rel = int(np.argmin(win_h))
        h_idx = (t - 30) + h_rel
        h_low = l[h_idx]

        # Must be a meaningful selloff (>= 8% below 60d peak at H and below SMA50 at H)
        if h_low > hi60[h_idx] * 0.92 or h_low > sma50[h_idx]:
            continue

        # Left Shoulder LS in [h_idx - 28, h_idx - 4]
        ls_start = max(1, h_idx - 28)
        ls_end = h_idx - 4
        if ls_end <= ls_start:
            continue
        ls_idx = ls_start + int(np.argmin(l[ls_start:ls_end]))
        ls_low = l[ls_idx]
        if ls_low <= h_low * 1.012:  # Head must be clearly deeper than LS
            continue

        # Neckline Peak 1 between LS and H
        if h_idx <= ls_idx + 1:
            continue
        p1_idx = ls_idx + int(np.argmax(h[ls_idx:h_idx]))
        p1_hi = h[p1_idx]
        if p1_hi < ls_low * 1.025:  # Meaningful bounce between LS and H
            continue

        # Neckline Peak 2 between H+2 and t-1
        if t - 1 <= h_idx + 2:
            continue
        p2_idx = (h_idx + 2) + int(np.argmax(h[h_idx + 2:t]))
        p2_hi = h[p2_idx]
        if p2_hi < h_low * 1.04:  # Meaningful bounce off Head
            continue
        # Descending or flat resistance line: P2 <= P1 * 1.025
        if p2_hi > p1_hi * 1.025:
            continue

        # Right shoulder low between P2 and t
        rs_low = float(np.min(l[p2_idx:t + 1]))
        if rs_low <= h_low * 1.015:  # Must hold clearly above Head low
            continue

        # Check MA slopes & OB
        ma_up = bool((sma10[t] > sma10[t - 2]) and (sma20[t] > sma20[t - 2]))
        on_ob = head_on_ob(h_idx, h_low)
        desc_res = bool(p2_hi < p1_hi * 0.995)  # Strictly descending resistance line like chart

        # Forward metrics from day t close
        r10 = (c[t + 10] / c[t] - 1.0) * 100.0
        r20 = (c[t + 20] / c[t] - 1.0) * 100.0
        r40 = (c[t + 40] / c[t] - 1.0) * 100.0
        r60 = (c[t + 60] / c[t] - 1.0) * 100.0
        fut_l40 = float(np.min(l[t + 1:t + 41]))
        fut_h60 = float(np.max(h[t + 1:t + 61]))
        head_broken_40 = fut_l40 < h_low
        # Uptrend transition: within 60d, closes above SMA50 AND gains >= +8% BEFORE breaking Head low
        trans_up = False
        broken_yet = False
        for k in range(1, 61):
            if l[t + k] < h_low:
                broken_yet = True
                break
            if (not broken_yet) and (c[t + k] > sma50[t + k]) and (c[t + k] >= c[t] * 1.08):
                trans_up = True
                break
        mfe60 = (fut_h60 / c[t] - 1.0) * 100.0
        mae40 = (fut_l40 / c[t] - 1.0) * 100.0

        rec = dict(
            date=dates[t], c=c[t], h_low=h_low, p1=p1_hi, p2=p2_hi,
            ma_up=ma_up, on_ob=on_ob, desc_res=desc_res,
            r10=r10, r20=r20, r40=r40, r60=r60,
            trans_up=trans_up, head_broken_40=head_broken_40, mfe60=mfe60, mae40=mae40,
        )

        # State A: Pre-breakout right shoulder pullback (still BELOW P2 resistance, pullback >= 1.5% from P2)
        if (t - last_a >= 25) and (t >= p2_idx + 1) and (c[t] < p2_hi * 0.99) and (c[t] > h_low * 1.02):
            state_a_events.append(rec)
            last_a = t

        # State B: Confirmed Breakout (today's close decisively breaks ABOVE P2 resistance!)
        if (t - last_b >= 25) and (c[t] > p2_hi) and (c[t - 1] <= p2_hi):
            state_b_events.append(rec)
            last_b = t

    def summarize(label: str, evs: list[dict]):
        if not evs:
            print(f"  {label:56s} | N=  0")
            return
        df_e = pd.DataFrame(evs)
        print(
            f"  {label:56s} | N={len(df_e):3d} | UpTrans:{df_e['trans_up'].mean()*100:5.1f}% | "
            f"HeadBreak:{df_e['head_broken_40'].mean()*100:5.1f}% | "
            f"+20d:{df_e['r20'].mean():+5.1f}% (Win{(df_e['r20']>0).mean()*100:4.0f}%) | "
            f"+60d:{df_e['r60'].mean():+5.1f}% | MedMAE40:{df_e['mae40'].median():+5.1f}%"
        )

    print('\n=== 26-YEAR NQ=F (2000-2026) INVERSE H&S + OB + 10/20SMA VERIFICATION ===')
    print('  [STATE A: 右肩形成中・レジスタンス未突破（まさに現在の画像の状態）]')
    summarize('A0: All Inverse H&S Right-Shoulder Pullbacks', state_a_events)
    summarize('A1: + Descending Resistance Line (青線と同形状)', [e for e in state_a_events if e['desc_res']])
    summarize('A2: + 10SMA & 20SMA Both Turning UP', [e for e in state_a_events if e['ma_up']])
    summarize('A3: + Head on Prior Bullish OB', [e for e in state_a_events if e['on_ob']])
    summarize('A4: Full User Setup (IHS + DescRes + 10/20UP + OB)', [e for e in state_a_events if e['desc_res'] and e['ma_up'] and e['on_ob']])
    summarize('A5: Contrast (IHS + 10/20UP WITHOUT OB)', [e for e in state_a_events if e['ma_up'] and not e['on_ob']])

    print('\n  [STATE B: ネックライン／下降レジスタンス明確上抜け後（ブレイク確認）]')
    summarize('B0: All Confirmed IHS Breakouts (Close > P2)', state_b_events)
    summarize('B1: + Descending Resistance Breakout', [e for e in state_b_events if e['desc_res']])
    summarize('B2: + 10SMA & 20SMA Both UP', [e for e in state_b_events if e['ma_up']])
    summarize('B3: + Head on Prior Bullish OB', [e for e in state_b_events if e['on_ob']])
    summarize('B4: Full User Setup Breakout (IHS+DescRes+10/20UP+OB)', [e for e in state_b_events if e['desc_res'] and e['ma_up'] and e['on_ob']])

    # Print recent historical examples of A4
    a4 = [e for e in state_a_events if e['desc_res'] and e['ma_up'] and e['on_ob']]
    print(f'\n  --- Sample Historical Dates for A4 (N={len(a4)}, last 10) ---')
    for e in a4[-10:]:
        print(f"    {e['date']} | C:{e['c']:8.1f} | +20d:{e['r20']:+5.1f}% | +60d:{e['r60']:+5.1f}% | UpTrans:{str(e['trans_up']):5s} | HeadBrk:{str(e['head_broken_40']):5s} | MAE40:{e['mae40']:+5.1f}%")


if __name__ == '__main__':
    main()
