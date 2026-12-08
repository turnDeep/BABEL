"""NQ=F daily OHLC data loader (local CSV + optional yfinance refresh)."""
from __future__ import annotations

import pathlib
import pandas as pd

DEFAULT_CSV = pathlib.Path(__file__).resolve().parent.parent / "data" / "NQ_F.csv"


def load_nq_data(csv_path: pathlib.Path | str = DEFAULT_CSV, refresh: bool = False) -> pd.DataFrame:
    """Load NQ=F daily OHLC data (strictly date, open, high, low, close).

    If refresh=True, fetches the latest bars from Yahoo Finance (`NQ=F`) and merges
    into the local CSV cache.
    """
    path = pathlib.Path(csv_path)
    df = pd.DataFrame(columns=["date", "open", "high", "low", "close"])
    if path.exists():
        df = pd.read_csv(path)
        df.columns = [c.lower() for c in df.columns]
        df = df[["date", "open", "high", "low", "close"]].copy()

    if refresh or df.empty:
        import yfinance as yf  # optional dependency for live updates
        hist = yf.download("NQ=F", start="2000-09-01", progress=False, auto_adjust=False)
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = [c[0].lower() for c in hist.columns]
        else:
            hist.columns = [c.lower() for c in hist.columns]
        hist = hist.reset_index()
        date_col = "Date" if "Date" in hist.columns else "date"
        fresh = pd.DataFrame({
            "date": pd.to_datetime(hist[date_col]).dt.strftime("%Y-%m-%d"),
            "open": hist["open"].astype(float),
            "high": hist["high"].astype(float),
            "low": hist["low"].astype(float),
            "close": hist["close"].astype(float),
        }).dropna()
        if not df.empty:
            df = pd.concat([df, fresh], ignore_index=True)
            df = df.drop_duplicates(subset=["date"], keep="last")
        else:
            df = fresh
        df = df.sort_values("date").reset_index(drop=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    df = df.dropna(subset=["open", "high", "low", "close"]).sort_values("date").reset_index(drop=True)
    return df
