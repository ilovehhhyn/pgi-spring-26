"""Download OHLCV data and macro features, save to data/processed/."""

import os
import pickle
import numpy as np
import pandas as pd
import yfinance as yf

try:
    from fredapi import Fred
    FRED_AVAILABLE = True
except ImportError:
    FRED_AVAILABLE = False

ASSETS = ["SPY", "QQQ", "IEF", "GLD", "EFA", "EEM", "VNQ", "LQD", "SHY", "DBC"]
START = "2009-01-01"  # extra history for warm-up
END = "2024-12-31"

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)


def fetch_prices(assets=ASSETS, start=START, end=END) -> pd.DataFrame:
    raw = yf.download(assets, start=start, end=end, auto_adjust=True,
                      progress=False, multi_level_index=False)
    prices = raw["Close"].dropna(how="all")
    prices = prices.ffill().dropna()
    return prices


def _single_close(ticker: str, start: str, end: str) -> pd.Series:
    """Download a single ticker and return Close as a plain Series."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True,
                     progress=False, multi_level_index=False)
    return df["Close"].squeeze()


def fetch_vix(start=START, end=END) -> pd.Series:
    return _single_close("^VIX", start, end).rename("VIX").ffill()


def fetch_yield_spread_yfinance(start=START, end=END) -> pd.Series:
    """10Y minus 2Y yield spread using yfinance treasury tickers."""
    t10 = _single_close("^TNX", start, end)
    t2 = _single_close("^IRX", start, end)
    spread = (t10 - t2).rename("yield_spread").ffill()
    return spread


def fetch_yield_spread_fred(fred_api_key: str, start=START, end=END) -> pd.Series:
    fred = Fred(api_key=fred_api_key)
    t10 = fred.get_series("GS10", observation_start=start, observation_end=end)
    t2 = fred.get_series("GS2", observation_start=start, observation_end=end)
    spread = (t10 - t2).rename("yield_spread").ffill()
    return spread


def align_and_save(prices: pd.DataFrame, vix: pd.Series, yield_spread: pd.Series):
    combined = prices.join(vix, how="left").join(yield_spread, how="left")
    combined = combined.ffill().dropna(subset=prices.columns.tolist())

    prices_out = combined[prices.columns]
    vix_out = combined["VIX"]
    spread_out = combined["yield_spread"]

    prices_out.to_csv(os.path.join(PROCESSED_DIR, "prices.csv"))
    vix_out.to_csv(os.path.join(PROCESSED_DIR, "vix.csv"))
    spread_out.to_csv(os.path.join(PROCESSED_DIR, "yield_spread.csv"))

    print(f"Saved {len(prices_out)} rows, {len(prices.columns)} assets to {PROCESSED_DIR}")
    return prices_out, vix_out, spread_out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fred_key", type=str, default=None,
                        help="FRED API key for yield spread (falls back to yfinance)")
    args = parser.parse_args()

    print("Fetching asset prices...")
    prices = fetch_prices()

    print("Fetching VIX...")
    vix = fetch_vix()

    if args.fred_key and FRED_AVAILABLE:
        print("Fetching yield spread from FRED...")
        spread = fetch_yield_spread_fred(args.fred_key)
    else:
        print("Fetching yield spread from yfinance (^TNX - ^IRX)...")
        spread = fetch_yield_spread_yfinance()

    align_and_save(prices, vix, spread)
