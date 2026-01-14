import numpy as np
import pandas as pd

def to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    # Month-end (pandas 'M' deprecated -> 'ME')
    return df.resample("ME").last()

def relative_momentum(prices_m: pd.DataFrame, benchmark: str, w1: int, w2: int) -> pd.DataFrame:
    """
    0.5*(6M rel strength) + 0.5*(12M rel strength),
    computed on ratios vs benchmark.
    """
    rs = prices_m.div(prices_m[benchmark], axis=0)
    return (
        0.5 * rs.pct_change(w1, fill_method=None)
        + 0.5 * rs.pct_change(w2, fill_method=None)
    )

def absolute_momentum_ok(prices_m: pd.DataFrame, window: int) -> pd.DataFrame:
    return prices_m.pct_change(window, fill_method=None) > 0

def regime_ok(benchmark_price_m: pd.Series, ma_window: int) -> pd.Series:
    ma = benchmark_price_m.rolling(ma_window).mean()
    return benchmark_price_m > ma

def realized_vol(prices_m: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """
    Annualized realized vol from monthly returns.
    """
    r = prices_m.pct_change(fill_method=None)
    return r.rolling(lookback).std() * np.sqrt(12)

