import pandas as pd
import numpy as np

def trim_to_complete_history(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Drops initial rows until all columns have data (handles ETF inception gaps).
    """
    ok = prices.notna().all(axis=1)
    if not ok.any():
        raise ValueError("No date where all assets have data.")
    start = ok.idxmax()
    return prices.loc[start:]

def assert_price_panel_ok(prices: pd.DataFrame, max_nan_frac: float = 0.05):
    filled = prices.ffill()
    nan_frac = filled.isna().mean().mean()
    if nan_frac > max_nan_frac:
        raise ValueError(f"Too many NaNs even after ffill: {nan_frac:.2%} > {max_nan_frac:.2%}")

def assert_weights_ok(weights: pd.DataFrame):
    if weights.empty:
        raise ValueError("weights is empty")

    if weights.isna().any().any():
        raise ValueError("weights contains NaNs")

    s = weights.sum(axis=1)
    if not np.allclose(s.values, 1.0, atol=1e-4):
        worst = (s - 1.0).abs().sort_values(ascending=False).head(5)
        raise ValueError(f"weights rows do not sum to 1. Worst rows:\n{worst}")

    if (weights < -1e-8).any().any():
        raise ValueError("negative weights found (unexpected for long-only baseline)")

def assert_strategy_has_trades(weights: pd.DataFrame):
    turnover = 0.5 * weights.diff().abs().sum(axis=1).dropna()
    if turnover.mean() < 1e-4:
        raise ValueError("strategy barely trades (avg turnover ~ 0)")

