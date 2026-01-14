import pandas as pd

def apply_costs(returns: pd.Series, weights: pd.DataFrame, spread_bps: float) -> pd.Series:
    """
    Cost model:
      turnover_t = 0.5 * sum(|w_t - w_{t-1}|)
      cost_t = turnover_t * spread_bps / 10000
    """
    w = weights.loc[returns.index]
    turnover = 0.5 * w.diff().abs().sum(axis=1).fillna(0.0)
    cost = turnover * (spread_bps / 10_000.0)
    return returns - cost

