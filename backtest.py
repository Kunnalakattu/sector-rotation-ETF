import pandas as pd

def build_weights(
    scores: pd.DataFrame,
    abs_ok: pd.DataFrame,
    regime: pd.Series,
    sectors: list[str],
    benchmark: str,
    top_n: int,
    core_w: float,
    sector_w: float,
    vol: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Builds monthly target weights.
    Core + satellite:
      - if regime OFF: 100% benchmark
      - else: core_w benchmark + sector_w allocated across Top-N sectors
    Volatility-scaled inside the sleeve:
      w_i ∝ 1/vol_i  (fallback to equal-weight if vol missing)
    """
    cols = [benchmark] + list(sectors)
    w = pd.DataFrame(0.0, index=scores.index, columns=cols)

    for t in scores.index:
        # Regime gate
        if t not in regime.index or pd.isna(regime.loc[t]) or not bool(regime.loc[t]):
            w.loc[t, benchmark] = 1.0
            continue

        # Restrict the ranking universe to sectors ONLY (critical bugfix)
        eligible = scores.loc[t].reindex(sectors)

        # Absolute momentum filter (sectors only)
        if t in abs_ok.index:
            eligible = eligible[abs_ok.loc[t].reindex(sectors).fillna(False)]

        eligible = eligible.dropna()
        if eligible.empty:
            w.loc[t, benchmark] = 1.0
            continue

        top = eligible.sort_values(ascending=False).head(top_n).index.tolist()

        # Core weight
        w.loc[t, benchmark] = core_w

        # Satellite allocation
        if vol is not None and (t in vol.index):
            vols = vol.loc[t].reindex(top).replace(0, pd.NA).dropna()
            if len(vols) > 0:
                inv = 1.0 / vols
                inv = inv / inv.sum()
                w.loc[t, inv.index] = sector_w * inv
            else:
                w.loc[t, top] = sector_w / len(top)
        else:
            w.loc[t, top] = sector_w / len(top)

        # Ensure weights sum to 1
        w.loc[t, benchmark] += 1.0 - w.loc[t].sum()

    return w

def run_backtest(prices_m: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """
    Uses next-month returns (shift -1) to avoid lookahead.
    """
    next_rets = prices_m.pct_change(fill_method=None).shift(-1)
    weights = weights.reindex(next_rets.index).fillna(0.0)
    port = (next_rets * weights).sum(axis=1)
    return port.dropna()


