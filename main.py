import os
import pandas as pd

from config import Config
from loaders import load_prices
from signals import (
    to_monthly,
    relative_momentum,
    absolute_momentum_ok,
    regime_ok,
    realized_vol,
)
from backtest import build_weights, run_backtest
from costs import apply_costs
from metrics import cagr, vol, max_dd
from checks import (
    trim_to_complete_history,
    assert_price_panel_ok,
    assert_weights_ok,
    assert_strategy_has_trades,
)

def main():
    cfg = Config()

    tickers = [cfg.benchmark] + list(cfg.sector_tickers)

    prices = load_prices(tickers, cfg.start)
    prices = trim_to_complete_history(prices)

    if cfg.run_sanity_checks:
        assert_price_panel_ok(prices, max_nan_frac=cfg.max_nan_frac)

    prices_m = to_monthly(prices)

    # Signals
    scores_all = relative_momentum(prices_m, cfg.benchmark, *cfg.rel_mom_windows)
    scores = scores_all[list(cfg.sector_tickers)]  # critical: sectors only

    abs_ok_all = absolute_momentum_ok(prices_m, cfg.abs_mom_window)
    abs_ok = abs_ok_all[list(cfg.sector_tickers)]  # sectors only

    regime = regime_ok(prices_m[cfg.benchmark], cfg.regime_ma_months)

    # Volatility (sectors only)
    vol_m = realized_vol(prices_m[list(cfg.sector_tickers)], cfg.vol_lookback)

    # Weights
    weights = build_weights(
        scores=scores,
        abs_ok=abs_ok,
        regime=regime,
        sectors=list(cfg.sector_tickers),
        benchmark=cfg.benchmark,
        top_n=cfg.top_n,
        core_w=cfg.core_weight,
        sector_w=cfg.sector_weight,
        vol=vol_m,
    )

    if cfg.run_sanity_checks:
        assert_weights_ok(weights)
        assert_strategy_has_trades(weights)

    # Strategy returns
    gross = run_backtest(prices_m, weights)
    net = apply_costs(gross, weights.loc[gross.index], cfg.spread_bps)

    # Benchmark returns on same timeline (next-month returns)
    bench = prices_m[cfg.benchmark].pct_change(fill_method=None).shift(-1)
    bench = bench.loc[net.index].dropna()

    # Diagnostics
    turnover = 0.5 * weights.diff().abs().sum(axis=1).loc[net.index].fillna(0.0)
    selected_counts = (weights.drop(columns=[cfg.benchmark]) > 0).sum().sort_values(ascending=False)

    print("Benchmark CAGR:", round(cagr(bench), 4))
    print("Benchmark Vol :", round(vol(bench), 4))
    print("Benchmark MaxDD:", round(max_dd(bench), 4))
    print("CAGR:", round(cagr(net), 4))
    print("Vol :", round(vol(net), 4))
    print("MaxDD:", round(max_dd(net), 4))
    print("Avg monthly turnover:", round(float(turnover.mean()), 4))
    print("\nSector selection frequency:")
    print(selected_counts)

    # Save outputs
    os.makedirs("outputs", exist_ok=True)
    weights.to_csv("outputs/weights.csv")
    pd.DataFrame({"returns": net}).to_csv("outputs/returns.csv")
    pd.DataFrame({"net": net, "bench": bench, "turnover": turnover}).to_csv("outputs/returns_vs_bench.csv")

if __name__ == "__main__":
    main()


