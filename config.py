from dataclasses import dataclass
from typing import List

@dataclass(frozen=True)
class Config:
    # UCITS sector ETFs (Yahoo symbols; keep only ones that download reliably)
    sector_tickers: List[str] = (
        "IUIT.L",  # Tech
        "IUFS.L",  # Financials
        "IUCD.L",  # Consumer Discretionary
        "IUES.L",  # Energy
        "IUHC.L",  # Healthcare
    )

    benchmark: str = "VWRP.L"
    start: str = "2012-01-01"

    # Signals
    rel_mom_windows: tuple[int, int] = (6, 12)  # months
    abs_mom_window: int = 12                    # months
    regime_ma_months: int = 10                  # months

    # Portfolio
    top_n: int = 3
    core_weight: float = 0.70
    sector_weight: float = 0.30

    # Volatility scaling (inside sector sleeve)
    vol_lookback: int = 6

    # Costs
    spread_bps: float = 5.0

    # Checks
    run_sanity_checks: bool = True
    max_nan_frac: float = 0.05
