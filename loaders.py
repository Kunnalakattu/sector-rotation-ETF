import pandas as pd
import yfinance as yf

def load_prices(tickers, start):
    """
    Download Adjusted Close from Yahoo and return daily price DataFrame.
    Drops tickers that return no data.
    """
    df = yf.download(
        tickers=tickers,
        start=start,
        auto_adjust=True,
        progress=False,
        threads=True,
    )["Close"]

    if isinstance(df, pd.Series):
        df = df.to_frame()

    df = df.dropna(how="all")

    bad = [c for c in df.columns if df[c].isna().all()]
    if bad:
        print(f"[WARN] Dropping tickers with no data: {bad}")
        df = df.drop(columns=bad)

    return df.ffill()

