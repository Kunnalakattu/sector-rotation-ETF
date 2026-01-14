import numpy as np
import pandas as pd

def cagr(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) == 0:
        return float("nan")
    return float((1.0 + r).prod() ** (12.0 / len(r)) - 1.0)

def vol(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.std() * np.sqrt(12.0))

def max_dd(r: pd.Series) -> float:
    r = r.dropna()
    if len(r) == 0:
        return float("nan")
    curve = (1.0 + r).cumprod()
    dd = curve / curve.cummax() - 1.0
    return float(dd.min())

