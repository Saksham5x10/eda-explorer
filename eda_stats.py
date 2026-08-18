"""Pure pandas/numpy/scipy statistics helpers shared across EDA steps."""

import numpy as np
import pandas as pd
from scipy import stats


def require_columns(available: list, need: int, kind: str) -> bool:
    """Shared edge-case guard: True if there are enough usable columns of a given kind."""
    return len(available) >= need


def missing_value_summary(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)
    missing = df.isna().sum()
    pct = (missing / total * 100) if total else missing * 0
    out = pd.DataFrame({"column": df.columns, "missing_count": missing.values, "missing_pct": pct.values})
    return out.sort_values("missing_pct", ascending=False).reset_index(drop=True)


def describe_table(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    return df[columns].describe().T


def skew_kurtosis_table(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    rows = []
    for col in columns:
        series = df[col].dropna()
        if len(series) < 3:
            continue
        rows.append({
            "column": col,
            "skewness": float(stats.skew(series)),
            "kurtosis": float(stats.kurtosis(series)),
        })
    return pd.DataFrame(rows)


def correlation_matrix(df: pd.DataFrame, columns: list, method: str = "pearson") -> pd.DataFrame:
    return df[columns].corr(method=method)


def top_correlations(corr: pd.DataFrame, top_n: int = 1):
    """Returns (strongest_positive, strongest_negative) as (col_a, col_b, r) tuples, excluding the diagonal."""
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iloc[i, j]
            if pd.notna(r):
                pairs.append((cols[i], cols[j], float(r)))
    if not pairs:
        return None, None
    pairs_sorted = sorted(pairs, key=lambda p: p[2])
    strongest_negative = pairs_sorted[0]
    strongest_positive = pairs_sorted[-1]
    return strongest_positive, strongest_negative


def group_aggregate(df: pd.DataFrame, group_col: str, value_col: str, agg: str = "mean") -> pd.DataFrame:
    result = df.groupby(group_col, dropna=True)[value_col].agg(agg).reset_index()
    result.columns = [group_col, value_col]
    return result.sort_values(value_col, ascending=False).reset_index(drop=True)


def iqr_outliers(series: pd.Series):
    clean = series.dropna()
    if len(clean) < 4:
        return {"count": 0, "pct": 0.0, "lower": None, "upper": None}
    q1, q3 = clean.quantile(0.25), clean.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (clean < lower) | (clean > upper)
    count = int(mask.sum())
    pct = count / len(clean) * 100
    return {"count": count, "pct": pct, "lower": float(lower), "upper": float(upper)}


def corr_coefficient(x: pd.Series, y: pd.Series):
    paired = pd.concat([x, y], axis=1).dropna()
    if len(paired) < 3:
        return None
    r = paired.iloc[:, 0].corr(paired.iloc[:, 1])
    return float(r) if pd.notna(r) else None


def strength_label(r: float) -> str:
    a = abs(r)
    if a >= 0.6:
        strength = "strong"
    elif a >= 0.3:
        strength = "moderate"
    else:
        strength = "weak"
    direction = "positive" if r >= 0 else "negative"
    return f"{strength} {direction}"


def skew_label(skew: float) -> str:
    a = abs(skew)
    if a < 0.5:
        return "approximately symmetric"
    elif a < 1:
        return "moderately skewed"
    else:
        return "highly skewed"
