"""Data loading: seaborn sample datasets, a synthetic generator, and file uploads."""

import io

import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

SEABORN_DATASETS = [
    "tips", "titanic", "iris", "penguins", "diamonds",
    "mpg", "flights", "planets", "car_crashes",
]

MAX_UPLOAD_ROWS_WARNING = 200_000


@st.cache_data(show_spinner="Loading sample dataset...")
def load_seaborn_dataset(name: str) -> pd.DataFrame:
    df = sns.load_dataset(name)
    return df


@st.cache_data(show_spinner="Generating synthetic dataset...")
def generate_synthetic_dataset(
    n_rows: int = 500,
    missing_pct: float = 0.10,
    outlier_pct: float = 0.03,
    skew_strength: float = 0.8,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rows

    normal_metric = rng.normal(50, 10, n)
    right_skewed_metric = rng.lognormal(mean=0, sigma=skew_strength, size=n)

    with_outliers_metric = rng.normal(100, 15, n)
    n_outliers = int(n * outlier_pct)
    if n_outliers > 0:
        outlier_idx = rng.choice(n, size=n_outliers, replace=False)
        with_outliers_metric[outlier_idx] *= rng.uniform(5, 8, n_outliers)

    integer_count = rng.poisson(5, n)

    category_low_card = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    category_high_card = rng.choice([f"group_{i}" for i in range(20)], size=n)

    boolean_flag = rng.choice([True, False], size=n, p=[0.7, 0.3])

    date_col = pd.date_range(start="2023-01-01", periods=n, freq="D")

    correlated_x = rng.normal(0, 1, n)
    correlated_y = 3 * correlated_x + rng.normal(0, 0.5, n)

    df = pd.DataFrame({
        "id": np.arange(n),
        "normal_metric": normal_metric,
        "right_skewed_metric": right_skewed_metric,
        "with_outliers_metric": with_outliers_metric,
        "integer_count": integer_count,
        "category_low_card": category_low_card,
        "category_high_card": category_high_card,
        "boolean_flag": boolean_flag,
        "date_col": date_col,
        "correlated_x": correlated_x,
        "correlated_y": correlated_y,
    })
    # Widen int/bool columns so NaN can be injected below without a dtype error.
    df["integer_count"] = df["integer_count"].astype(float)
    df["boolean_flag"] = df["boolean_flag"].astype(object)

    for col in df.columns:
        if col == "id":
            continue
        rate = missing_pct * rng.uniform(0.5, 1.5)
        rate = min(max(rate, 0.0), 0.9)
        if rate <= 0:
            continue
        mask = rng.random(n) < rate
        df.loc[mask, col] = np.nan

    return df


@st.cache_data(show_spinner="Loading file...")
def load_uploaded_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    buffer = io.BytesIO(file_bytes)
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(buffer)
    else:
        df = pd.read_csv(buffer)
    return df


def get_column_types(df: pd.DataFrame) -> dict:
    numeric = list(df.select_dtypes(include=np.number).columns)
    categorical = list(df.select_dtypes(include=["object", "category"]).columns)
    boolean = list(df.select_dtypes(include=["bool"]).columns)
    datetime = list(df.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns)

    usable_categorical = [c for c in categorical + boolean if df[c].nunique(dropna=True) > 1]
    usable_numeric = [c for c in numeric if df[c].nunique(dropna=True) > 1]

    return {
        "numeric": numeric,
        "categorical": categorical,
        "boolean": boolean,
        "datetime": datetime,
        "usable_numeric": usable_numeric,
        "usable_categorical": usable_categorical,
    }


def pick_default_categorical(df: pd.DataFrame, col_types: dict, min_unique: int = 2, max_unique: int = 50):
    candidates = []
    for col in col_types["usable_categorical"]:
        nunique = df[col].nunique(dropna=True)
        if min_unique <= nunique <= max_unique:
            candidates.append((col, nunique))
    if candidates:
        candidates.sort(key=lambda c: c[1])
        return candidates[0][0]
    if col_types["usable_categorical"]:
        return col_types["usable_categorical"][0]
    # Fall back to a low-cardinality numeric column treated as pseudo-categorical.
    for col in col_types["usable_numeric"]:
        if df[col].nunique(dropna=True) <= 15:
            return col
    return None


def pick_default_numeric(df: pd.DataFrame, col_types: dict, exclude: list = None):
    exclude = exclude or []
    for col in col_types["usable_numeric"]:
        if col not in exclude:
            return col
    return None
