"""One function per EDA step, each returning a Plotly Figure."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats as scipy_stats

SAMPLE_THRESHOLD = 5000


def _sample_for_plotting(df: pd.DataFrame, n: int = SAMPLE_THRESHOLD) -> pd.DataFrame:
    if len(df) > n:
        return df.sample(n, random_state=42)
    return df


# ---- Composition ----

def plot_dtype_breakdown(col_types: dict) -> go.Figure:
    labels = ["Numeric", "Categorical", "Boolean", "Datetime"]
    values = [
        len(col_types["numeric"]),
        len(col_types["categorical"]),
        len(col_types["boolean"]),
        len(col_types["datetime"]),
    ]
    labels_nonzero = [l for l, v in zip(labels, values) if v > 0]
    values_nonzero = [v for v in values if v > 0]
    fig = px.pie(names=labels_nonzero, values=values_nonzero, hole=0.4, title="Column Type Breakdown")
    return fig


def plot_missing_values(missing_df: pd.DataFrame) -> go.Figure:
    plot_df = missing_df[missing_df["missing_pct"] > 0].sort_values("missing_pct")
    fig = px.bar(
        plot_df, x="missing_pct", y="column", orientation="h",
        labels={"missing_pct": "% Missing", "column": "Column"},
        title="Missing Values by Column",
    )
    return fig


def plot_categorical_composition(df: pd.DataFrame, col: str) -> go.Figure:
    counts = df[col].value_counts(dropna=True)
    nunique = len(counts)
    if nunique > 10:
        top = counts.head(10)
        other_sum = counts.iloc[10:].sum()
        if other_sum > 0:
            top = pd.concat([top, pd.Series({"Other": other_sum})])
        fig = px.treemap(names=top.index.astype(str), parents=[""] * len(top), values=top.values,
                          title=f"Composition of '{col}' (top 10 + Other)")
    else:
        fig = px.pie(names=counts.index.astype(str), values=counts.values, hole=0.45,
                     title=f"Composition of '{col}'")
    return fig


def plot_composition_over_category(df: pd.DataFrame, primary: str, sub: str) -> go.Figure:
    fig = px.histogram(
        df, x=primary, color=sub, barnorm="percent", barmode="stack",
        title=f"'{sub}' Composition within Each '{primary}'",
        labels={"y": "% of group"},
    )
    fig.update_yaxes(title="% of group")
    return fig


# ---- Distribution ----

def plot_summary_table(describe_df: pd.DataFrame) -> go.Figure:
    display_df = describe_df.round(3).reset_index().rename(columns={"index": "column"})
    fig = go.Figure(data=[go.Table(
        header=dict(values=list(display_df.columns), fill_color="#2c3e50", font=dict(color="white"), align="left"),
        cells=dict(values=[display_df[c] for c in display_df.columns], align="left"),
    )])
    fig.update_layout(title="Numerical Summary Statistics")
    return fig


def plot_histogram_kde(df: pd.DataFrame, col: str, bins: int = 30, show_kde: bool = True) -> go.Figure:
    series = df[col].dropna()
    fig = px.histogram(series, x=col, nbins=bins, histnorm="probability density", title=f"Distribution of '{col}'")
    if show_kde and len(series) > 1 and series.std() > 0:
        kde = scipy_stats.gaussian_kde(series)
        x_range = np.linspace(series.min(), series.max(), 200)
        fig.add_trace(go.Scatter(x=x_range, y=kde(x_range), mode="lines", name="KDE", line=dict(color="firebrick")))
    return fig


def plot_box_violin(df: pd.DataFrame, col: str, kind: str = "box", group_col: str = None) -> go.Figure:
    if kind == "violin":
        fig = px.violin(df, y=col, x=group_col, points="outliers", box=True, title=f"Violin Plot of '{col}'")
    else:
        fig = px.box(df, y=col, x=group_col, points="outliers", title=f"Box Plot of '{col}'")
    return fig


def plot_skew_kurtosis(sk_df: pd.DataFrame) -> go.Figure:
    melted = sk_df.melt(id_vars="column", value_vars=["skewness", "kurtosis"], var_name="metric", value_name="value")
    fig = px.bar(melted, x="column", y="value", color="metric", barmode="group",
                 title="Skewness & Kurtosis by Column")
    return fig


# ---- Comparison ----

def plot_agg_bar(agg_df: pd.DataFrame, group_col: str, value_col: str, agg_label: str) -> go.Figure:
    fig = px.bar(agg_df, x=group_col, y=value_col, color=group_col,
                 title=f"{agg_label.title()} of '{value_col}' by '{group_col}'")
    return fig


def plot_grouped_box(df: pd.DataFrame, value_col: str, group_col: str, kind: str = "box") -> go.Figure:
    if kind == "violin":
        fig = px.violin(df, x=group_col, y=value_col, color=group_col, points="outliers", box=True,
                         title=f"'{value_col}' by '{group_col}' (Violin)")
    else:
        fig = px.box(df, x=group_col, y=value_col, color=group_col, points="outliers",
                     title=f"'{value_col}' by '{group_col}' (Box)")
    return fig


def plot_multiseries(df: pd.DataFrame, group_col: str, value_cols: list, chart_type: str = "bar") -> go.Figure:
    means = df.groupby(group_col, dropna=True)[value_cols].mean().reset_index()
    if chart_type == "radar":
        normalized = means.copy()
        for c in value_cols:
            col_min, col_max = means[c].min(), means[c].max()
            span = col_max - col_min
            normalized[c] = (means[c] - col_min) / span if span > 0 else 0.5
        fig = go.Figure()
        for _, row in normalized.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=[row[c] for c in value_cols] + [row[value_cols[0]]],
                theta=value_cols + [value_cols[0]],
                fill="toself", name=str(row[group_col]),
            ))
        fig.update_layout(title=f"Normalized Comparison Across '{group_col}'", polar=dict(radialaxis=dict(visible=True)))
    else:
        melted = means.melt(id_vars=group_col, value_vars=value_cols, var_name="variable", value_name="mean")
        fig = px.bar(melted, x=group_col, y="mean", color="variable", barmode="group",
                     title=f"Mean of Selected Variables by '{group_col}'")
    return fig


def plot_ranking(rank_df: pd.DataFrame, group_col: str, value_col: str, agg_label: str, top_n: int) -> go.Figure:
    plot_df = rank_df.head(top_n).sort_values(value_col)
    fig = px.bar(plot_df, x=value_col, y=group_col, orientation="h",
                 title=f"Top {top_n} '{group_col}' by {agg_label} of '{value_col}'")
    return fig


# ---- Relationship ----

def plot_corr_heatmap(corr: pd.DataFrame, method: str) -> go.Figure:
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     title=f"Correlation Heatmap ({method.title()})")
    return fig


def plot_scatter_trend(df: pd.DataFrame, x: str, y: str, color: str = None, show_trend: bool = True) -> go.Figure:
    plot_df = _sample_for_plotting(df)
    fig = px.scatter(plot_df, x=x, y=y, color=color, title=f"'{y}' vs '{x}'", opacity=0.7)
    if show_trend:
        paired = df[[x, y]].dropna()
        if len(paired) >= 2 and paired[x].std() > 0:
            slope, intercept = np.polyfit(paired[x], paired[y], 1)
            x_range = np.linspace(paired[x].min(), paired[x].max(), 100)
            fig.add_trace(go.Scatter(x=x_range, y=slope * x_range + intercept, mode="lines",
                                      name="Trendline", line=dict(color="black", dash="dash")))
    return fig


def plot_scatter_matrix(df: pd.DataFrame, columns: list, color: str = None) -> go.Figure:
    plot_df = _sample_for_plotting(df)
    fig = px.scatter_matrix(plot_df, dimensions=columns, color=color, title="Scatter Matrix")
    return fig


def plot_bubble(df: pd.DataFrame, x: str, y: str, size: str, color: str = None) -> go.Figure:
    plot_df = _sample_for_plotting(df)
    plot_df = plot_df.dropna(subset=[x, y, size])
    size_vals = plot_df[size]
    if (size_vals < 0).any():
        size_vals = size_vals - size_vals.min()
    fig = px.scatter(plot_df, x=x, y=y, size=size_vals, color=color, size_max=40,
                      title=f"Bubble Chart: '{x}' vs '{y}' (size='{size}')", opacity=0.7)
    return fig
