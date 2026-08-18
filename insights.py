"""Deterministic, stats-driven plain-English interpretations for each EDA step."""

import pandas as pd

import eda_stats


def interpret_overview(df: pd.DataFrame, col_types: dict) -> str:
    rows, cols = df.shape
    memory_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
    total_missing_pct = df.isna().sum().sum() / (rows * cols) * 100 if rows and cols else 0
    duplicate_rows = int(df.duplicated().sum())
    return (
        f"This dataset has **{rows:,} rows** and **{cols} columns** (~{memory_mb:.2f} MB in memory). "
        f"Column types: {len(col_types['numeric'])} numeric, {len(col_types['categorical'])} categorical, "
        f"{len(col_types['boolean'])} boolean, {len(col_types['datetime'])} datetime. "
        f"Overall, **{total_missing_pct:.1f}%** of all cells are missing, and there are **{duplicate_rows:,}** "
        f"duplicate rows."
    )


def interpret_missing(missing_df: pd.DataFrame) -> str:
    total_pct = missing_df["missing_pct"].mean()
    offenders = missing_df[missing_df["missing_pct"] > 0].head(3)
    if offenders.empty:
        return "No missing values detected in this dataset — every column is fully populated."
    offender_text = "; ".join(f"**{r.column}** ({r.missing_pct:.1f}%)" for r in offenders.itertuples())
    return (
        f"On average **{total_pct:.1f}%** of values are missing per column. "
        f"The columns with the most missing data are: {offender_text}."
    )


def interpret_categorical_composition(df: pd.DataFrame, col: str) -> str:
    counts = df[col].value_counts(dropna=True)
    nunique = len(counts)
    if nunique <= 1:
        return f"'{col}' has only one distinct value — there is no variation to describe."
    top_value, top_count = counts.index[0], counts.iloc[0]
    share = top_count / counts.sum() * 100
    return (
        f"'{col}' has **{nunique}** distinct categories. The dominant category is **'{top_value}'**, "
        f"accounting for **{share:.1f}%** of all rows."
    )


def interpret_composition_over_category(df: pd.DataFrame, primary: str, sub: str) -> str:
    ct = pd.crosstab(df[primary], df[sub], normalize="index") * 100
    if ct.empty:
        return "Not enough data to compare composition across groups."
    max_share_col = ct.max(axis=1)
    most_dominated_group = max_share_col.idxmax()
    dominant_sub = ct.loc[most_dominated_group].idxmax()
    most_even_group = max_share_col.idxmin()
    return (
        f"Within '{primary}' groups, the composition of '{sub}' varies. Group **'{most_dominated_group}'** is "
        f"most skewed toward a single value ('{dominant_sub}' makes up {max_share_col.max():.1f}% of it), while "
        f"group **'{most_even_group}'** has the most even split across '{sub}' categories."
    )


def interpret_summary_stats(describe_df: pd.DataFrame) -> str:
    cv = (describe_df["std"] / describe_df["mean"].replace(0, pd.NA)).abs()
    cv = cv.dropna()
    if cv.empty:
        return "Summary statistics computed for the selected numeric columns."
    top_col = cv.idxmax()
    return (
        f"Across the selected numeric columns, **'{top_col}'** shows the highest relative variability "
        f"(coefficient of variation = {cv[top_col]:.2f}), meaning its spread is large relative to its mean."
    )


def interpret_histogram(df: pd.DataFrame, col: str) -> str:
    series = df[col].dropna()
    if series.empty:
        return f"No data available for '{col}'."
    mean, median, skew = series.mean(), series.median(), series.skew()
    direction = "right (positively) skewed" if skew > 0.5 else "left (negatively) skewed" if skew < -0.5 else "roughly symmetric"
    return (
        f"'{col}' has a mean of **{mean:.2f}** and a median of **{median:.2f}**. The distribution is "
        f"**{direction}** (skewness = {skew:.2f})."
    )


def interpret_box_violin(df: pd.DataFrame, col: str) -> str:
    outliers = eda_stats.iqr_outliers(df[col])
    if outliers["count"] == 0:
        return f"No outliers detected in '{col}' using the IQR method."
    return (
        f"'{col}' has **{outliers['count']}** outliers ({outliers['pct']:.1f}% of values) outside the IQR bounds "
        f"[{outliers['lower']:.2f}, {outliers['upper']:.2f}]."
    )


def interpret_skew_kurtosis(sk_df: pd.DataFrame) -> str:
    if sk_df.empty:
        return "Not enough data to compute skewness and kurtosis."
    sk_df = sk_df.copy()
    sk_df["abs_skew"] = sk_df["skewness"].abs()
    most_skewed = sk_df.loc[sk_df["abs_skew"].idxmax()]
    most_normal = sk_df.loc[sk_df["abs_skew"].idxmin()]
    text = (
        f"**'{most_skewed['column']}'** is the most skewed column (skewness = {most_skewed['skewness']:.2f}, "
        f"{eda_stats.skew_label(most_skewed['skewness'])}), while **'{most_normal['column']}'** is the most "
        f"symmetric (skewness = {most_normal['skewness']:.2f})."
    )
    if abs(most_skewed["skewness"]) > 1:
        text += f" Consider a log transform for '{most_skewed['column']}' before using models that assume normality."
    return text


def interpret_agg_comparison(agg_df: pd.DataFrame, group_col: str, value_col: str, agg_label: str) -> str:
    if agg_df.empty:
        return "Not enough data to compare groups."
    top, bottom = agg_df.iloc[0], agg_df.iloc[-1]
    ratio = (top[value_col] / bottom[value_col]) if bottom[value_col] not in (0, None) else None
    ratio_text = f" — about **{ratio:.1f}x** higher" if ratio and ratio > 1 else ""
    return (
        f"By {agg_label} of '{value_col}', **'{top[group_col]}'** ranks highest ({top[value_col]:.2f}) and "
        f"**'{bottom[group_col]}'** ranks lowest ({bottom[value_col]:.2f}){ratio_text}."
    )


def interpret_grouped_box(df: pd.DataFrame, value_col: str, group_col: str) -> str:
    medians = df.groupby(group_col, dropna=True)[value_col].median()
    iqrs = df.groupby(group_col, dropna=True)[value_col].apply(lambda s: s.quantile(0.75) - s.quantile(0.25))
    if medians.empty:
        return "Not enough data to compare groups."
    top_median_group = medians.idxmax()
    most_variable_group = iqrs.idxmax()
    return (
        f"**'{top_median_group}'** has the highest median '{value_col}' ({medians[top_median_group]:.2f}). "
        f"**'{most_variable_group}'** shows the widest spread (largest IQR), indicating the most variability "
        f"within that group."
    )


def interpret_multiseries(df: pd.DataFrame, group_col: str, value_cols: list) -> str:
    means = df.groupby(group_col, dropna=True)[value_cols].mean()
    cv = (means.std() / means.mean().replace(0, pd.NA)).abs().dropna()
    if cv.empty:
        return "Comparison computed across the selected variables and groups."
    most_variable = cv.idxmax()
    most_stable = cv.idxmin()
    return (
        f"Across '{group_col}' groups, **'{most_variable}'** varies the most (highest cross-group variability), "
        f"while **'{most_stable}'** stays the most stable."
    )


def interpret_ranking(rank_df: pd.DataFrame, group_col: str, value_col: str, top_n: int) -> str:
    if rank_df.empty:
        return "Not enough data to build a ranking."
    top_n_df = rank_df.head(top_n)
    leader, runner_up = rank_df.iloc[0], rank_df.iloc[1] if len(rank_df) > 1 else rank_df.iloc[0]
    total = rank_df[value_col].sum()
    top_n_share = top_n_df[value_col].sum() / total * 100 if total else 0
    gap = leader[value_col] - runner_up[value_col]
    return (
        f"**'{leader[group_col]}'** leads with {leader[value_col]:.2f}, ahead of the runner-up by {gap:.2f}. "
        f"The top {top_n} groups together account for **{top_n_share:.1f}%** of the total."
    )


def interpret_correlation(corr: pd.DataFrame) -> str:
    positive, negative = eda_stats.top_correlations(corr)
    if positive is None:
        return "Not enough numeric columns to compute correlations."
    pos_text = f"**'{positive[0]}'** and **'{positive[1]}'** (r={positive[2]:.2f}, {eda_stats.strength_label(positive[2])})"
    neg_text = f"**'{negative[0]}'** and **'{negative[1]}'** (r={negative[2]:.2f}, {eda_stats.strength_label(negative[2])})"
    if positive == negative:
        return f"The strongest relationship is between {pos_text}."
    return f"The strongest positive relationship is between {pos_text}. The strongest negative is between {neg_text}."


def interpret_scatter(df: pd.DataFrame, x: str, y: str) -> str:
    r = eda_stats.corr_coefficient(df[x], df[y])
    if r is None:
        return f"Not enough paired data to assess the relationship between '{x}' and '{y}'."
    direction = "increases" if r > 0 else "decreases"
    return (
        f"'{x}' and '{y}' have a **{eda_stats.strength_label(r)}** relationship (r={r:.2f}). As '{x}' increases, "
        f"'{y}' tends to {direction}."
    )


def interpret_bubble(df: pd.DataFrame, x: str, y: str, size: str, color: str = None) -> str:
    r = eda_stats.corr_coefficient(df[x], df[y])
    base = f"'{x}' and '{y}' show a **{eda_stats.strength_label(r)}** relationship (r={r:.2f})." if r is not None else \
        f"Not enough data to assess the '{x}'-'{y}' relationship."
    if color and color in df.columns:
        avg_size = df.groupby(color, dropna=True)[size].mean()
        if not avg_size.empty:
            top_group = avg_size.idxmax()
            base += f" On average, **'{top_group}'** has the largest '{size}' values among '{color}' groups."
    return base
