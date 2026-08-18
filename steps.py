"""Registry of the 15 EDA steps: each has an id, title, dimension, and render function."""

import pandas as pd
import streamlit as st

import ai_insights as ai
import data_sources as ds
import eda_stats as es
import insights as ins
import plots as pl


def _info_missing(need: int, kind: str, have: int):
    st.info(f"This step needs at least {need} {kind} column(s); this dataset has {have}.")


def _label() -> str:
    return st.session_state.get("data_source_label", "dataset")


# ---------------- Composition ----------------

def render_step1(df: pd.DataFrame, col_types: dict):
    text = ins.interpret_overview(df, col_types)
    ai.render_ai_summary(_label(), df, col_types, text)
    st.markdown("---")
    fig = pl.plot_dtype_breakdown(col_types)
    st.plotly_chart(fig, width='stretch')
    st.markdown(text)
    ai.render_ai_insight(_label(), "Dataset Overview", "Composition", text)


def render_step2(df: pd.DataFrame, col_types: dict):
    missing_df = es.missing_value_summary(df)
    if (missing_df["missing_pct"] == 0).all():
        st.info("No missing values detected.")
        text = ins.interpret_missing(missing_df)
        st.markdown(text)
        ai.render_ai_insight(_label(), "Missing Value Analysis", "Composition", text)
        return
    fig = pl.plot_missing_values(missing_df)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_missing(missing_df)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Missing Value Analysis", "Composition", text)


def render_step3(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_categorical"]
    if not es.require_columns(options, 1, "categorical"):
        _info_missing(1, "categorical", len(options))
        return
    default = ds.pick_default_categorical(df, col_types)
    col = st.selectbox("Category column", options, index=options.index(default) if default in options else 0, key="w_step3_col")
    fig = pl.plot_categorical_composition(df, col)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_categorical_composition(df, col)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Categorical Composition", "Composition", text)


def render_step4(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_categorical"]
    if not es.require_columns(options, 2, "categorical"):
        _info_missing(2, "categorical", len(options))
        return
    sorted_opts = sorted(options, key=lambda c: df[c].nunique(dropna=True))
    default_primary = sorted_opts[0]
    default_sub = sorted_opts[1] if len(sorted_opts) > 1 else sorted_opts[0]
    c1, c2 = st.columns(2)
    primary = c1.selectbox("Primary category", options, index=options.index(default_primary), key="w_step4_primary")
    sub_options = [o for o in options if o != primary] or options
    sub = c2.selectbox("Sub-category", sub_options,
                        index=sub_options.index(default_sub) if default_sub in sub_options else 0, key="w_step4_sub")
    fig = pl.plot_composition_over_category(df, primary, sub)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_composition_over_category(df, primary, sub)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Composition Over Category", "Composition", text)


# ---------------- Distribution ----------------

def render_step5(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_numeric"]
    if not es.require_columns(options, 1, "numeric"):
        _info_missing(1, "numeric", len(options))
        return
    default = options[:10]
    selected = st.multiselect("Numeric columns", options, default=default, key="w_step5_cols")
    if not selected:
        st.info("Select at least one numeric column.")
        return
    describe_df = es.describe_table(df, selected)
    fig = pl.plot_summary_table(describe_df)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_summary_stats(describe_df)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Numerical Summary Statistics", "Distribution", text)


def render_step6(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_numeric"]
    if not es.require_columns(options, 1, "numeric"):
        _info_missing(1, "numeric", len(options))
        return
    col = st.selectbox("Numeric column", options, key="w_step6_col")
    bins = st.slider("Bins", 5, 100, 30, key="w_step6_bins")
    show_kde = st.checkbox("Show KDE overlay", value=True, key="w_step6_kde")
    fig = pl.plot_histogram_kde(df, col, bins=bins, show_kde=show_kde)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_histogram(df, col)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Histogram & KDE", "Distribution", text)


def render_step7(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_numeric"]
    if not es.require_columns(options, 1, "numeric"):
        _info_missing(1, "numeric", len(options))
        return
    col = st.selectbox("Numeric column", options, key="w_step7_col")
    kind = st.radio("Plot type", ["box", "violin"], horizontal=True, key="w_step7_kind")
    group_options = ["(none)"] + col_types["usable_categorical"]
    group_col = st.selectbox("Group by (optional)", group_options, key="w_step7_group")
    group_col = None if group_col == "(none)" else group_col
    fig = pl.plot_box_violin(df, col, kind=kind, group_col=group_col)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_box_violin(df, col)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Box / Violin Plot", "Distribution", text)


def render_step8(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_numeric"]
    if not es.require_columns(options, 1, "numeric"):
        _info_missing(1, "numeric", len(options))
        return
    selected = st.multiselect("Numeric columns", options, default=options, key="w_step8_cols")
    if not selected:
        st.info("Select at least one numeric column.")
        return
    sk_df = es.skew_kurtosis_table(df, selected)
    if sk_df.empty:
        st.info("Not enough data to compute skewness and kurtosis.")
        return
    fig = pl.plot_skew_kurtosis(sk_df)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_skew_kurtosis(sk_df)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Skewness & Kurtosis", "Distribution", text)


# ---------------- Comparison ----------------

def render_step9(df: pd.DataFrame, col_types: dict):
    cat_options = col_types["usable_categorical"]
    num_options = col_types["usable_numeric"]
    if not es.require_columns(cat_options, 1, "categorical") or not es.require_columns(num_options, 1, "numeric"):
        _info_missing(1, "categorical and numeric", min(len(cat_options), len(num_options)))
        return
    default_cat = ds.pick_default_categorical(df, col_types)
    c1, c2, c3 = st.columns(3)
    group_col = c1.selectbox("Category", cat_options,
                              index=cat_options.index(default_cat) if default_cat in cat_options else 0, key="w_step9_cat")
    value_col = c2.selectbox("Numeric value", num_options, key="w_step9_num")
    agg = c3.selectbox("Aggregation", ["mean", "sum", "count", "median"], key="w_step9_agg")
    agg_df = es.group_aggregate(df, group_col, value_col, agg)
    fig = pl.plot_agg_bar(agg_df, group_col, value_col, agg)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_agg_comparison(agg_df, group_col, value_col, agg)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Aggregate Comparison", "Comparison", text)


def render_step10(df: pd.DataFrame, col_types: dict):
    cat_options = col_types["usable_categorical"]
    num_options = col_types["usable_numeric"]
    if not es.require_columns(cat_options, 1, "categorical") or not es.require_columns(num_options, 1, "numeric"):
        _info_missing(1, "categorical and numeric", min(len(cat_options), len(num_options)))
        return
    default_cat = ds.pick_default_categorical(df, col_types)
    c1, c2, c3 = st.columns(3)
    value_col = c1.selectbox("Numeric value", num_options, key="w_step10_num")
    group_col = c2.selectbox("Group by", cat_options,
                              index=cat_options.index(default_cat) if default_cat in cat_options else 0, key="w_step10_cat")
    kind = c3.radio("Plot type", ["box", "violin"], horizontal=True, key="w_step10_kind")
    fig = pl.plot_grouped_box(df, value_col, group_col, kind=kind)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_grouped_box(df, value_col, group_col)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Grouped Box / Violin", "Comparison", text)


def render_step11(df: pd.DataFrame, col_types: dict):
    cat_options = col_types["usable_categorical"]
    num_options = col_types["usable_numeric"]
    if not es.require_columns(cat_options, 1, "categorical") or not es.require_columns(num_options, 2, "numeric"):
        _info_missing(2, "numeric (and 1 categorical)", len(num_options))
        return
    default_cat = ds.pick_default_categorical(df, col_types)
    group_col = st.selectbox("Group by", cat_options,
                              index=cat_options.index(default_cat) if default_cat in cat_options else 0, key="w_step11_cat")
    value_cols = st.multiselect("Numeric variables", num_options, default=num_options[:3], key="w_step11_nums")
    chart_type = st.radio("Chart type", ["bar", "radar"], horizontal=True, key="w_step11_chart")
    if len(value_cols) < 1:
        st.info("Select at least one numeric variable.")
        return
    fig = pl.plot_multiseries(df, group_col, value_cols, chart_type=chart_type)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_multiseries(df, group_col, value_cols)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Multi-Series Comparison", "Comparison", text)


def render_step12(df: pd.DataFrame, col_types: dict):
    cat_options = col_types["usable_categorical"]
    num_options = col_types["usable_numeric"]
    if not es.require_columns(cat_options, 1, "categorical") or not es.require_columns(num_options, 1, "numeric"):
        _info_missing(1, "categorical and numeric", min(len(cat_options), len(num_options)))
        return
    default_cat = max(cat_options, key=lambda c: df[c].nunique(dropna=True))
    c1, c2, c3 = st.columns(3)
    group_col = c1.selectbox("Category", cat_options,
                              index=cat_options.index(default_cat) if default_cat in cat_options else 0, key="w_step12_cat")
    value_col = c2.selectbox("Metric", num_options, key="w_step12_num")
    agg = c3.selectbox("Aggregation", ["sum", "mean", "count"], key="w_step12_agg")
    max_n = min(30, df[group_col].nunique(dropna=True))
    top_n = st.slider("Top N", 1, max(1, max_n), min(10, max(1, max_n)), key="w_step12_n")
    rank_df = es.group_aggregate(df, group_col, value_col, agg)
    fig = pl.plot_ranking(rank_df, group_col, value_col, agg, top_n)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_ranking(rank_df, group_col, value_col, top_n)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Top-N Ranking", "Comparison", text)


# ---------------- Relationship ----------------

def render_step13(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_numeric"]
    if not es.require_columns(options, 2, "numeric"):
        _info_missing(2, "numeric", len(options))
        return
    selected = st.multiselect("Numeric columns", options, default=options, key="w_step13_cols")
    method = st.selectbox("Method", ["pearson", "spearman"], key="w_step13_method")
    if len(selected) < 2:
        st.info("Select at least 2 numeric columns.")
        return
    corr = es.correlation_matrix(df, selected, method)
    fig = pl.plot_corr_heatmap(corr, method)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_correlation(corr)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Correlation Heatmap", "Relationship", text)


def render_step14(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_numeric"]
    if not es.require_columns(options, 2, "numeric"):
        _info_missing(2, "numeric", len(options))
        return
    matrix_mode = st.checkbox("Show scatter matrix instead", value=False, key="w_step14_matrix")
    color_options = ["(none)"] + col_types["usable_categorical"]
    color = st.selectbox("Color by (optional)", color_options, key="w_step14_color")
    color = None if color == "(none)" else color

    if matrix_mode:
        selected = st.multiselect("Numeric columns", options, default=options[:4], key="w_step14_cols")
        if len(selected) < 2:
            st.info("Select at least 2 numeric columns.")
            return
        fig = pl.plot_scatter_matrix(df, selected, color=color)
        st.plotly_chart(fig, width='stretch')
        corr = es.correlation_matrix(df, selected, "pearson")
        text = ins.interpret_correlation(corr)
        st.markdown(text)
    else:
        c1, c2 = st.columns(2)
        x = c1.selectbox("X axis", options, index=0, key="w_step14_x")
        y_options = [o for o in options if o != x] or options
        y = c2.selectbox("Y axis", y_options, index=0, key="w_step14_y")
        show_trend = st.checkbox("Show trendline", value=True, key="w_step14_trend")
        fig = pl.plot_scatter_trend(df, x, y, color=color, show_trend=show_trend)
        st.plotly_chart(fig, width='stretch')
        text = ins.interpret_scatter(df, x, y)
        st.markdown(text)
    ai.render_ai_insight(_label(), "Scatter & Trendline", "Relationship", text)
    if len(df) > pl.SAMPLE_THRESHOLD:
        st.caption(f"Showing a random sample of {pl.SAMPLE_THRESHOLD:,} of {len(df):,} rows for plotting performance; statistics use the full dataset.")


def render_step15(df: pd.DataFrame, col_types: dict):
    options = col_types["usable_numeric"]
    if not es.require_columns(options, 3, "numeric"):
        st.info(f"This step works best with at least 3 numeric columns; this dataset has {len(options)}. Falling back to a 2D scatter.")
        if es.require_columns(options, 2, "numeric"):
            fig = pl.plot_scatter_trend(df, options[0], options[1])
            st.plotly_chart(fig, width='stretch')
            text = ins.interpret_scatter(df, options[0], options[1])
            st.markdown(text)
            ai.render_ai_insight(_label(), "Bubble Chart", "Relationship", text)
        return
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("X axis", options, index=0, key="w_step15_x")
    y = c2.selectbox("Y axis", options, index=1, key="w_step15_y")
    size = c3.selectbox("Bubble size", options, index=2, key="w_step15_size")
    color_options = ["(none)"] + col_types["usable_categorical"]
    color = st.selectbox("Color by (optional)", color_options, key="w_step15_color")
    color = None if color == "(none)" else color
    fig = pl.plot_bubble(df, x, y, size, color=color)
    st.plotly_chart(fig, width='stretch')
    text = ins.interpret_bubble(df, x, y, size, color=color)
    st.markdown(text)
    ai.render_ai_insight(_label(), "Bubble Chart", "Relationship", text)
    if len(df) > pl.SAMPLE_THRESHOLD:
        st.caption(f"Showing a random sample of {pl.SAMPLE_THRESHOLD:,} of {len(df):,} rows for plotting performance.")


STEPS = [
    {"id": 1, "title": "Dataset Overview", "dimension": "Composition", "render": render_step1},
    {"id": 2, "title": "Missing Value Analysis", "dimension": "Composition", "render": render_step2},
    {"id": 3, "title": "Categorical Composition", "dimension": "Composition", "render": render_step3},
    {"id": 4, "title": "Composition Over Category", "dimension": "Composition", "render": render_step4},
    {"id": 5, "title": "Numerical Summary Statistics", "dimension": "Distribution", "render": render_step5},
    {"id": 6, "title": "Histogram & KDE", "dimension": "Distribution", "render": render_step6},
    {"id": 7, "title": "Box / Violin Plot", "dimension": "Distribution", "render": render_step7},
    {"id": 8, "title": "Skewness & Kurtosis", "dimension": "Distribution", "render": render_step8},
    {"id": 9, "title": "Aggregate Comparison", "dimension": "Comparison", "render": render_step9},
    {"id": 10, "title": "Grouped Box / Violin", "dimension": "Comparison", "render": render_step10},
    {"id": 11, "title": "Multi-Series Comparison", "dimension": "Comparison", "render": render_step11},
    {"id": 12, "title": "Top-N Ranking", "dimension": "Comparison", "render": render_step12},
    {"id": 13, "title": "Correlation Heatmap", "dimension": "Relationship", "render": render_step13},
    {"id": 14, "title": "Scatter & Trendline", "dimension": "Relationship", "render": render_step14},
    {"id": 15, "title": "Bubble Chart", "dimension": "Relationship", "render": render_step15},
]
