"""EDA Explorer: a 15-step guided exploratory data analysis wizard."""

import streamlit as st

import ai_insights as ai
import data_sources as ds
from steps import STEPS

st.set_page_config(page_title="EDA Explorer", layout="wide")


def clear_widget_keys():
    for key in list(st.session_state.keys()):
        if key.startswith("w_"):
            del st.session_state[key]


def set_active_data(df, source_id, label):
    st.session_state.df = df
    st.session_state.col_types = ds.get_column_types(df)
    st.session_state.active_source_id = source_id
    st.session_state.data_source_label = label
    clear_widget_keys()


# ---- Session state init ----
if "step_idx" not in st.session_state:
    st.session_state.step_idx = 0

if "active_source_id" not in st.session_state:
    default_df = ds.load_seaborn_dataset("tips")
    set_active_data(default_df, "sample:tips", "Sample: tips")


# ---- Sidebar: data source ----
st.sidebar.title("EDA Explorer")
st.sidebar.subheader("1. Data Source")
source_mode = st.sidebar.radio(
    "Choose data source", ["Sample dataset", "Synthetic dataset", "Upload file"], key="source_mode"
)

if source_mode == "Sample dataset":
    name = st.sidebar.selectbox("Dataset", ds.SEABORN_DATASETS, key="sample_name")
    source_id = f"sample:{name}"
    if source_id != st.session_state.active_source_id:
        df = ds.load_seaborn_dataset(name)
        set_active_data(df, source_id, f"Sample: {name}")

elif source_mode == "Synthetic dataset":
    with st.sidebar.form("synthetic_form"):
        n_rows = st.slider("Rows", 100, 5000, 500, step=100)
        missing_pct = st.slider("Missing %", 0.0, 0.4, 0.10)
        outlier_pct = st.slider("Outlier %", 0.0, 0.15, 0.03)
        skew_strength = st.slider("Skew strength", 0.2, 2.0, 0.8)
        seed = st.number_input("Seed", value=42, step=1)
        submitted = st.form_submit_button("Generate synthetic dataset")
    if submitted:
        df = ds.generate_synthetic_dataset(n_rows, missing_pct, outlier_pct, skew_strength, int(seed))
        source_id = f"synthetic:{n_rows}:{missing_pct}:{outlier_pct}:{skew_strength}:{seed}"
        set_active_data(df, source_id, "Synthetic dataset")

else:  # Upload file
    uploaded = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])
    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        source_id = f"upload:{uploaded.name}:{len(file_bytes)}"
        if source_id != st.session_state.active_source_id:
            df = ds.load_uploaded_file(file_bytes, uploaded.name)
            if len(df) > ds.MAX_UPLOAD_ROWS_WARNING:
                st.sidebar.warning(
                    f"This file has {len(df):,} rows; performance may be slow above "
                    f"{ds.MAX_UPLOAD_ROWS_WARNING:,} rows."
                )
            set_active_data(df, source_id, f"Upload: {uploaded.name}")

st.sidebar.caption(f"Active data: **{st.session_state.data_source_label}** "
                    f"({st.session_state.df.shape[0]:,} rows x {st.session_state.df.shape[1]} cols)")

# ---- Sidebar: AI insights ----
st.sidebar.markdown("---")
st.sidebar.subheader("AI Insights")
detected_backend = ai.get_active_backend()
if detected_backend:
    backend_names = {"ollama": "local, via Ollama", "gemini": "cloud, via Gemini free tier"}
    enabled = st.sidebar.checkbox(
        f"Enable AI Insights ({backend_names[detected_backend]})",
        value=st.session_state.get("ai_enabled", True),
    )
    st.session_state.ai_enabled = enabled
    st.session_state.ai_backend = detected_backend if enabled else None
    if detected_backend == "ollama":
        st.sidebar.caption(f"Model: `{ai.OLLAMA_MODEL}` running locally. No API key, no cloud calls.")
    else:
        st.sidebar.caption(f"Model: `{ai.GEMINI_MODEL}` via Google's free tier API.")
else:
    st.session_state.ai_enabled = False
    st.session_state.ai_backend = None
    st.sidebar.checkbox("Enable AI Insights", value=False, disabled=True)
    st.sidebar.caption(
        f"No AI backend available. For local dev, install Ollama and run "
        f"`ollama pull {ai.OLLAMA_MODEL}`. For deployment, add a free `GEMINI_API_KEY` "
        f"to this app's Secrets (aistudio.google.com for a free key)."
    )

# ---- Sidebar: step navigator ----
st.sidebar.markdown("---")
st.sidebar.subheader("2. Steps")

step_labels = [f"{s['id']}. {s['title']}" for s in STEPS]
dimension_by_idx = [s["dimension"] for s in STEPS]

if st.session_state.get("step_radio_widget") != st.session_state.step_idx:
    st.session_state["step_radio_widget"] = st.session_state.step_idx


def _on_step_radio_change():
    st.session_state.step_idx = st.session_state.step_radio_widget


st.sidebar.radio(
    "Jump to a step",
    options=list(range(15)),
    format_func=lambda i: f"[{dimension_by_idx[i]}] {step_labels[i]}",
    key="step_radio_widget",
    on_change=_on_step_radio_change,
)

# ---- Main content ----
df = st.session_state.df
col_types = st.session_state.col_types
current = STEPS[st.session_state.step_idx]

st.progress((st.session_state.step_idx + 1) / 15)
st.caption(f"Step {st.session_state.step_idx + 1} of 15 - Dimension: {current['dimension']}")
st.header(current["title"])

with st.expander("Preview data", expanded=False):
    st.dataframe(df.head(20), width='stretch')

current["render"](df, col_types)


def _go_prev():
    st.session_state.step_idx = max(0, st.session_state.step_idx - 1)


def _go_next():
    st.session_state.step_idx = min(14, st.session_state.step_idx + 1)


st.markdown("---")
nav_prev, nav_spacer, nav_next = st.columns([1, 3, 1])
nav_prev.button("Previous", on_click=_go_prev, disabled=st.session_state.step_idx == 0, width='stretch')
nav_next.button("Next", on_click=_go_next, disabled=st.session_state.step_idx == 14, width='stretch')

