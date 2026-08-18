"""AI-generated interpretations via a local Ollama model (no API key, no cloud calls)."""

import requests
import streamlit as st

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:1b"
REQUEST_TIMEOUT = 150
UNAVAILABLE_MESSAGE = (
    "_AI insight unavailable: could not reach Ollama at {url}. "
    "Make sure Ollama is running and `{model}` is pulled (`ollama pull {model}`)._"
)


@st.cache_data(ttl=10, show_spinner=False)
def is_ollama_available(model: str = DEFAULT_MODEL) -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return any(n == model or n.startswith(model.split(":")[0]) for n in names)
    except requests.exceptions.RequestException:
        return False


@st.cache_data(show_spinner="Generating AI insight...")
def generate_text(prompt: str, model: str = DEFAULT_MODEL, temperature: float = 0.3) -> str:
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        text = r.json().get("response", "").strip()
        return text or "_AI returned an empty response._"
    except requests.exceptions.RequestException:
        return UNAVAILABLE_MESSAGE.format(url=OLLAMA_URL, model=model)


def build_chart_prompt(dataset_label: str, step_title: str, dimension: str, stats_text: str) -> str:
    return (
        "You are a data analyst writing a short insight for a business audience. "
        f"Dataset: '{dataset_label}'. Chart: '{step_title}' ({dimension} dimension of EDA).\n\n"
        f"Computed facts about this chart:\n{stats_text}\n\n"
        "In 2-3 plain-English sentences, explain what this means in practice and suggest one "
        "possible next step or thing to watch out for. Do not invent numbers not given above. "
        "Do not repeat the facts verbatim; add interpretation and context."
    )


def build_overview_prompt(dataset_label: str, df, col_types: dict, overview_text: str) -> str:
    columns_desc = ", ".join(df.columns[:25])
    return (
        "You are a data analyst producing an executive summary for a business audience "
        f"about to explore a dataset called '{dataset_label}'.\n\n"
        f"Columns ({df.shape[1]} total): {columns_desc}\n"
        f"Numeric columns: {len(col_types['numeric'])}, Categorical: {len(col_types['categorical'])}, "
        f"Datetime: {len(col_types['datetime'])}\n"
        f"Computed overview facts:\n{overview_text}\n\n"
        "Write a 4-6 sentence plain-English summary covering: (1) what this dataset likely represents "
        "based on its column names, (2) any data quality concerns worth flagging, and (3) what kind of "
        "questions this dataset seems well suited to answer. Do not invent numbers not given above."
    )


def _set_flag(flag_key: str):
    st.session_state[flag_key] = True


def render_ai_insight(dataset_label: str, step_title: str, dimension: str, stats_text: str):
    if not st.session_state.get("ai_enabled", False):
        return
    prompt = build_chart_prompt(dataset_label, step_title, dimension, stats_text)
    flag_key = f"ai_show_{abs(hash(prompt))}"
    with st.expander("AI Insight", icon="🤖", expanded=False):
        if st.session_state.get(flag_key):
            st.markdown(generate_text(prompt))
        else:
            st.caption("Locally-generated interpretation. First generation can take up to a minute on CPU.")
            st.button("Generate AI Insight", key=f"{flag_key}_btn", on_click=_set_flag, args=(flag_key,))


def render_ai_summary(dataset_label: str, df, col_types: dict, overview_text: str):
    if not st.session_state.get("ai_enabled", False):
        return
    prompt = build_overview_prompt(dataset_label, df, col_types, overview_text)
    flag_key = f"ai_show_{abs(hash(prompt))}"
    st.subheader("AI Dataset Summary", divider="gray")
    if st.session_state.get(flag_key):
        st.markdown(generate_text(prompt))
    else:
        st.caption("Locally-generated summary of this dataset. First generation can take up to a minute on CPU.")
        st.button("Generate AI Summary", key=f"{flag_key}_btn", on_click=_set_flag, args=(flag_key,))
