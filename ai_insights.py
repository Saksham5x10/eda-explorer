"""AI-generated interpretations.

Two backends, tried in order:
1. Ollama running locally (http://localhost:11434) - free, no key, used for local dev.
2. Google Gemini free tier - used when deployed (e.g. Streamlit Community Cloud) where
   a local Ollama service isn't available. Requires a free API key in st.secrets or the
   GEMINI_API_KEY environment variable.
"""

import os

import requests
import streamlit as st

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2:1b"
OLLAMA_TIMEOUT = 150

GEMINI_MODEL = "gemini-3.6-flash"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
GEMINI_TIMEOUT = 30

# Kept for backward compatibility with any external caller expecting the old name.
DEFAULT_MODEL = OLLAMA_MODEL


@st.cache_data(ttl=10, show_spinner=False)
def is_ollama_available(model: str = OLLAMA_MODEL) -> bool:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
        return any(n == model or n.startswith(model.split(":")[0]) for n in names)
    except requests.exceptions.RequestException:
        return False


def _gemini_api_key() -> str | None:
    try:
        key = st.secrets.get("GEMINI_API_KEY")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY") or None


def is_gemini_configured() -> bool:
    return bool(_gemini_api_key())


def get_active_backend() -> str | None:
    """Returns 'ollama', 'gemini', or None if neither is available/configured."""
    if is_ollama_available():
        return "ollama"
    if is_gemini_configured():
        return "gemini"
    return None


def _generate_ollama(prompt: str, temperature: float) -> str:
    try:
        r = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=OLLAMA_TIMEOUT,
        )
        r.raise_for_status()
        text = r.json().get("response", "").strip()
        return text or "_AI returned an empty response._"
    except requests.exceptions.RequestException:
        return (
            f"_AI insight unavailable: could not reach Ollama at {OLLAMA_URL}. "
            f"Make sure Ollama is running and `{OLLAMA_MODEL}` is pulled "
            f"(`ollama pull {OLLAMA_MODEL}`)._"
        )


def _generate_gemini(prompt: str, api_key: str, temperature: float) -> str:
    try:
        r = requests.post(
            GEMINI_URL,
            params={"key": api_key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": 2048},
            },
            timeout=GEMINI_TIMEOUT,
        )
        r.raise_for_status()
        data = r.json()
        candidates = data.get("candidates", [])
        if not candidates:
            reason = data.get("promptFeedback", {}).get("blockReason")
            return f"_AI returned no content{f' (blocked: {reason})' if reason else ''}._"
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            return "_AI returned an empty response._"
        if candidates[0].get("finishReason") == "MAX_TOKENS":
            text += "\n\n_(response was cut off by the token limit)_"
        return text
    except requests.exceptions.RequestException as e:
        return f"_AI insight unavailable: Gemini API error ({e.__class__.__name__})._"


@st.cache_data(show_spinner="Generating AI insight...")
def generate_text(prompt: str, backend: str, api_key: str | None = None, temperature: float = 0.3) -> str:
    if backend == "ollama":
        return _generate_ollama(prompt, temperature)
    if backend == "gemini":
        return _generate_gemini(prompt, api_key, temperature)
    return "_AI Insights is not configured._"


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


def _backend_caption(backend: str) -> str:
    if backend == "gemini":
        return "Cloud-generated (Gemini free tier). Usually a few seconds."
    return "Locally-generated (Ollama). First generation can take up to a minute on CPU."


def render_ai_insight(dataset_label: str, step_title: str, dimension: str, stats_text: str):
    backend = st.session_state.get("ai_backend")
    if not backend:
        return
    prompt = build_chart_prompt(dataset_label, step_title, dimension, stats_text)
    flag_key = f"ai_show_{abs(hash(prompt))}"
    with st.expander("AI Insight", icon="🤖", expanded=False):
        if st.session_state.get(flag_key):
            st.markdown(generate_text(prompt, backend, _gemini_api_key()))
        else:
            st.caption(_backend_caption(backend))
            st.button("Generate AI Insight", key=f"{flag_key}_btn", on_click=_set_flag, args=(flag_key,))


def render_ai_summary(dataset_label: str, df, col_types: dict, overview_text: str):
    backend = st.session_state.get("ai_backend")
    if not backend:
        return
    prompt = build_overview_prompt(dataset_label, df, col_types, overview_text)
    flag_key = f"ai_show_{abs(hash(prompt))}"
    st.subheader("AI Dataset Summary", divider="gray")
    if st.session_state.get(flag_key):
        st.markdown(generate_text(prompt, backend, _gemini_api_key()))
    else:
        st.caption(_backend_caption(backend))
        st.button("Generate AI Summary", key=f"{flag_key}_btn", on_click=_set_flag, args=(flag_key,))
