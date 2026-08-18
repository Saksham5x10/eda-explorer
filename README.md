# EDA Explorer

A Streamlit app that walks any tabular dataset through a structured 15-step exploratory
data analysis, organized under 4 dimensions: **Composition, Distribution, Comparison,
Relationship**. Every step shows an interactive Plotly chart plus an auto-generated,
stats-based interpretation of what the chart reveals.

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

## Using the app

- **Data Source** (sidebar): pick a bundled seaborn sample dataset (tips, titanic, iris,
  penguins, diamonds, mpg, flights, planets, car_crashes), generate a synthetic dataset
  with tunable missingness/outliers/skew, or upload your own CSV/Excel file.
- **Steps** (sidebar): jump directly to any of the 15 steps, or use the Previous/Next
  buttons at the bottom of the page to move through them in order.
- Each step has its own column selectors (defaulted automatically based on detected
  column types) so it works immediately on any dataset, and can be customized.
- **AI Insights** (sidebar toggle): every step's stats-based interpretation is always
  shown for free. If enabled, each step also gets an optional "AI Insight" you can
  generate on demand, and the Dataset Overview page gets an "AI Dataset Summary" —
  both written by a small language model running entirely on your own machine.

## AI Insights setup (optional)

AI-generated text uses [Ollama](https://ollama.com), a free local LLM runtime — no API
key, no account, no per-token cost, no data leaving your machine.

```
winget install Ollama.Ollama
ollama pull llama3.2:1b
```

Ollama runs as a background service on `localhost:11434`. With it running and the model
pulled, the sidebar's "Enable AI Insights" toggle turns on automatically. Generation is
click-to-run (not automatic) since CPU-only inference can take up to a minute on the
first request; after that, identical prompts are cached and reappear instantly.

## Notes / known limitations

- Uploads above ~200,000 rows will show a performance warning; no chunked loading is
  implemented.
- Scatter, scatter-matrix, and bubble charts sample down to 5,000 rows for rendering
  on large datasets; underlying statistics are always computed on the full data.
- The core interpretations are computed deterministically from pandas/numpy/scipy
  statistics — no external API calls. AI Insights are a separate, optional add-on
  powered by a local Ollama model.
