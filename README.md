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

AI Insights has two backends, tried automatically in this order:

**1. Local dev — Ollama** (free, no key, no account, no data leaves your machine):

```
winget install Ollama.Ollama
ollama pull llama3.2:1b
```

Ollama runs as a background service on `localhost:11434`. With it running and the model
pulled, the sidebar's "Enable AI Insights" toggle turns on automatically using this.

**2. Deployed app (e.g. Streamlit Community Cloud) — Gemini free tier**:

Ollama can't run on Streamlit Cloud's servers, so a deployed app instead needs a free
Gemini API key:

1. Get a free key at https://aistudio.google.com/apikey (no credit card).
2. In your Streamlit Cloud app, go to **Settings → Secrets** and add:
   ```
   GEMINI_API_KEY = "your-key-here"
   ```
3. Reboot the app. The sidebar will detect it automatically and show "cloud, via Gemini
   free tier".

For local testing of the Gemini path specifically, set the `GEMINI_API_KEY` environment
variable instead (or create `.streamlit/secrets.toml` with the same line above — it's
already gitignored so it won't be committed).

In both cases, generation is click-to-run (not automatic) — a button per chart, plus one
for the Dataset Overview page's AI summary. Identical prompts are cached, so re-viewing
an already-generated insight is instant.

## Notes / known limitations

- Uploads above ~200,000 rows will show a performance warning; no chunked loading is
  implemented.
- Scatter, scatter-matrix, and bubble charts sample down to 5,000 rows for rendering
  on large datasets; underlying statistics are always computed on the full data.
- The core interpretations are computed deterministically from pandas/numpy/scipy
  statistics — no external API calls required for the app to be fully usable. AI
  Insights are a separate, optional add-on (Ollama locally, Gemini free tier when
  deployed) and the app works fully without either configured.
