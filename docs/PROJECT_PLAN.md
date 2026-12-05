# LankaGrid-Forecast: project plan

**Course:** CM3720 Machine Learning, continuous assessment (individual)
**Brief:** `Assignment_Doc/Assessment_Guidelines.pdf` (not committed)
**Deadline:** 4 December 2026 (Moodle). **That date has passed, so late penalties apply and speed matters.** The one
hard requirement is a **working public deployment**: without it the assessment is failed, whatever else is done.
Order of work: get a minimal deployed app up first, then improve it.

---

## 1. Problem statement

**Day-ahead forecasting of Sri Lanka's national daily electricity generation (MWh).**

Sri Lanka's grid has no international interconnection and very little storage, so supply must match demand
every day. The Ceylon Electricity Board (CEB) uses day-ahead estimates to schedule hydro releases and to decide
when to run expensive oil plants. Over-forecasting wastes fuel and foreign exchange; under-forecasting led to the
load shedding of 2022. A forecast that accounts for weather, holidays (including Poya days) and recent demand is
directly useful to grid operators and policy makers.

- **Input (app):** a target date, the weather forecast for that day, and recent demand (filled in automatically from the data).
- **Output:** forecast MWh for the day, an uncertainty band, and a comparison with recent days and with the same day last year.

## 2. Requirements checklist (from the brief)

| # | Requirement | Plan | Status |
|---|---|---|---|
| 2.1 | Local Sri Lankan dataset | PUCSL official API (government regulator) | **Done** |
| 2.2 | Publish dataset with a data card | Hugging Face Datasets (+ link in README/report) | To do |
| 2.3 | Complex model, justified and tuned, compared with a baseline | LightGBM / CatBoost + stacking; Optuna; vs seasonal-naive and Ridge | To do |
| 2.4 | App: user inputs → prediction | Streamlit | To do |
| 2.5 | **Public deployment (pass/fail)** | Streamlit Community Cloud (backup: Hugging Face Spaces) | To do |
| 2.6 | Public GitHub repo, requirements.txt, README, regular commits | github.com/Dinusha-Ekanayake/LankaGrid-Forecast | In progress |
| 3 | Report, ZIP of source, slides as PDF (5 minutes) | `report/`, `slides/` | To do |

## 3. Phases

Each phase ends with one or more commits, so the history shows steady progress.

### Phase 0: Data acquisition and verification ✅
Done. See `docs/DATA_PROVENANCE.md`, `docs/data_acquisition_log.md` and `reports/data_verification.md`.

### Phase 1: Cleaning and target definition (~2 h)
- `src/lankagrid/data/clean.py` plus tests:
  - drop the exact-duplicate rows;
  - **target = metered grid generation:** the sum over plant types that are actually metered, *excluding*
    `Rooftop Solar (Est.)`, `Solar (Estimated)` and `Mini Hydro (Estimated)`. These estimated series start at
    different dates and would add artificial jumps in level;
  - mask anomalous days (outside ±30 % of the 31-day rolling median) as missing; do not invent values for them;
  - flag event periods: COVID lockdowns (2020-03-20 → 2020-05-11, 2021-05-13 → 2021-06-21, 2021-08-20 → 2021-10-01)
    and the 2022 load shedding (2022-02 → 2022-10). Check these dates against news or CEB sources before final use.
- **Decide the training window** from EDA. Candidates: 2017→2026 (more seasons, more noise) or 2022→2026
  (cleanest, about 1,800 days). Default: start in 2018, mask anomalies, and run a 2022+ ablation.
- Output: `data/processed/lka_daily_generation.csv`.

### Phase 2: Exploratory analysis (~1.5 h)
- `notebooks/01_eda.ipynb`: trend, weekly and annual seasonality, the Poya/holiday effect, the weather
  relationship, the anomaly map, and the generation mix (hydro vs thermal by monsoon).
- Figures go into `report/figures/` for the report and slides.

### Phase 3: Features (~2 h)
- `src/lankagrid/features.py` plus tests (shared by training and the app, so the two cannot drift apart):
  - calendar: day of week, month, day of year (sin/cos), weekend, **Sri Lankan public, bank and Poya holidays**
    (the `holidays` package, `LK`), and the day before or after a holiday;
  - lags: t-1, t-2, t-7, t-14, t-364; rolling 7- and 28-day mean and standard deviation (all shifted, so no leakage);
  - weather: Open-Meteo historical archive (free, no key): daily max/mean temperature, rainfall and humidity for
    Colombo, plus a population-weighted average with Kandy and Jaffna if time allows. Record the source and
    retrieval in the acquisition log in the same way as the PUCSL data;
  - event flags from Phase 1.

### Phase 4: Modelling and tuning (~3 h)
- **Split:** chronological. Train → validation via `TimeSeriesSplit` (expanding window); the **last 12 months
  are the final test set**, touched once.
- **Baselines:** (a) seasonal naive (same weekday last week), (b) Ridge regression on the same features.
- **Main models:** LightGBM, CatBoost, XGBoost → a **stacking ensemble** (Ridge meta-learner on out-of-fold
  predictions). Justification: non-linear interactions (holiday × weekday, temperature × season), robustness to
  masked values, and strong results on tabular data.
- **Tuning:** Optuna (about 50–100 trials per model) on time-series cross-validation MAE; save the study and the
  best parameters.
- **Uncertainty:** LightGBM quantile models (P10/P90) or split-conformal intervals.
- **Metrics:** MAE, RMSE, MAPE, R² on the test year, compared with the baselines; error by month and for holidays;
  SHAP for explanation.
- Output: `models/model.joblib`, `models/metadata.json` (features, training window, metrics, data hash).
- Track each experiment in `reports/experiments.md`.

### Phase 5: App (~2.5 h)
- `app/streamlit_app.py`:
  - inputs: date picker, temperature and rain sliders (defaulting to the Open-Meteo forecast for that date), an
    optional "public holiday" override;
  - outputs: forecast MWh and GWh, an uncertainty band, a chart of the last 60 days plus the forecast, the change
    against last week and last year, the top SHAP drivers in plain language;
  - an "About the data" page: source, how authenticity was checked, limitations.
- Load the model once (`st.cache_resource`); validate inputs; show clear error messages.

### Phase 6: Deployment (~1 h). **Pass/fail; deploy a first version early, straight after the first working model.**
- Streamlit Community Cloud from the public GitHub repo, with `requirements.txt` pinned.
- Test it from a private browser window; add the link to the README. Keep Hugging Face Spaces ready as a backup.

### Phase 7: Publish the dataset (~1 h)
- Hugging Face Datasets: `lka_daily_generation.csv` (processed), the per-plant daily table and a dataset card
  (source, licence/attribution, number of records, columns, limitations, taken from `docs/DATA_PROVENANCE.md` §6).

### Phase 8: Report, slides, ZIP (~3 h)
- Report (`report/report.pdf`): problem, dataset (with the authenticity evidence), preprocessing, model choice and
  tuning, results against the baselines, app and deployment, limitations, future work, all links, citations
  (PUCSL, Zenodo, Open-Meteo, libraries).
- Slides (5 minutes, about 6–7 slides plus a live demo): problem and relevance to Sri Lanka → data → model and
  results → demo → limitations.
- ZIP the source with `git archive`.

## 4. Repository layout (target)

```
app/            Streamlit app
data/raw/       official API archive (exact responses + MANIFEST.csv)
data/interim/   tidy tables from verification
data/processed/ model-ready dataset (published to Hugging Face)
docs/           provenance, acquisition log, this plan
models/         trained model + metadata
notebooks/      EDA and experiments
reports/        verification report, experiments
report/, slides/ deliverables
scripts/        fetch, verify, build, train
src/lankagrid/  library code (data, features, models)
tests/          pytest
```

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Late submission | Deploy a minimal end-to-end version first; improve afterwards. Consider telling the lecturer. |
| Deployment breaks at marking time | Pin versions; keep the model small (<50 MB); keep a Hugging Face Spaces backup; check the link the day before the presentation. |
| Changes in which plants are reported cause jumps in level | Target excludes estimated categories; anomaly masking; time-trend feature; state the limitation. |
| Leakage in lagged features | Build every lag and rolling feature from shifted data; test this explicitly; chronological split only. |
| PUCSL API changes or goes down | The raw archive is in git; the app uses committed data, not live calls. |
| Weather data does not match the location of demand | Start with Colombo, the largest load centre, and state the limitation. |

## 6. Decisions still open

1. Dataset platform: Hugging Face (recommended) or Kaggle.
2. Training window: settled after EDA in Phase 2.
3. Whether to ask the lecturer about the passed deadline.
