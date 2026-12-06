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
| 2.3 | Complex model, justified and tuned, compared with a baseline | One benchmark of all models (linear, single tree, bagging, boosting, kernel, Gaussian process, stacking); Optuna; final model chosen among the complex models by a fixed rule | Done: greedy selection of complex models selected. Test year evaluation next |
| 2.4 | App: user inputs → prediction | Streamlit | To do |
| 2.5 | **Public deployment (pass/fail)** | Streamlit Community Cloud (backup: Hugging Face Spaces) | To do |
| 2.6 | Public GitHub repo, requirements.txt, README, regular commits | github.com/Dinusha-Ekanayake/LankaGrid-Forecast | In progress |
| 3 | Report, ZIP of source, slides as PDF (5 minutes) | `report/`, `slides/` | To do |

## 3. Phases

Each phase ends with one or more commits, so the history shows steady progress.

### Phase 0: Data acquisition and verification ✅
Done. See `docs/DATA_PROVENANCE.md`, `docs/data_acquisition_log.md` and `reports/data_verification.md`.

### Phase 1: Raw EDA (notebook 01) ✅
- `notebooks/01_raw_data_eda.ipynb`: file format checks, plant inventory, missing values, duplicates,
  distributions, abnormal plant values, changes in reporting scope, the national total, abnormal days,
  Sri Lankan events (blackouts, load shedding, plant failures, cyclone, COVID, fuel crisis), calendar effects
  (Poya, Avurudu, Vesak, year end), agreement with other sources, a quality scorecard and a findings table.
- Figures in `reports/figures/01_raw_eda/`.

### Phase 2: Preprocessing (notebook 02) and processed EDA (notebook 03)
- `notebooks/02_data_preprocessing.ipynb`, using `src/lankagrid/data/` (quality, calendar_lk, events), all tested.
  No EDA in this notebook, only steps, checks and a validation section that must pass.
  - flag implausible plant values and leave them out of the sums;
  - **target = core metered generation** (coal, major hydro, oil, wind, utility solar) from 21 April 2014.
    Estimated and later added sources are kept as separate columns;
  - Sri Lankan calendar (Poya, public and special holidays, Avurudu, Vesak, year end, bridge days, monsoons);
  - grid events: blackouts and the cyclone are masked, load shedding, lockdowns and fuel restrictions are flagged;
  - a day status column; the target is left empty on bad days, and a separately marked seasonal fill is used
    only for lag history.
  - the history for lag features is filled from **earlier days only** (tested, no look ahead);
  - one flag column per quality reason, and a dictionary `use` label for every column. Quality labels and
    event context are never model inputs;
  - Output: `data/processed/lka_daily_generation.csv`, a data dictionary and a summary with SHA-256.
    `python scripts/build_dataset.py` rebuilds it from `configs/preprocessing.json` without Jupyter.
- `notebooks/03_processed_data_eda.ipynb` ✅: before and after comparison, generation mix, STL decomposition,
  weekly and yearly cycles, Sri Lankan holiday effects, events, autocorrelation and baselines.
  **Decision:** train on 2017 to 2025, test on the last 12 months, expanding window CV for validation, a 2022+
  ablation. Predict relative to the recent level because the test year is above every training year.
  Baseline to beat: MAPE 5.3 % (mean of the last 4 same weekdays).

### Phase 3: Features ✅ (notebook 04, sections 1 to 3)
- `src/lankagrid/models/features.py`, `config.py`, `split.py` plus tests, shared by the notebook, the training
  script and the app so they cannot drift apart. Settings in `configs/training.json`.
- **History stops at t-2.** The archive shows PUCSL publishes a day only after it ends, so t-1 is not available
  when a day ahead forecast is made.
- History is rebuilt with past only cleaning rules (`causal_history`), using the new dataset column
  `firm_plants_missing_past`.
- 43 features: lags 2, 7, 14, 21, 28 and 364, same weekday mean and median, rolling 7 and 28 day statistics,
  ratios to the 28 day level, two yearly sine and cosine pairs, Sri Lankan holiday type, days from Avurudu New Year, election days
  (`data/external/sri_lanka_elections.csv`), days around holidays, monsoon season, flags for unusual lag days,
  and event context.
- Leakage: a perturbation test corrupts all data newer than t-2 and confirms no feature changes.
- Weather was left out of version 1: it would need weather forecasts at prediction time. Listed as future work.

**Forecast horizon (decided 2026-12-05):** day ahead only. A 2 to 7 day outlook (one direct model per horizon) is deferred and listed as future work.

### Phase 4: Modelling and tuning (~3 h)

**Stage 2 done (notebook 04, sections 4 to 7):**
- Data: one off demand events (curfews, May 2022 and April 2019) and Cyclone Ockhi excluded from the target.
  Curated plant value exclusions (`data/external/pucsl_value_exclusions.csv`, 19 July 2021). A zero plant
  output is a valid value (maintenance or economic shutdown), not a missing report.
- Target: ratio to the recent level (`roll_mean_28`). Better than raw GWh in every fold for a tree.
- Feature selection (`models/selection.py`): quality, drift (PSI), redundancy (Spearman, VIF), relevance
  (mutual information), embedded (Lasso with the one SE rule, permutation importance on an inner holdout) and
  stability (4 of 5 folds), all within fold training rows, then group backward elimination as confirmation.
  24 of 43 features kept.
- `evaluate.py` (metrics, MASE, leaderboard, selection rule with complexity classes, Diebold Mariano, block
  bootstrap), `preprocess.py`, `baselines.py`, with tests.
- CV results: weekday mean MAE 2.425 GWh. Best simple model: ridge on the ratio target, MAE 1.461 GWh
  (MAPE 3.89%), better in every fold, p < 0.001.

**Stage 3 (done): one benchmark of all models under one protocol** (`notebooks/05_model_training_and_selection.ipynb`,
results in `reports/benchmark/`).
- The final model is a complex classical machine learning model, selected by `evaluate.select_model` with
  `min_rank=3`. Rule based forecasts, ridge and the single decision tree are baselines only. No neural networks
  and no statistical time series models (the seasonal ARIMA was removed).
- Runs on Google Colab: tuning on 24 CPU cores (31.2 minutes), rare day weighted variants on 2 cores
  (3.0 minutes), then bagged trees, seed bagging, the mean of the best five trials and five combinations on
  2 cores (an interrupted run and a resumed run of 20.4 minutes). All runs are recorded in `benchmark.json`.
- Ensembles tested: bagging, boosting, seed bagging, mean of the best trials, equal and inverse error weighted
  averages, stacking, special day (feature weighted) stacking and greedy ensemble selection. Only combining
  different models helped.
- Validation MAE: greedy selection of complex models 1.364 GWh (selected), stacking 1.371, equal weight average
  1.377, SVR with its best five trials 1.402, SVR 1.405, XGBoost 1.407, ridge baseline 1.427, weekday mean
  baseline 2.425. After the Holm correction for 45 comparisons, greedy selection is significantly better than every
  baseline and most single models (XGBoost, LightGBM, CatBoost, ridge: adjusted p 0.025 to 0.035), but not than
  SVR (adjusted p 0.223), and it equals stacking within noise (p = 0.317).
- Diagnostics: R squared 0.813, skill score 0.436 against the weekday mean. Errors are autocorrelated over a few
  days (Durbin Watson 0.809, Ljung Box p < 0.001). Mincer Zarnowitz calibration not rejected (p = 0.053).
- Imbalance: special days are 11.7 percent of development days (notebook 03, section 14). Rare day weighting
  lowered special day errors for some models but raised ordinary day and overall errors for most, so the
  selected model is trained without weights.

**Stage 4 (next): test year evaluation of the selected model.** Refit on all development data, evaluate once on
the locked test year (2025-12-04 to 2026-12-03), prediction intervals with their coverage checked, segment
errors.

The original stage 3 plan follows for reference.
- **Split:** chronological. Five expanding folds (validation years 2021 to 2025); the **last 12 months are the
  final test set**, evaluated once with the selected model.
- **Models:** rule based baselines (weekly naive, weekday mean as reference), ridge, single decision tree, and the complex models: random forest, extra trees, AdaBoost, XGBoost, LightGBM, CatBoost, support
  vector regression (RBF kernel), Gaussian process regression, weighted averaging and stacking (ridge
  meta-learner on out-of-fold predictions). Classical machine learning only.
- **Protocol:** same folds, features, target and metrics for every model; Optuna with an equal trial budget per
  model, tuned within the training days of each fold; one leaderboard; Diebold Mariano tests between the
  selected model and every other model; selection by `evaluate.select_model` over all learned models (best
  mean MAE, with the simpler model preferred when the difference is within one standard error).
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
