# LankaGrid Forecast

**Forecasting daily electricity generation from Sri Lanka's metered core plants with a tuned ensemble and a Streamlit application.**

CM3720 Machine Learning, continuous assessment. Individual project by Ekanayake D.B. (235514B).

| Deliverable | Link |
|---|---|
| **Deployed application** | **https://lankagrid-forecast-ngdyzuayjfi2yazwg9ywcb.streamlit.app/** |
| **Source code (public GitHub repository)** | https://github.com/Dinusha-Ekanayake/LankaGrid-Forecast |
| **Published dataset (Hugging Face)** | https://huggingface.co/datasets/Dinusha-Ekanayake/lankagrid-daily-generation |
| Dataset card | [docs/DATA_CARD.md](docs/DATA_CARD.md) |
| Project report | [PDF](submission/LankaGrid_Report.pdf) |
| Presentation | [Slides PDF](submission/LankaGrid_Slides.pdf) |
| Source archive | [Submission ZIP](submission/LankaGrid_Source.zip) |

## Results at a glance

| | |
|---|---|
| **Task** | Forecast daily generation from Sri Lanka's metered core plants (GWh) using generation observations through D minus 2 |
| **Final model** | Greedy ensemble selection (Caruana et al., 2004) over nine tuned complex models, chosen by a fixed rule on validation data |
| **Validation (5 expanding years, 2021 to 2025)** | MAE **1.364 GWh**, 44% lower than the weekday mean baseline (2.425 GWh) |
| **Test results (356 scored days, 2025-12-11 to 2026-12-03)** | MAE **1.38 GWh**, RMSE 1.71 GWh, MAPE 3.3%, R squared 0.80 |
| **Prediction interval** | 80% interval, 79% of test days inside it |
| **Explainability** | Grouped permutation importance (global) and per day effects of each input group in GWh (local), in the app |

## Contents
1. [Problem and relevance to Sri Lanka](#1-problem-and-relevance-to-sri-lanka)
2. [Dataset](#2-dataset)
3. [Method](#3-method)
4. [Results](#4-results)
5. [Explainability](#5-explainability)
6. [The application](#6-the-application)
7. [Deployment](#7-deployment)
8. [Repository structure](#8-repository-structure)
9. [Notebooks](#9-notebooks)
10. [Reproducing the work](#10-reproducing-the-work)
11. [Testing and quality](#11-testing-and-quality)
12. [Limitations and future work](#12-limitations-and-future-work)
13. [Licence, citations and acknowledgements](#13-licence-citations-and-acknowledgements)

## 1. Problem and relevance to Sri Lanka
Sri Lanka's grid balances rain fed hydropower, coal and imported oil, and the plants are scheduled a day ahead. Forecasting the next day's total generation helps planners decide how much coal and oil to run and when to release water. The cost of a poor forecast is high: the 2022 fuel crisis forced scheduled power cuts, and oil, the costly balancing source, still supplied about 14% of generation in 2025.

The task is a **day ahead regression**: predict the national daily generation in GWh. Reports on PUCSL's portal appear with a delay, so a forecast for day D may use data up to **D minus 2** only. The feature builder enforces this history cutoff. Calendar features are available in advance. The evaluation disclosures below describe how the development and test periods were used.

## 2. Dataset
| | |
|---|---|
| **Source** | Public Utilities Commission of Sri Lanka (PUCSL), Electricity Dispatch Data portal, https://gendata.pucsl.gov.lk |
| **Frozen snapshot coverage** | 2014-04-21 to 2026-12-03, one row per calendar day |
| **Frozen snapshot size** | 4,610 days and 52 columns, of which 4,012 days carry a trusted target |
| **Target** | `generation_mwh`: daily energy of the metered core sources (coal, major hydro, oil, wind, utility solar) |
| **Cross check** | Daily totals compared with an independent record (Coombes, Hunt and Bloomfield, 2026, Zenodo, CC BY 4.0) |
| **Published at** | https://huggingface.co/datasets/Dinusha-Ekanayake/lankagrid-daily-generation (CC BY 4.0) |

Days with supply disruptions, missing reports or implausible values are flagged and excluded from training and scoring (598 of 4,610 days). Calendar columns (public holidays, Poya days, the Sinhala and Tamil New Year window, bridge days) come from the `holidays` package and an elections table.

Known limitations: the data is generation and not consumption, the set of counted plants changes over time, estimated rooftop solar enters from 2025, and weather is not included. See [docs/DATA_CARD.md](docs/DATA_CARD.md) and [docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md) for the full account of the source, the download log and the verification results.

## 3. Method
```
PUCSL API -> raw archive -> verification -> cleaning and flags -> daily table
          -> 24 selected features -> 5 expanding validation folds -> tuning of 9 complex models
          -> ensembles -> selection rule -> refit on all development data -> locked test year
          -> prediction interval and explanations -> Streamlit app
```

**Preprocessing (notebooks 01 to 03).** Integrity and consistency checks on the archive, detection of implausible values and incomplete days, past-only gap filling (at most 14 days, from the same weekday of earlier weeks) and calendar enrichment.

**Features (notebook 04).** From 6 lags, rolling and same weekday statistics, calendar, holiday type, New Year window and election features, a selection pipeline (near constant, redundancy, variance inflation, stability under drift and wrapper checks) keeps **24 features**. Every feature is computed from data available two days before the forecast day (lookahead tests are in the test suite). The target is modelled as a **ratio to the recent level** and converted back to GWh for scoring.

**Validation design.** Five expanding folds cover validation years 2021 to 2025. The development window starts on 1 January 2017. The reserved test window is 4 December 2025 to 3 December 2026. The first scored test date is 11 December 2025.

**Models (notebook 05).** Following the assignment, simple models are baselines only:

| Role | Models |
|---|---|
| Baselines | Weekly naive, weekday mean, weekday median, ridge regression, a single decision tree |
| Complex models (tuned) | Random forest, extra trees, bagged trees, AdaBoost, XGBoost, LightGBM, CatBoost, support vector regression, Gaussian process regression |
| Ensembles | Equal weight average, inverse error weighted average, stacking (Breiman, 1996), **greedy ensemble selection (Caruana et al., 2004)** and special day stacking (Sill et al., 2009) |

**Hyperparameter tuning.** Optuna with the TPE sampler (fixed seed, 10 random start trials), **40 trials per model** (the Gaussian process kernels are enumerated), objective the mean validation MAE over the five folds, median pruning of weak trials after two folds. Every model has the same features, folds and budget. Every learned ensemble weight comes from out of sample forecasts of time ordered splits of the training days only.

**Model selection.** `evaluate.select_model(..., min_rank=3)`: the lowest mean validation MAE among complex models, and a simpler model wins when the difference is within one standard error. Ridge, the decision tree and the rule based forecasts can never be selected. The rule picked **greedy ensemble selection**. Its final weights are extra trees 0.44, SVR 0.42, Gaussian process 0.08 and LightGBM 0.06 (the five other members receive zero weight and are not stored in the deployed model, which leaves every forecast unchanged).

**Validation experiments.** Notebook 06 tested 27 variants using the same folds: 16 rare-day weighting variants, three seed averages and eight averages of the best five tuning trials. Eleven variants improved on their own tuned model. The largest improvement was 0.014 GWh for extra trees with square root weights. The greedy ensemble remained the selected model when the experimental variants were included.

**Final refit and evaluation.** Notebook 07 reapplies the selection rule to saved benchmark forecasts, learns combination weights from time-ordered out-of-sample development forecasts, refits the members on eligible development data and saves the fitted ensemble. Feature decisions, tuning and selection share development folds. An early dry run accessed test data with a two-model stand-in. The project records that it did not inform tuning or selection.

### Training decisions and saved evidence

1. **Define the target and history.** Notebook 04 compares raw generation, log generation and generation relative to its recent level. The ratio reduced the reference tree's validation MAE from 2.031 to 1.775 GWh. Learned models predict the ratio and convert forecasts back to GWh before scoring.
2. **Select the inputs.** Notebook 04 screens 43 candidate features for missingness, drift, redundancy and predictive value. It uses Lasso and permutation importance within development training periods, checks stability across folds, and confirms groups by backward elimination. The resulting 24 predictors are saved with the frozen dataset hash.
3. **Tune and compare.** Notebook 05 evaluates the candidates on common chronological folds. Ensemble weights come from forecasts made on time-ordered held-out portions of the training data. Greedy selection adds the model that most improves the current combination and converts selection frequencies to weights.
4. **Check alternatives and refit.** Notebook 06 uses the same validation folds for weighting and averaging experiments. Notebook 07 carries the selected ensemble forward, refits on eligible development data, and scores the reserved test dates against ridge and the weekday mean.
5. **Estimate uncertainty.** Notebook 07 uses the 10th and 90th percentiles of validation residuals to build the empirical interval. It measures coverage separately on the test dates and records grouped permutation importance and a date-specific explanation.

| Evidence | Where to find it |
|---|---|
| Data checks and preprocessing settings | [Verification report](reports/data_verification.md), [preprocessing configuration](configs/preprocessing.json) |
| Split, observation cutoff and inputs | [Training configuration](configs/training.json), [selected features and dataset hash](models/selected_features.json) |
| Models, settings and validation results | [Benchmark](reports/benchmark/benchmark.json), [experimental variants](reports/experiments/experiments.json) |
| Held-out results and predictions | [Test metrics and interval coverage](reports/test/test_results.json), [daily forecasts](reports/test/test_forecasts.csv), [explanations](reports/test/explain.json) |

## 4. Results

### Validation (mean of the five yearly folds)
| Model | Type | MAE (GWh) | RMSE (GWh) | MAPE (%) | R squared |
|---|---|---|---|---|---|
| Greedy selection (ensemble of the 9 tuned models) | Ensemble | 1.364 | 1.778 | 3.62 | 0.813 |
| Stacking (ensemble of the 9 tuned models) | Ensemble | 1.371 | 1.775 | 3.62 | 0.814 |
| Average (ensemble of the 9 tuned models) | Ensemble | 1.377 | 1.806 | 3.65 | 0.808 |
| Weighted average (ensemble of the 9 tuned models) | Ensemble | 1.377 | 1.806 | 3.65 | 0.808 |
| Special day stacking (ensemble of the 9 tuned models) | Ensemble | 1.380 | 1.793 | 3.65 | 0.810 |
| SVR | Complex | 1.405 | 1.817 | 3.73 | 0.804 |
| XGBoost | Complex | 1.407 | 1.840 | 3.72 | 0.800 |
| LightGBM | Complex | 1.413 | 1.864 | 3.74 | 0.795 |
| CatBoost | Complex | 1.419 | 1.851 | 3.75 | 0.798 |
| Ridge | Baseline | 1.427 | 1.870 | 3.80 | 0.793 |
| Extra trees | Complex | 1.434 | 1.898 | 3.81 | 0.788 |
| Gaussian process | Complex | 1.435 | 1.840 | 3.79 | 0.799 |
| Random forest | Complex | 1.479 | 1.954 | 3.93 | 0.776 |
| Bagged trees | Complex | 1.486 | 1.965 | 3.95 | 0.773 |
| AdaBoost | Complex | 1.569 | 2.077 | 4.17 | 0.747 |
| Decision tree | Baseline | 1.716 | 2.311 | 4.57 | 0.687 |
| Weekday median | Baseline (rule) | 2.399 | 3.371 | 6.50 | 0.330 |
| Weekday mean | Baseline (rule) | 2.425 | 3.348 | 6.53 | 0.339 |
| Weekly naive | Baseline (rule) | 2.619 | 3.816 | 7.04 | 0.139 |

### Reserved test window
| Model | MAE (GWh) | RMSE (GWh) | MAPE (%) | R squared |
|---|---|---|---|---|
| **Greedy ensemble selection (final model)** | 1.380 | 1.712 | 3.32 | 0.799 |
| Ridge (baseline) | 1.475 | 1.907 | 3.56 | 0.751 |
| Weekday mean (baseline) | 2.152 | 2.996 | 5.30 | 0.385 |

The final model cuts the weekday mean error by 36% and the ridge error by 6% on the test year. Its test MAE (1.38 GWh) is close to its validation MAE (1.36 GWh). The 80% prediction interval is the forecast -2.32 to +2.04 GWh, built from the validation errors, and covers 79.2% of test days.

![Test year forecast](reports/figures/07_final_model/01_test_forecast.png)

Further evidence is in the notebooks: Diebold Mariano tests with Newey West variance and Holm correction, Durbin Watson, Ljung Box and Mincer Zarnowitz diagnostics, and errors by weekday and holiday segment (notebook 05 and notebook 07).

## 5. Explainability
Two model agnostic methods, both calling only `predict`, so the whole ensemble is explained and not just one member ([src/lankagrid/models/explain.py](src/lankagrid/models/explain.py)):

* **Global, grouped permutation importance.** The columns of one group of related inputs are shuffled together across days and the rise in error is the importance of the group. On the test year the largest groups are the day of the week (+1.36 GWh), holidays and the New Year window (+0.66 GWh) and the recent level (+0.66 GWh).
* **Local, effect of each group on one forecast.** Each group of the forecast day is replaced by its values on ordinary recent days, and the average change of the forecast is the effect of that group, shown in GWh and in plain language.

![Explanations](reports/figures/07_final_model/02_explanations.png)

## 6. The application
Live at **https://lankagrid-forecast-ngdyzuayjfi2yazwg9ywcb.streamlit.app/** (Streamlit).

| Tab | Content |
|---|---|
| **Forecast** | Pick a day and get the forecast in GWh and MWh, the 80% interval, the comparison with the same weekday last week and last year, the reported value when known, a 60 day chart and a chart of what drove the forecast |
| **Explainability** | What the model relies on overall, measured on the last 365 reported days |
| **Model and results** | The training procedure, the validation table of all candidates and the test year results |
| **About the data** | Source, checks and limitations |

**Inputs.** Forecast day, type of day (ordinary or one of seven holiday types), election day, and a slider that scales the last 28 reported days by up to 20% for what if tests. The app builds the features with the same code as training ([src/lankagrid/serving.py](src/lankagrid/serving.py)).

**Forecast range.** The latest selectable forecast day is two calendar days after the latest trusted observation in the loaded snapshot. The app shows this observation date. If PUCSL reports arrive late or fail the quality rules, the range can stay unchanged. The same weekday last year comparison uses a 52-week lag and is unavailable when that historical target is missing or excluded.

## 7. Deployment
* Platform: Streamlit Community Cloud, deployed from this repository (`main`, entry file `app/streamlit_app.py`, Python 3.12).
* The app reads the model bundle and serving data from its checkout. It validates the live release files and keys cached forecasts by release. Before the first live release, it uses the frozen assessment CSV.
* Streamlit tracks the `main` branch. The refresh workflow publishes data there. The public app still needs a browser check after a serving code change or worker reboot.

## 8. Repository structure
| Path | Content |
|---|---|
| `app/streamlit_app.py` | The application |
| `src/lankagrid/data/` | Download, raw loading, validation, quality checks, calendar and dataset build |
| `src/lankagrid/models/` | Features, split, baselines, tuning spaces, ensembles, benchmark, diagnostics, explanations |
| `src/lankagrid/serving.py` | Loads the saved model and builds forecasts for the app |
| `notebooks/` | Seven notebooks, see below |
| `scripts/` | Command line tools: data download, verification, dataset build, benchmark, deck data |
| `configs/` | Preprocessing and training configuration |
| `data/` | `raw` (archive), `interim`, `processed` (frozen assessment snapshot), `external` (elections and events), `live` (accepted serving release and raw overlay) |
| `models/` | `model.joblib` (final model), `selected_features.json`, `model_comparison.csv` |
| `reports/` | Verification report, benchmark and test results, figures |
| `docs/` | Project plan, data card, data provenance, acquisition log |
| `presentation/` | Five minute slides and the script that builds them from the results |
| `tests/` | Tests for data, models, serving and the refresh pipeline |
| `submission/` | Project report, presentation and source archive |
| `.github/workflows/refresh-pucsl.yml` | Daily refresh, Git publication and dataset reconciliation |

## 9. Notebooks
| # | Notebook | Purpose |
|---|---|---|
| 01 | [01_raw_data_eda](notebooks/01_raw_data_eda.ipynb) | Exploration and verification of the raw PUCSL data |
| 02 | [02_data_preprocessing](notebooks/02_data_preprocessing.ipynb) | Cleaning, flags, gap filling and the processed dataset |
| 03 | [03_processed_data_eda](notebooks/03_processed_data_eda.ipynb) | Patterns in the processed data: weekly, seasonal and holiday effects, events |
| 04 | [04_feature_engineering_and_evaluation](notebooks/04_feature_engineering_and_evaluation.ipynb) | Features, selection and the validation design |
| 05 | [05_model_training_and_selection](notebooks/05_model_training_and_selection.ipynb) | Training and tuning of every model, ensembles, tests, diagnostics and selection (run on Google Colab) |
| 06 | [06_model_experiments](notebooks/06_model_experiments.ipynb) | Experiments on variants of the tuned models (rare day weighting, seed bagging, best trials). Separate from the candidates |
| 07 | [07_final_model_and_test](notebooks/07_final_model_and_test.ipynb) | Final refit, the locked test year, interval, explanations and the saved model |

## 10. Reproducing the work
Use Python 3.12 and the pinned dependencies in [requirements.txt](requirements.txt). On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` or run commands through `.venv\Scripts\python.exe`.

```bash
git clone https://github.com/Dinusha-Ekanayake/LankaGrid-Forecast.git
cd LankaGrid-Forecast
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Run the app locally**
```bash
python -m streamlit run app/streamlit_app.py
```

**Run the tests**
```bash
python -m pytest -q
```

**Rebuild the data** (optional, the processed dataset is already in the repository)
```bash
python scripts/fetch_pucsl_data.py     # download from the PUCSL portal
python scripts/verify_pucsl_data.py    # integrity and cross source checks
python scripts/build_dataset.py --out-dir ./rebuild-output
```

**Retrain** (several hours on a CPU: use Google Colab and the first cell of notebook 05, or the command line)
```bash
python scripts/run_benchmark.py --trials 40 --workers 6 --threads 1
```
Then follow notebook 07 to refit and evaluate the selected model. Its generated bundle is written under `reports/test/`. The app uses the reviewed bundle at `models/model.joblib`.

**Rebuild the slides**
```bash
python scripts/presentation_data.py && cd presentation && npm install && node make_deck.js
```

### Scheduled data refresh

The [refresh workflow](.github/workflows/refresh-pucsl.yml) is enabled with the repository variable `PUCSL_SCHEDULE_ENABLED=true`. It checks PUCSL daily at **08:47 Sri Lanka time** (03:17 UTC). Upstream reporting and GitHub scheduling can affect when new observations appear.

| Manual mode | Behaviour |
|---|---|
| `dry-run` (default) | Fetch, rebuild and validate a candidate, then write a summary and upload diagnostics. |
| `publish` | Publish the validated live paths to the default branch if needed and reconcile the accepted release on Hugging Face. |
| `mirror-only` | Retry the Hugging Face mirror from the latest accepted release on GitHub. |

Use the optional `start` input for earlier backfills and `end` to set the last requested day. Dates use `YYYY-MM-DD`. The default end is yesterday in Colombo, and the normal refresh revisits a rolling 35-day correction window and catches up from the latest trusted date when needed. The candidate checks historical date retention, target freshness and a finite forecast before publication. The report records trusted coverage, source lag, added and revised dates, exclusions and CSV hashes. Raw-only revisions are recorded in the accepted overlay with their provenance.

The publishing job uses repository write permissions. The mirror uses a dataset-scoped `HF_TOKEN` Actions secret. If publication to GitHub succeeds but the mirror fails, run `mirror-only` to reconcile it. Daily refresh updates serving observations. Model training and assessment metrics stay tied to the frozen snapshot.

[Refresh design and operator notes](docs/DAILY_DATA_REFRESH_PLAN.md) | [Successful manual publication](https://github.com/Dinusha-Ekanayake/LankaGrid-Forecast/actions/runs/47672982605)

For a local staged candidate, pass a new or empty directory:

```bash
python scripts/refresh_pucsl.py --stage-dir ./refresh-stage
```

**How to read a run.** Check the candidate summary and `result.json` for the trusted-through date, source lag and validation outcome. A green run with unchanged CSV hashes can mean the source has no new trusted dates. The repository has two distinct snapshots: `data/processed/` supplies the assessment benchmark, while `data/live/` holds the accepted serving CSVs, release manifest and raw overlay.

**How to recover.** When candidate validation fails, inspect the diagnostics artifact and staged fetch manifest before retrying. If the default branch advanced during publication, rerun from its current head so the candidate is rebuilt against the latest accepted data. If only Hugging Face failed, use `mirror-only`. To undo an incorrect published release, restore the affected live paths together, reconcile the mirror and confirm the app shows the restored observation date.

## 11. Testing and quality
* The test suite covers the data checks, the features (including lookahead tests), the split, the ensembles, the diagnostics against statsmodels, the explanations, the scenario inputs and the serving code.
* Seeds are fixed (`configs/training.json`), the dataset hash is stored with the selected features and checked before training, and the hardware and versions of every training run are recorded in `reports/benchmark/benchmark.json`.
* The repository has a regular commit history with conventional commit messages.

## 12. Limitations and future work
* **Horizon.** The project validates the day-ahead forecast with a two-day observation cutoff. A multi day mode would feed forecasts back as inputs and its accuracy would have to be measured first.
* **No weather.** Temperature and rainfall (hydro inflow) are not inputs. They are the first candidates for an improvement.
* **Scope.** The target covers aggregate metered generation from the core plants. It cannot capture unmet demand, regional load or hourly profiles.
* **Unforeseeable events.** Outages, sudden restrictions and policy changes are not in the calendar or in the recent history.
* **Interval.** It assumes the error distribution of future days resembles the validation years.
* **Tuning.** A larger budget, several seeds and nested validation would tighten the estimates.
* **Operations.** Monitor errors and interval coverage as trusted observations arrive. Evaluate and approve retrained models before promotion.

## 13. Licence, citations and acknowledgements
* **Code:** MIT licence ([LICENSE](LICENSE)). **Dataset:** CC BY 4.0, derived from PUCSL data, with credit to PUCSL.
* **Data.** Public Utilities Commission of Sri Lanka, Electricity Dispatch Data portal, https://gendata.pucsl.gov.lk, accessed 4 to 5 December 2026. Coombes, O. G., Hunt, K. and Bloomfield, H. (2026). *SASEA Electricity Demand Data for 2013 to 2025* (v2.0.1). Zenodo. https://doi.org/10.5281/zenodo.24283722
* **Methods.** Bates and Granger (1969), forecast combination. Breiman (1996), stacked regression. Caruana et al. (2004), ensemble selection from libraries of models. Sill et al. (2009), feature weighted linear stacking. Diebold and Mariano (1995), comparing predictive accuracy. Newey and West (1987), covariance estimation. Holm (1979), multiple tests. Mincer and Zarnowitz (1969), forecast evaluation. Akiba et al. (2019), Optuna.
* **Libraries.** pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, the `holidays` package, Matplotlib, Seaborn, pandera, Altair and Streamlit.
