# LankaGrid Forecast

**Day ahead forecasting of Sri Lanka's national electricity generation with an ensemble of tuned machine learning models, deployed as a public web application.**

CM3720 Machine Learning, continuous assessment. Individual project by Dinusha Ekanayake.

| Deliverable | Link |
|---|---|
| **Deployed application** | **https://lankagrid-forecast-ngdyzuayjfi2yazwg9ywcb.streamlit.app/** |
| **Source code (public GitHub repository)** | https://github.com/Dinusha-Ekanayake/LankaGrid-Forecast |
| **Published dataset (Hugging Face)** | https://huggingface.co/datasets/Dinusha-Ekanayake/lankagrid-daily-generation |
| Dataset card | [docs/DATA_CARD.md](docs/DATA_CARD.md) |
| Presentation slides | [presentation/](presentation/) |

## Results at a glance

| | |
|---|---|
| **Task** | Forecast the national generation of day D (GWh) using only data up to day D minus 2 |
| **Final model** | Greedy ensemble selection (Caruana et al., 2004) over nine tuned complex models, chosen by a fixed rule on validation data |
| **Validation (5 expanding years, 2021 to 2025)** | MAE **1.364 GWh**, 44% lower than the weekday mean baseline (2.425 GWh) |
| **Locked test year (2025-12-11 to 2026-12-03, 356 trusted days, scored once)** | MAE **1.38 GWh**, RMSE 1.71 GWh, MAPE 3.3%, R squared 0.80 |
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

The task is a **day ahead regression**: predict the national daily generation in GWh. Reports on PUCSL's portal appear with a delay, so a forecast for day D may use data up to **D minus 2** only. This cutoff is enforced in the features and in the evaluation, so no future information leaks into the results.

## 2. Dataset
| | |
|---|---|
| **Source** | Public Utilities Commission of Sri Lanka (PUCSL), Electricity Dispatch Data portal, https://gendata.pucsl.gov.lk |
| **Coverage** | 2014-04-21 to 2026-12-03, one row per calendar day |
| **Size** | 4,610 days and 52 columns, of which 4,012 days carry a trusted target |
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

**Validation design.** Five expanding folds with validation years 2021 to 2025, never shuffled. The last year (**2025-12-04 to 2026-12-03**) is locked and used once. Development data are the trusted days from 2017-01-01 to 2025-11-26.

**Models (notebook 05).** Following the assignment, simple models are baselines only:

| Role | Models |
|---|---|
| Baselines | Weekly naive, weekday mean, weekday median, ridge regression, a single decision tree |
| Complex models (tuned) | Random forest, extra trees, bagged trees, AdaBoost, XGBoost, LightGBM, CatBoost, support vector regression, Gaussian process regression |
| Ensembles | Equal weight average, inverse error weighted average, stacking (Breiman, 1996), **greedy ensemble selection (Caruana et al., 2004)** and special day stacking (Sill et al., 2009) |

**Hyperparameter tuning.** Optuna with the TPE sampler (fixed seed, 10 random start trials), **40 trials per model** (the Gaussian process kernels are enumerated), objective the mean validation MAE over the five folds, median pruning of weak trials after two folds. Every model has the same features, folds and budget. Every learned ensemble weight comes from out of sample forecasts of time ordered splits of the training days only.

**Model selection.** `evaluate.select_model(..., min_rank=3)`: the lowest mean validation MAE among complex models, and a simpler model wins when the difference is within one standard error. Ridge, the decision tree and the rule based forecasts can never be selected. The rule picked **greedy ensemble selection**. Its final weights are extra trees 0.44, SVR 0.42, Gaussian process 0.08 and LightGBM 0.06 (the five other members receive zero weight and are not stored in the deployed model, which leaves every forecast unchanged).

**Evaluation integrity.** The test year was read only after the model was fixed. Two disclosures: (1) a short dry run of notebook 07 on a two model stand-in read the test year before the final run, and nothing was selected or tuned from it. (2) Tuning and model selection share the five validation years, so validation scores are slightly optimistic, which is why the locked test year is the headline result. The 40 trial budget is modest for boosted models.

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

### Locked test year (scored once)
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

**Forecast range.** The data end on 2026-12-03 and a forecast needs data from two days earlier, so the latest selectable day is 2026-12-05. This follows the validated setting of the model: longer horizons would need the model's own forecasts as inputs and are not validated (see future work).

## 7. Deployment
* Platform: Streamlit Community Cloud, deployed from this repository (`main`, entry file `app/streamlit_app.py`, Python 3.12).
* The model (`models/model.joblib`, 74 MB), the processed data and the configuration are in the repository, so the app has no external dependency at run time.
* Pushing to `main` redeploys the app.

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
| `data/` | `raw` (archive), `interim`, `processed` (published dataset), `external` (elections, events) |
| `models/` | `model.joblib` (final model), `selected_features.json`, `model_comparison.csv` |
| `reports/` | Verification report, benchmark and test results, figures |
| `docs/` | Project plan, data card, data provenance, acquisition log |
| `presentation/` | Five minute slides and the script that builds them from the results |
| `tests/` | 165 unit tests |

## 9. Notebooks
| # | Notebook | Purpose |
|---|---|---|
| 01 | `01_raw_data_eda` | Exploration and verification of the raw PUCSL data |
| 02 | `02_data_preprocessing` | Cleaning, flags, gap filling and the processed dataset |
| 03 | `03_processed_data_eda` | Patterns in the processed data: weekly, seasonal and holiday effects, events |
| 04 | `04_feature_engineering_and_evaluation` | Features, selection and the validation design |
| 05 | `05_model_training_and_selection` | Training and tuning of every model, ensembles, tests, diagnostics and selection (run on Google Colab) |
| 06 | `06_model_experiments` | Experiments on variants of the tuned models (rare day weighting, seed bagging, best trials). Separate from the candidates |
| 07 | `07_final_model_and_test` | Final refit, the locked test year, interval, explanations and the saved model |

## 10. Reproducing the work
Python 3.12 is used. Versions are pinned in `requirements.txt`.

```bash
git clone https://github.com/Dinusha-Ekanayake/LankaGrid-Forecast.git
cd LankaGrid-Forecast
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Run the app locally**
```bash
streamlit run app/streamlit_app.py
```

**Run the tests**
```bash
pytest -q
```

**Rebuild the data** (optional, the processed dataset is already in the repository)
```bash
python scripts/fetch_pucsl_data.py     # download from the PUCSL portal
python scripts/verify_pucsl_data.py    # integrity and cross source checks
python scripts/build_dataset.py        # data/processed/
```

**Retrain** (several hours on a CPU: use Google Colab and the first cell of notebook 05, or the command line)
```bash
python scripts/run_benchmark.py --trials 40 --workers 6 --threads 1
```
Then run notebook 07 to refit the selected model, score the test year and save `models/model.joblib`.

**Rebuild the slides**
```bash
python scripts/presentation_data.py && cd presentation && npm install && node make_deck.js
```

### Scheduled data refresh

The PUCSL refresh workflow is prepared in `.github/workflows/refresh-pucsl.yml`. Its schedule remains disabled until the repository variable `PUCSL_SCHEDULE_ENABLED` is set to `true`. A manual run defaults to dry-run, which builds and validates a candidate without publishing. The publish mode commits the validated live snapshot and mirrors it to Hugging Face. Mirror-only retries the latest accepted release. Publishing requires repository write permissions and a dataset-scoped `HF_TOKEN` Actions secret. The frozen training data and trained model remain available for reproducibility.

## 11. Testing and quality
* 165 unit tests cover the data checks, the features (including lookahead tests), the split, the ensembles, the diagnostics against statsmodels, the explanations, the scenario inputs and the serving code.
* Seeds are fixed (`configs/training.json`), the dataset hash is stored with the selected features and checked before training, and the hardware and versions of every training run are recorded in `reports/benchmark/benchmark.json`.
* The repository has a regular commit history with conventional commit messages.

## 12. Limitations and future work
* **Horizon.** Only two days ahead is validated. A multi day mode would feed forecasts back as inputs and its accuracy would have to be measured first.
* **No weather.** Temperature and rainfall (hydro inflow) are not inputs. They are the first candidates for an improvement.
* **Scope.** National total of generation, not demand, regional load or hourly profiles. Load shedding hides unmet demand.
* **Unforeseeable events.** Outages, sudden restrictions and policy changes are not in the calendar or in the recent history.
* **Interval.** It assumes the error distribution of future days resembles the validation years.
* **Tuning.** A larger budget, several seeds and nested validation would tighten the estimates.
* **Operations.** Monitoring of live errors and scheduled retraining when new PUCSL reports arrive.

## 13. Licence, citations and acknowledgements
* **Code:** MIT licence ([LICENSE](LICENSE)). **Dataset:** CC BY 4.0, derived from PUCSL data, with credit to PUCSL.
* **Data.** Public Utilities Commission of Sri Lanka, Electricity Dispatch Data portal, https://gendata.pucsl.gov.lk, accessed 4 to 5 December 2026. Coombes, O. G., Hunt, K. and Bloomfield, H. (2026). *SASEA Electricity Demand Data for 2013 to 2025* (v2.0.1). Zenodo. https://doi.org/10.5281/zenodo.24283722
* **Methods.** Bates and Granger (1969), forecast combination. Breiman (1996), stacked regression. Caruana et al. (2004), ensemble selection from libraries of models. Sill et al. (2009), feature weighted linear stacking. Diebold and Mariano (1995), comparing predictive accuracy. Newey and West (1987), covariance estimation. Holm (1979), multiple tests. Mincer and Zarnowitz (1969), forecast evaluation. Akiba et al. (2019), Optuna.
* **Libraries.** pandas, NumPy, SciPy, statsmodels, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, the `holidays` package, Matplotlib, Seaborn, pandera, Altair and Streamlit.
