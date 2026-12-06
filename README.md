# LankaGrid Forecast

Day ahead forecast of Sri Lanka's national daily electricity generation, built from the official PUCSL dispatch data.
CM3720 Machine Learning continuous assessment.

| | Link |
|---|---|
| Deployed app | **TO ADD after deployment** |
| Published dataset | https://huggingface.co/datasets/Dinusha-Ekanayake/lankagrid-daily-generation (data card: [docs/DATA_CARD.md](docs/DATA_CARD.md)) |
| Source code | https://github.com/Dinusha-Ekanayake/LankaGrid-Forecast |

## Problem
Generation is scheduled a day ahead (rain fed hydro, coal, oil). The task is to forecast the total generation of
day D in GWh using only data up to day D minus 2, the delay with which reports appear.

## Data
Daily PUCSL generation reports, 2014-04-21 to 2026-12-03 (4,610 days, 4,012 trusted). Days with disruptions or
implausible reports are flagged and not used. See [docs/DATA_CARD.md](docs/DATA_CARD.md) and
[docs/DATA_PROVENANCE.md](docs/DATA_PROVENANCE.md).

## Model
24 selected calendar and history features, a ratio target, five expanding validation folds (2021 to 2025) and a
locked test year. Nine complex models (random forest, extra trees, bagged trees, AdaBoost, XGBoost, LightGBM,
CatBoost, SVR, Gaussian process) were tuned with Optuna (40 trials each) and combined. The final model is chosen by
a fixed rule among complex models: **greedy ensemble selection of the tuned models** (validation MAE 1.36 GWh,
44% below the weekday mean baseline of 2.43 GWh). Ridge, a single decision tree and rule based forecasts are
baselines only. Explanations: grouped permutation importance and per day drivers in GWh.

## Repository
| Path | Content |
|---|---|
| `notebooks/01` to `03` | raw EDA, preprocessing, processed EDA |
| `notebooks/04` | feature engineering and evaluation design |
| `notebooks/05` | model training, tuning and selection |
| `notebooks/06` | experiments on variants of the tuned models |
| `src/lankagrid/` | data preparation, features, models, ensembles, diagnostics, explanations, serving |
| `app/streamlit_app.py` | the application |
| `scripts/` | data download, dataset build, benchmark run |
| `presentation/` | slides and the script that builds them |
| `tests/` | unit tests (`pytest`) |

## Setup and run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                            # optional
streamlit run app/streamlit_app.py
```
Training runs on Google Colab (see the first cell of notebook 05). The app loads `models/model.joblib`.

## Limitations
National total only, no weather inputs, and unannounced outages cannot be foreseen. The data is generation, not demand.

## Acknowledgements and citations
PUCSL (data), Coombes, Hunt and Bloomfield 2026 (Zenodo, cross check), the `holidays`, scikit-learn, XGBoost,
LightGBM, CatBoost, Optuna, statsmodels and Streamlit libraries.
