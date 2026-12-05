# Data acquisition log

A chronological record of every step taken to find, check and download the data.
Automated request-level logs are in `logs/pucsl_fetch.log`. Every saved API response has an entry in
`data/raw/pucsl/MANIFEST.csv`, with its URL, HTTP status, SHA-256 and record count.

Times are Sri Lanka Standard Time (UTC+05:30).

---

## 2026-12-04: Checking the third-party dataset (Zenodo)

| Step | Action | Result |
|---|---|---|
| 1 | Read the Zenodo record `10.5281/zenodo.24283722` through its web page and the API (`/api/records/24283722`) | "SASEA Electricity Demand Data for 2013–2025", v2.0.1, published 2026-11-16, CC BY 4.0. Authors: O. G. Coombes (Imperial College London), K. Hunt (University of Reading), H. Bloomfield. One file, `data.zip`, 16,926,527 bytes, md5 `cd0c0f96177cf095631566b88d0ecd41`. |
| 2 | Downloaded `data.zip` and ran `md5sum` on it | `cd0c0f96177cf095631566b88d0ecd41`: **matches** the checksum Zenodo publishes |
| 3 | Ran `diff -rq` between the extracted zip and the local `dataset/data/` | **All 156 files identical** |
| 4 | Read the Sri Lanka metadata (`raw_LKA_demand.yml`) | Its stated source is PUCSL, `https://gendata.pucsl.gov.lk/api/actual-system-dispatch`, at 15-minute resolution per plant, covering 2023-01-01 to 2025-04-08 |
| 5 | Recomputed daily MWh from `raw_LKA_demand.csv`, using the Zenodo authors' own method (`LKA_pivot.py`, `LKA_clean.py`) | **Defect found:** `daily_agg_LKA_demand.csv` equals the daily sum of 15-minute MW readings, without the ×0.25 conversion to MWh, so every value is about 4× too high. It implies 55.2 TWh for 2023; the correct figure from dispatch is 13.66 TWh. **That file is not used.** |
| 6 | Fetched 2024-06-15 from the live PUCSL API and compared it reading-by-reading with the Zenodo raw file | 97 timestamps, 3,395 matched rows, **100 % identical values**. 194 rows differ only by plant ID (PUCSL renumbered 49→50 and 61→106), with identical totals. |

## 2026-12-04: Finding the official source and what it exposes

| Step | Action | Result |
|---|---|---|
| 7 | Fetched `https://www.pucsl.gov.lk/` (the official PUCSL website) and searched it for links to the data portal | Its main menu has a **"Data Portal"** item linking to `http://gendata.pucsl.gov.lk/`. Saved page SHA-256: `45a35d035832f1ebda10cbcd9f9e68d65a9d010718ad8826b727c494828cb25e` |
| 8 | Inspected the TLS certificate of `gendata.pucsl.gov.lk` | Subject `CN=gendata.pucsl.gov.lk`, issued by Let's Encrypt (YR2), valid 2026-11-14 to 2027-02-12. The DNS name resolves to 34.87.67.134. `.gov.lk` is the Sri Lankan government domain. |
| 9 | Read the portal's front-end JavaScript (`/_next/static/chunks/*.js`) to list the API endpoints it calls | Found `actual-system-dispatch`, `daily-generation-statistics`, `day-ahead-dispatch`, `system-unserved-energy`, `metadata/power-plants`, `metadata/power-plant-complexes`, `metadata/latest-year`, `reservoir/*`, `daily-inflow`, `emission-monitoring-by-plant` and others. These are the same calls the official dashboard makes. |
| 10 | Probed `daily-generation-statistics?dateAggregation=day` | Daily energy (MWh) per plant. A one-month request takes about 15 s. A three-month request returns HTTP 500 (server timeout). **Earliest data: 2013-01-01**; requests for 2010–2012 return `200` with an empty list. |
| 11 | Probed `actual-system-dispatch?dateAggregation=15min` | A 7-day request returns 2.2 MB in about 29 s. A month-long request, and `dateAggregation=day`, both return HTTP 500. The script therefore fetches 15-minute data in 3-day chunks. |
| 12 | Probed `system-unserved-energy` | Monthly unserved energy (MWh); March 2022 returned `null` |
| 13 | Read `metadata/power-plants` | 83 plants, with an energy type for each (Major Hydro, Coal, Oil (CEB/IPP), Wind, Mini Hydro, Solar, **Rooftop Solar (Est.)**, **BESS**, …). Estimated rooftop solar and battery storage are included in the totals; see the verification report. |
| 14 | Quick plausibility check of 15-minute dispatch totals on single days | 2018-01-01 ≈ 15 GWh/day (incomplete); 2019–2025 ≈ 37–42 GWh/day; 2026-06 / 2026-11 ≈ 53–58 GWh/day (the plant list had grown to 38–39 plants, so this needs checking) |

## 2026-12-04/05: Scripted download

| Step | Action | Result |
|---|---|---|
| 15 | 2026-12-05 00:01–00:19 · `python scripts/fetch_pucsl_data.py --dispatch-sample` | 367 requests, all HTTP 200. One connection reset (April 2022 daily statistics) was retried successfully. Daily statistics: 168 monthly files, 2013-01 → 2026-12-04. |
| 16 | Read the log | Found that each 15-minute chunk was missing its last day: `actual-system-dispatch` treats `to` as an **exclusive UTC** instant. The 27 partial files were moved to `data/raw/pucsl/superseded/actual-system-dispatch-partial/`, and their manifest rows were marked `SUPERSEDED` (kept for audit). |
| 17 | Client fix (`exclusive_end=True`; `to` is sent as end + 1 day; the request starts one UTC day before the local week). Unit test added. | — |
| 18 | 2026-12-05 00:20–00:29 · `fetch_pucsl_data.py --dispatch-sample --skip-daily` | 27 new 15-minute files covering complete local days, all HTTP 200 |
| 19 | First verification run | `metadata/latest-year` had been rejected by a client bug: its `{"data":2023}` body is valid. Fixed (`is_json_envelope`), re-fetched at 00:30, and the old rows were annotated in the manifest. |
| 20 | 2026-12-05 00:30 · `python scripts/verify_pucsl_data.py` | 397 files, 0 SHA-256 mismatches. 100 % match with Zenodo on 50,754 readings. Firm plants agree within ±5 % across the two endpoints for 2022–2026. See `reports/data_verification.md`. |
| 21 | Investigated the anomalies | Duplicate rows looked like byte-identical copies (later found to be our own join bug, step 25). Data-entry errors were found (e.g. 2016-03-12, 12.3 million MWh at one plant). The 2025–26 jump comes from the newly reported "Rooftop Solar (Est.)". Unserved energy is `null` for every month. Written up in `docs/DATA_PROVENANCE.md` §6. |
| 22 | 2026-12-05 · Data sufficiency check | About 1,750 clean days 2022+; lag-1 autocorrelation 0.82; Sunday −12.8 %; naive forecasts have 6–7 % MAPE. New problems found: a run of zeros 2019-07-25 → 2019-08-25; 59 days in 2022+ where a coal or major-hydro plant value is blank. |
| 23 | 2026-12-05 · Researched power cuts and grid disruptions (web search) and checked each against the data | `data/external/sri_lanka_grid_events.csv`: 9 events, with sources and the evidence in the data. Every documented blackout shows as a −19 % to −29 % one-day drop; Cyclone Ditwah −42 %; 2022 load shedding −10 % to −24 %. Plant failures detected from the coal-unit data (e.g. 2025-02-10..13 all units at 0 MWh, matching news reports). A reported Feb-2016 outage was excluded as unconfirmed. |
| 24 | 2026-12-05 09:36 · Archive changed from `.json.gz` to plain `.json` so the raw files open directly in an editor and on GitHub | All 397 files were checked against the manifest SHA-256 before conversion (the hash was always taken on the uncompressed bytes), and re-checked afterwards: 0 mismatches. Manifest file paths were updated. Client, loader, verification script and tests now read and write `.json`. |
| 25 | 2026-12-05 10:20 · Bug found while building the plant inventory in notebook 01 | The plant metadata lists plants 38 (Asia Power) and 68 (Rooftop Solar) twice, with different coordinates only. Joining it onto the daily rows doubled those two plants, giving 189,345 rows instead of 185,051 and making the "4,294 duplicates" look real. **PUCSL's daily data has no duplicates.** The loaders now keep one row per plant, fail on conflicting entries and check that the join keeps the row count. Tests added. The verification was re-run: national totals for 2013 to 2026 were slightly too high before (Asia Power in every year, rooftop solar in 2025 and 2026). Hashes, the Zenodo match and the endpoint agreement are unchanged. |
| 26 | 2026-12-05 · Cleaning rules settled | Implausible value rule: negative (not BESS), above 5 times the plant's 90th percentile, or above 1.5 times a full day at capacity where capacity is reliable. 321 of 179,883 values flagged. Demand events added in `data/external/sri_lanka_demand_events.csv` (two COVID lockdowns, the 2022 fuel crisis restrictions) with sources. |
| 27 | 2026-12-05 · Notebook workflow | 01 raw EDA, 02 preprocessing (no EDA), 03 EDA on the processed data, 04 modelling. Notebooks are executed in full before each commit. The default Jupyter kernel `python3` had pointed at another project's venv, so it was repointed to the system Python 3.12. |
| 28 | 2026-12-05 · External review of the preprocessing | Two issues confirmed. (1) Look ahead leakage: the history fill used the same weekday 1 and 2 weeks before **and after**, so 224 target days had their own value inside a 7 day lag. The fill now uses earlier days only (`quality.past_only_fill`). Validation rebuilds the history after changing single target days and confirms no lag 1 to 14 value moves (0 leaks in 300 days, while the old fill leaks on 31). (2) The processed CSV hash was taken on CRLF bytes while Git stores LF. All CSVs are now written with LF and `.gitattributes` fixes line endings, so the recorded SHA-256 matches any checkout. |
| 29 | 2026-12-05 · Preprocessing moved into tested code | `src/lankagrid/data/build.py` (stages, config), `dictionary.py` (meaning and allowed use of each column), `validation.py` (pandera schema and 19 checks), `configs/preprocessing.json`, `scripts/build_dataset.py` (rebuilds the dataset and writes nothing if a check fails). One flag column per quality reason. Notebook 02 adds a reconciliation table and a threshold sensitivity analysis. Columns built with windows that look at later days are labelled as quality labels, never model inputs. |
| 30 | 2026-12-05 · Processed data EDA (notebook 03) | Holiday effects measured against a normal day of the same weekday: Avurudu New Year day -32 %, Vesak -22 %, Poya -15 %, the days around holidays only 0 to -3 %. So the days around holidays were removed from the outlier rule's exemptions, which caught one broken report (2015-06-03, coal and oil reported as zero). Dataset rebuilt: 4,026 target days, 20 of 20 checks pass. **Training window decided: 2017 to 2025, final test on the last 12 months (2025-12-04 to 2026-12-03).** Baseline to beat: mean of the last 4 same weekdays, MAPE 5.3 % on the test period. |
