# Data provenance and authenticity

**Primary source:** Public Utilities Commission of Sri Lanka (PUCSL), Electricity Dispatch Data portal:
<https://gendata.pucsl.gov.lk>. The data was downloaded directly from the official API on 4–5 December 2026.

## 1. Who publishes the data

- **PUCSL** is Sri Lanka's statutory regulator for the electricity industry. It was established under the
  Public Utilities Commission of Sri Lanka Act No. 35 of 2002 and regulates electricity under the Sri Lanka
  Electricity Act No. 20 of 2009 (as amended).
- The portal publishes plant-level generation and dispatch data for the national grid, run by the Ceylon
  Electricity Board (CEB).

## 2. How we confirmed the portal is the official source

| Evidence | Detail |
|---|---|
| Official link | The PUCSL website (`https://www.pucsl.gov.lk/`) links to `gendata.pucsl.gov.lk` from its main menu item **"Data Portal"**. A copy of the page was saved on 2026-12-04 (SHA-256 `45a35d03…828cb25e`). |
| Government domain | The portal is a subdomain of `pucsl.gov.lk`. `.gov.lk` is reserved for the Government of Sri Lanka. |
| TLS certificate | `CN=gendata.pucsl.gov.lk`, issued by Let's Encrypt (YR2), valid 2026-11-14 to 2027-02-12. |
| Same API as the official dashboard | The endpoints we use are the ones the portal's own JavaScript calls to draw its charts, found by reading the site's `/_next/static/chunks/*.js`. |
| Independent corroboration | Coombes, Hunt & Bloomfield (2026), *SASEA Electricity Demand Data for 2013–2025*, Zenodo, doi:10.5281/zenodo.24283722, downloaded the same PUCSL API in 2025. Every overlapping 15-minute reading matches our download exactly (section 5). |

## 3. What was downloaded

| Endpoint | Content | Resolution | Coverage | Request size |
|---|---|---|---|---|
| `api/daily-generation-statistics?dateAggregation=day` | Energy (MWh) and available capacity per power plant per day | daily | **2013-01-01 → 2026-12-04** (5,086 days; earlier dates return an empty list) | 1 calendar month |
| `api/actual-system-dispatch?dateAggregation=15min` | Dispatched power (MW) per plant | 15 min | Sample: first week of June, 2018–2026 (used for cross-checking) | 3 UTC days |
| `api/metadata/power-plants` | 83 plants: name, energy type (Coal, Major Hydro, Oil, Wind, Solar, Rooftop Solar (Est.), BESS…) | snapshot | current | — |
| `api/metadata/power-plant-complexes`, `api/metadata/latest-year` | Plant groupings | snapshot | current | — |
| `api/system-unserved-energy` | Monthly unserved energy | monthly | 2013–2026; **every value is `null`**, so it is not used | 1 month |

How the API behaves (worked out by testing; recorded in `docs/data_acquisition_log.md`):
- `daily-generation-statistics`: `from` and `to` are **inclusive** Sri Lanka local dates. `reportDate`
  `YYYY-MM-(D-1)T18:30:00Z` is local midnight of day D.
- `actual-system-dispatch`: `from` and `to` are **UTC** dates, and `to` is **exclusive**. A request with
  `from=X&to=X` returns only one reading.
- Requests that run longer than about 30 s on the server return HTTP 500. That is why requests are split into
  months or 3-day chunks, and why the client halves a range and retries when a request fails.

## 4. How it was downloaded and recorded

```
python scripts/fetch_pucsl_data.py --dispatch-sample   # download (resumable)
python scripts/verify_pucsl_data.py                    # checks + tidy tables + report
```

- **Exact bytes kept:** each response is saved exactly as received, as a plain JSON file you can open
  directly, in `data/raw/pucsl/<endpoint>/<from>_<to>.json`.
- **Manifest:** `data/raw/pucsl/MANIFEST.csv` has one row per request: UTC time, endpoint, date range, full
  URL, HTTP status, byte count, **SHA-256 of the uncompressed response**, record count, file path and note.
  Rows are never deleted. Superseded files and client bugs are marked in the `note` column.
- **Logs:** `logs/pucsl_fetch.log` records every HTTP attempt (status, size, time taken, retries);
  `logs/pucsl_verify.log` records the verification runs.
- **Manual steps:** `docs/data_acquisition_log.md` is a dated record of every manual check.
- **Client behaviour:** it identifies itself with a generic academic User-Agent, waits 1 s between requests,
  retries up to 3 times with back-off, and sends no credentials or personal data.

## 5. Verification results (`reports/data_verification.md`)

| Check | Result |
|---|---|
| **Integrity:** archived files vs manifest SHA-256 | 397 files, **0 mismatches** |
| **Completeness:** daily statistics 2013–2026 | **0 missing calendar days** and **0 duplicate (date, plant) rows** in 185,051 plant-days. (An earlier count of 4,294 duplicates was a bug in our own code, see the acquisition log step 25.) |
| **Cross-source:** PUCSL now vs Zenodo archive (2025) | 1,538 overlapping 15-minute timestamps, 50,754 plant readings: **100 % identical**; national totals 100 % identical |
| **Cross-endpoint:** daily statistics vs 15-minute dispatch, metered firm plants (coal, major hydro, oil) | **2022–2026: within ±5 %** in every year and plant type (most within ±3 %). 2018–2019 dispatch archives are largely empty, and the 2021 sample week has one bad day. |
| **Plausibility** | 2023 = 15.3 TWh and 2024 = 16.4 TWh, about 42–45 GWh/day, in line with Sri Lanka's national electricity generation (~15–17 TWh/yr). Compare with the CEB Statistical Digest before citing exact figures. |

## 6. Known limitations (for the data card)

1. **The data is generation, not consumption.** It records grid-connected generation sent out by each plant:
   it includes transmission and distribution losses, and it cannot see demand that went unmet during load
   shedding (e.g. February–October 2022).
2. **Which plants are counted changes over time.**
   - 2013–2016: only major CEB/IPP plants; totals (≈23–31 GWh/day) are below true national generation.
   - From 2017: wind and solar are added. From 2021–2023: **estimated** mini-hydro and solar categories are added.
   - From 2025: **"Rooftop Solar (Est.)"** is added (2.44 TWh in 2025, 5.87 TWh in 2026). This alone explains
     the rise from about 45 to 52–62 GWh/day. These values are **estimates, not meter readings**.
   - Plant IDs are sometimes renumbered (e.g. 49→50, 61→106).
3. **Data-entry errors** exist, mostly before 2022. Examples: 2016-03-11/12, where one plant reports 12.3 million
   MWh in a day, and runs of zero-total days in 2014, 2016 and 2017. Using a ±30 % band around the 31-day
   median, there are 7–28 anomalous days a year in 2013–2021 and 0–2 a year from 2022.
   The flagged dates are listed in `data/interim/pucsl_anomalous_days.csv`.
4. **Unserved energy** is published as `null` throughout, so load-shedding periods have to be flagged by hand.
5. **15-minute dispatch** misses some solar and wind output and is largely empty in 2018–2019. It is used only
   for cross-checking.

## 7. Third-party dataset (not used for modelling)

`dataset/` holds Zenodo record 10.5281/zenodo.24283722 (v2.0.1, CC BY 4.0), byte-identical to the published
`data.zip` (md5 `cd0c0f96177cf095631566b88d0ecd41`). It is used only as independent corroboration. Its
`daily_agg_LKA_demand.csv` overstates Sri Lankan energy **about 4×**, because the MW→MWh conversion (×0.25) was
never applied. It is not included in git; to reproduce, download `data.zip` from the record and unzip it into
`dataset/data/`.

## 8. Licence and citation

- PUCSL data: published openly by a Government of Sri Lanka regulator. Cite it as: *Public Utilities Commission of
  Sri Lanka, Electricity Dispatch Data portal, https://gendata.pucsl.gov.lk, accessed 4–5 December 2026.*
- Zenodo corroboration data: CC BY 4.0. Cite Coombes, O. G., Hunt, K., & Bloomfield, H. (2026). *SASEA
  Electricity Demand Data for 2013–2025* (v2.0.1). Zenodo. https://doi.org/10.5281/zenodo.24283722
