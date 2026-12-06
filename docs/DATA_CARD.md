---
license: cc-by-4.0
language: [en]
pretty_name: LankaGrid daily national electricity generation (Sri Lanka)
size_categories: [1K<n<10K]
task_categories: [time-series-forecasting, tabular-regression]
---

# LankaGrid: Sri Lanka Daily National Electricity Generation (PUCSL, 2014 to 2026)

## Summary
One row per calendar day from 2014-04-21 to 2026-12-03 (4,610 rows, 4,012 with a trusted target), built from the
official dispatch reports of the Public Utilities Commission of Sri Lanka (PUCSL). Intended for day ahead forecasting
of national generation.

## Source
PUCSL Electricity Dispatch Data portal, https://gendata.pucsl.gov.lk, accessed 4 to 5 December 2026. Daily totals
were cross checked against an independent record (SASEA Electricity Demand Data, Coombes, Hunt and Bloomfield, 2026,
Zenodo, CC BY 4.0, https://doi.org/10.5281/zenodo.24283722). Public holidays come from the `holidays` Python package.

## Files
- `lka_daily_generation.csv`: the processed daily table (this card's main file).
- `data_dictionary.csv`: every column with its type, role (target, history, known in advance) and description.

## Key columns
`date`; `generation_mwh` (target: daily energy of the metered core sources, empty when the day is not trusted);
`generation_filled_mwh`; `status` and `flag_*` (why a day is excluded); per source MWh (`coal_mwh`,
`major_hydro_mwh`, `oil_mwh`, `solar_mwh`, `wind_mwh`, ...); calendar columns (`is_public_holiday`, `holiday_name`,
`is_poya`, `is_bridge_day`, ...). All 52 columns are described in `data_dictionary.csv`.

## Known limitations
1. The data is generation, not consumption. It includes network losses and cannot see demand left unmet during load
   shedding (for example February to October 2022).
2. Which plants are counted changes over time. Wind and solar enter from 2017, estimated mini hydro and solar from
   2021 to 2023, and estimated rooftop solar from 2025. The estimates are not meter readings.
3. Data entry errors exist, mostly before 2022. Such days are flagged and carry no target (598 of 4,610 days).
4. Weather is not included.

## Licence and citation
This processed dataset (cleaning, flags, calendar columns and data dictionary) is released under CC BY 4.0. The
underlying generation figures come from the Public Utilities Commission of Sri Lanka (PUCSL), which publishes them
openly, so please credit PUCSL as the source. Cite: Public Utilities Commission of Sri Lanka, Electricity Dispatch
Data portal, https://gendata.pucsl.gov.lk, accessed 4 to 5 December 2026. Processing code:
https://github.com/Dinusha-Ekanayake/LankaGrid-Forecast
