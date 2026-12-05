# PUCSL data verification report

## 1. Integrity
- Archived files checked: **397**
- SHA-256 hash mismatches: **0**
- Requests not archived (see manifest note): 2
  - api/metadata/latest-year .. status=200 (CLIENT BUG (fixed 2026-12-05): valid scalar body {'data':2023} was rejected; re-fetched and saved in a later row)
  - api/metadata/latest-year .. status=200 (CLIENT BUG (fixed 2026-12-05): valid scalar body {'data':2023} was rejected; re-fetched and saved in a later row)

## 2. Coverage (daily-generation-statistics)
- Range: **2013-01-01 to 2026-12-04**, 5086 days, 0 missing calendar days, 0 duplicate (date, plant) rows
- Plant-days: 185,051; distinct plant IDs: 54; IDs not in current metadata: []
- Negative values: 4; null values: 5168

| year | days | total_TWh | mean_GWh_per_day | median_plants |
|---|---|---|---|---|
| 2013 | 365 | 8.2 | 22.5 | 27.0 |
| 2014 | 365 | 8.39 | 23.0 | 30.0 |
| 2015 | 365 | 11.36 | 31.1 | 29.0 |
| 2016 | 366 | 33.19 | 90.7 | 30.0 |
| 2017 | 365 | 13.08 | 35.8 | 34.0 |
| 2018 | 365 | 14.35 | 39.3 | 34.0 |
| 2019 | 365 | 12.92 | 35.4 | 36.0 |
| 2020 | 366 | 14.01 | 38.3 | 38.0 |
| 2021 | 365 | 13.98 | 38.3 | 44.0 |
| 2022 | 365 | 13.91 | 38.1 | 45.0 |
| 2023 | 365 | 15.34 | 42.0 | 40.0 |
| 2024 | 366 | 16.42 | 44.9 | 42.0 |
| 2025 | 365 | 17.69 | 48.5 | 40.0 |
| 2026 | 338 | 18.19 | 53.8 | 40.0 |

## 3. Composition by energy type (TWh per year)

| year | BESS | Biomass and Waste Heat | Coal | Major Hydro | Mini Hydro (Estimated) | Mini Hydro (Telemetered) | Oil (CEB) | Oil (IPP) | Rooftop Solar (Est.) | Solar | Solar (Estimated) | Wind |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2013 | 0.0 | 0.0 | 0.0 | 6.01 | 0.0 | 0.0 | 1.19 | 1.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2014 | 0.0 | 0.0 | 1.58 | 3.73 | 0.0 | 0.0 | 1.75 | 1.32 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2015 | 0.0 | 0.0 | 4.37 | 4.94 | 0.0 | 0.0 | 1.19 | 0.86 | 0.0 | 0.0 | 0.0 | 0.0 |
| 2016 | 0.0 | 0.0 | 5.62 | 4.27 | 0.0 | 0.0 | 21.76 | 1.52 | 0.0 | 0.0 | 0.0 | 0.01 |
| 2017 | 0.0 | 0.0 | 4.98 | 2.97 | 0.0 | 0.0 | 2.46 | 2.28 | 0.0 | 0.06 | 0.0 | 0.33 |
| 2018 | 0.0 | 0.0 | 4.86 | 5.49 | 0.0 | 0.0 | 1.9 | 1.69 | 0.0 | 0.09 | 0.0 | 0.31 |
| 2019 | 0.0 | 0.0 | 4.78 | 3.42 | 0.0 | 0.0 | 1.93 | 2.43 | 0.0 | 0.08 | 0.0 | 0.28 |
| 2020 | 0.0 | 0.0 | 5.68 | 3.86 | 0.0 | 0.0 | 1.47 | 2.6 | 0.0 | 0.1 | 0.0 | 0.3 |
| 2021 | 0.0 | 0.02 | 5.29 | 5.36 | 0.0 | 0.01 | 1.26 | 1.4 | 0.0 | 0.09 | 0.02 | 0.53 |
| 2022 | 0.0 | 0.07 | 5.19 | 5.38 | 0.0 | 0.0 | 1.36 | 1.13 | 0.0 | 0.09 | 0.0 | 0.69 |
| 2023 | 0.0 | 0.13 | 4.66 | 4.59 | 0.71 | 0.51 | 1.99 | 1.16 | 0.0 | 0.22 | 0.6 | 0.77 |
| 2024 | 0.0 | 0.12 | 5.49 | 5.45 | 0.16 | 1.09 | 1.58 | 0.77 | 0.0 | 0.23 | 0.78 | 0.76 |
| 2025 | 0.0 | 0.1 | 4.89 | 6.33 | 0.18 | 1.07 | 1.42 | 0.8 | 1.22 | 0.25 | 0.69 | 0.74 |
| 2026 | -0.0 | 0.11 | 4.74 | 5.26 | 0.35 | 0.66 | 1.65 | 1.44 | 2.94 | 0.41 | 0.0 | 0.62 |

## 4. Anomalous days (national total outside +/-30 % of its 31-day rolling median)

| year | anomalous_days |
|---|---|
| 2013 | 10 |
| 2014 | 28 |
| 2015 | 15 |
| 2016 | 7 |
| 2017 | 13 |
| 2018 | 4 |
| 2019 | 7 |
| 2020 | 7 |
| 2021 | 21 |
| 2022 | 2 |
| 2023 | 0 |
| 2024 | 1 |
| 2025 | 2 |
| 2026 | 1 |

Largest single plant-day values (data-entry errors are obvious here):

| date | plant_name | energy_type | energy_mwh | available_capacity_mwh |
|---|---|---|---|---|
| 2016-03-12 | Uthuru Janani | Oil (CEB) | 12291900.0 | 1161900.0 |
| 2016-03-11 | Sapu. Station - B | Oil (CEB) | 7163367.0 | 72.0 |
| 2016-03-12 | LVPS 1 | Coal | 621909.0 | 5241900.0 |
| 2014-11-15 | Victoria | Major Hydro | 18822.0 | 210.0 |
| 2014-11-02 | Victoria | Major Hydro | 16655.0 | 140.0 |

## 5. Cross-endpoint check: daily statistics vs 15-min actual dispatch
Compared only on complete local days (96 intervals) and per energy type, so that categories reported by only one endpoint are visible instead of hidden in a national total.

- Complete days compared: 63
- Metered firm plants (Coal, Major Hydro, Oil (CEB), Oil (IPP)), all years: **69%** of year x type cells agree within +/-5.0%
- Metered firm plants, 2022 onward: **100%** of year x type cells agree within +/-5.0% (2018 to 2019 dispatch archives are mostly empty)

| year | energy_type | dispatch_mwh | energy_mwh | diff_% |
|---|---|---|---|---|
| 2018 | (id not in metadata) | 61.0 | 0.0 | nan |
| 2018 | Coal | 30744.0 | 71155.0 | -56.8 |
| 2018 | Major Hydro | 58146.0 | 133932.0 | -56.6 |
| 2018 | Oil (CEB) | 6338.0 | 16069.0 | -60.6 |
| 2018 | Oil (IPP) | 8297.0 | 18486.0 | -55.1 |
| 2018 | Solar | 0.0 | 2013.0 | -100.0 |
| 2018 | Wind | 4716.0 | 13975.0 | -66.3 |
| 2019 | (id not in metadata) | 1272.0 | 0.0 | nan |
| 2019 | Coal | 17783.0 | 125353.0 | -85.8 |
| 2019 | Major Hydro | 6469.0 | 41065.0 | -84.2 |
| 2019 | Oil (CEB) | 8169.0 | 52973.0 | -84.6 |
| 2019 | Oil (IPP) | 11074.0 | 64720.0 | -82.9 |
| 2019 | Solar | 120.0 | 1732.0 | -93.1 |
| 2019 | Wind | 1143.0 | 11965.0 | -90.4 |
| 2020 | (id not in metadata) | 6109.0 | 0.0 | nan |
| 2020 | Coal | 135407.0 | 135586.0 | -0.1 |
| 2020 | Major Hydro | 74846.0 | 75869.0 | -1.3 |
| 2020 | Oil (CEB) | 23828.0 | 23820.0 | 0.0 |
| 2020 | Oil (IPP) | 17910.0 | 17560.0 | 2.0 |
| 2020 | Solar | 1187.0 | 2071.0 | -42.7 |
| 2020 | Wind | 7509.0 | 13435.0 | -44.1 |
| 2021 | (id not in metadata) | 55.0 | 0.0 | nan |
| 2021 | Biomass and Waste Heat | 1286.0 | 514.0 | 150.2 |
| 2021 | Coal | 69865.0 | 74207.0 | -5.9 |
| 2021 | Major Hydro | 156927.0 | 156918.0 | 0.0 |
| 2021 | Mini Hydro (Estimated) | 0.0 | 214.0 | -100.0 |
| 2021 | Mini Hydro (Telemetered) | 12267.0 | 3584.0 | 242.3 |
| 2021 | Oil (CEB) | 694.0 | 8296.0 | -91.6 |
| 2021 | Oil (IPP) | 2875.0 | 8436.0 | -65.9 |
| 2021 | Solar | 1153.0 | 2029.0 | -43.2 |
| 2021 | Solar (Estimated) | 0.0 | 4840.0 | -100.0 |
| 2021 | Wind | 10576.0 | 11257.0 | -6.0 |
| 2022 | (id not in metadata) | 17221.0 | 0.0 | nan |
| 2022 | Biomass and Waste Heat | 702.0 | 1259.0 | -44.2 |
| 2022 | Coal | 120927.0 | 121176.0 | -0.2 |
| 2022 | Major Hydro | 110790.0 | 113500.0 | -2.4 |
| 2022 | Oil (CEB) | 560.0 | 569.0 | -1.6 |
| 2022 | Oil (IPP) | 0.0 | 0.0 | nan |
| 2022 | Solar | 996.0 | 1380.0 | -27.8 |
| 2022 | Wind | 21717.0 | 27122.0 | -19.9 |
| 2023 | (id not in metadata) | 5.0 | 0.0 | nan |
| 2023 | Biomass and Waste Heat | 1794.0 | 3232.0 | -44.5 |
| 2023 | Coal | 115442.0 | 115741.0 | -0.3 |
| 2023 | Major Hydro | 62350.0 | 63604.0 | -2.0 |
| 2023 | Mini Hydro (Estimated) | 0.0 | 19184.0 | -100.0 |
| 2023 | Mini Hydro (Telemetered) | 10680.0 | 9376.0 | 13.9 |
| 2023 | Oil (CEB) | 44438.0 | 44064.0 | 0.8 |
| 2023 | Oil (IPP) | 12053.0 | 11761.0 | 2.5 |
| 2023 | Solar | 1185.0 | 4555.0 | -74.0 |
| 2023 | Solar (Estimated) | 0.0 | 13230.0 | -100.0 |
| 2023 | Wind | 21491.0 | 26495.0 | -18.9 |
| 2024 | (id not in metadata) | 0.0 | 0.0 | nan |
| 2024 | Biomass and Waste Heat | 1830.0 | 1838.0 | -0.4 |
| 2024 | Coal | 91968.0 | 92174.0 | -0.2 |
| 2024 | Major Hydro | 122700.0 | 123996.0 | -1.0 |
| 2024 | Mini Hydro (Estimated) | 0.0 | 2165.0 | -100.0 |
| 2024 | Mini Hydro (Telemetered) | 31544.0 | 30667.0 | 2.9 |
| 2024 | Oil (CEB) | 14026.0 | 13691.0 | 2.4 |
| 2024 | Oil (IPP) | 4017.0 | 3894.0 | 3.2 |
| 2024 | Solar | 3763.0 | 3860.0 | -2.5 |
| 2024 | Solar (Estimated) | 0.0 | 16240.0 | -100.0 |
| 2024 | Wind | 22390.0 | 22278.0 | 0.5 |
| 2025 | (id not in metadata) | 0.0 | 0.0 | nan |
| 2025 | Biomass and Waste Heat | 1494.0 | 1497.0 | -0.2 |
| 2025 | Coal | 111999.0 | 112366.0 | -0.3 |
| 2025 | Major Hydro | 133873.0 | 135105.0 | -0.9 |
| 2025 | Mini Hydro (Estimated) | 0.0 | 2413.0 | -100.0 |
| 2025 | Mini Hydro (Telemetered) | 31214.0 | 30330.0 | 2.9 |
| 2025 | Oil (CEB) | 4961.0 | 4939.0 | 0.4 |
| 2025 | Oil (IPP) | 5040.0 | 4883.0 | 3.2 |
| 2025 | Solar | 4229.0 | 5553.0 | -23.8 |
| 2025 | Solar (Estimated) | 0.0 | 33156.0 | -100.0 |
| 2025 | Wind | 19201.0 | 21106.0 | -9.0 |
| 2026 | (id not in metadata) | 0.0 | 0.0 | nan |
| 2026 | Biomass and Waste Heat | 3204.0 | 3203.0 | 0.0 |
| 2026 | Coal | 115282.0 | 115669.0 | -0.3 |
| 2026 | Major Hydro | 84004.0 | 85019.0 | -1.2 |
| 2026 | Mini Hydro (Estimated) | 0.0 | 5064.0 | -100.0 |
| 2026 | Mini Hydro (Telemetered) | 15388.0 | 15137.0 | 1.7 |
| 2026 | Oil (CEB) | 37452.0 | 36812.0 | 1.7 |
| 2026 | Oil (IPP) | 13216.0 | 12836.0 | 3.0 |
| 2026 | Rooftop Solar (Est.) | 61288.0 | 60497.0 | 1.3 |
| 2026 | Solar | 10031.0 | 11574.0 | -13.3 |
| 2026 | Wind | 25670.0 | 27845.0 | -7.8 |

## 6. Cross-source check: PUCSL (today) vs Zenodo archive (retrieved 2025)
- Overlapping timestamps: 1538; matched (timestamp, plant) rows: 50,754
- Identical plant-level values: **100.00%**; identical national totals per timestamp: **100.00%**
- Differences at plant level come from PUCSL renumbering plant IDs (49 to 50, 61 to 106) since 2025.
