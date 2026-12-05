# External reference data

## `sri_lanka_grid_events.csv`

A hand-curated list of supply-side disruptions: blackouts, load shedding and natural disasters. During these
periods, generation (our target) is **below what consumers wanted**, because supply was cut, not because demand
fell. The preprocessing step uses this list to flag or mask those days, so the model does not learn power cuts
as if they were demand behaviour.

| Column | Meaning |
|---|---|
| `start_date`, `end_date` | Inclusive local dates (Sri Lanka time) |
| `event_type` | `blackout`, `blackout_then_rationing`, `load_shedding`, `natural_disaster` |
| `confidence` | `high` = date confirmed by several sources and visible in the data; `medium` = date approximate or only one source |
| `data_evidence` | What the PUCSL data shows: the % change in the national metered total against the median of the same weekday over the previous 4 weeks, plus coal-unit outages |
| `source_1`, `source_2` | News or official sources (retrieved 2026-12-05) |

How it was built (2026-12-05):
1. Web searches for Sri Lankan blackouts, load shedding and grid disasters, 2013–2026.
2. Each event was checked against the PUCSL daily totals and the plant-level coal data.
3. **Excluded:** a reported late-February 2016 outage. Its exact date was not confirmed, and nothing shows in the
   data on 2016-02-25/26.

**Plant failures** that did not cause power cuts are not listed here. Other plants make up the shortfall, so the
national total still reflects demand. They are detected directly from the plant-level PUCSL data (output and
`available_capacity_mwh`) in preprocessing. Example: the coal units were offline 2023-11-18 → 2024-01-19 with no
drop in the national total.

**Not yet included:** COVID-19 lockdowns. These reduced demand itself rather than supply; they will be added as a
separate demand-side flag, with sources.

## `sri_lanka_elections.csv`

National election days (presidential, parliamentary and island-wide local government). Election dates are
announced weeks in advance, so the model may use them as a known-in-advance feature. Many workplaces close and
generation drops on these days, yet the `holidays` package does not list them as public holidays.

| Column | Meaning |
|---|---|
| `date` | Polling day (Sri Lanka time) |
| `election_type` | `presidential`, `parliamentary` or `local_government` |
| `source` | Official or news source (retrieved 2026-12-05) |

The 2015 to 2020 dates come from the Parliament of Sri Lanka handbook. 2024 and 2025 come from IFES and
PTI reports. No national election after May 2025 was found up to the end of the data (2026-12-03).
