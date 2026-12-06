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

## `sri_lanka_demand_events.csv`

Periods when demand itself fell for a known reason: COVID-19 lockdowns and travel restrictions, and the 2022
fuel crisis restrictions on offices and schools. Same columns as the grid events file. These days are real
demand, so they stay in the target. They are exempt from the anomaly rule for drops only, because such an
event can lower generation but never raise it. A value far above normal on these days is still flagged.

D04 (travel restrictions, 22 May to 24 June 2021) was added on 2026-12-05 after notebook 04 found unexplained
drops of 20 to 30 percent in late May 2021. Sources: Newsfirst, Ada Derana and OSAC.

D05 (nationwide curfew, 9 to 15 May 2022) was added on 2026-12-06 after the validation errors in notebook 04
were traced to it. Sources: Ada Derana and Reuters (via The Star). A curfew is a one off event that lasts days
and does not recur in a learnable form, so its event type `curfew` is treated like a blackout: the days get
`flag_demand_disruption`, are removed from the target and are filled in the history from earlier weeks.

D06 (Easter Sunday attacks and island-wide curfew, 21 to 23 April 2019) and E10 (Cyclone Ockhi, 30 November
to 2 December 2017, island-wide power failures) were added on the same date so that every one off event found
among the unexplained outliers of notebook 03 is treated by the same rule.

## `pucsl_value_exclusions.csv`

Plant values that the statistical rules cannot detect but that are shown to be wrong. A zero is never evidence on its own:
core plants report zero during maintenance outages and economic shutdowns. Columns: `date`,
`plant_id`, `plant_name`, `reported_mwh`, `reason`, `evidence`. Each listed value is treated as an implausible
value: it is left out of the totals and its day gets `flag_implausible_value`. The build stops with an error if a
listed value does not exist in the archive.

| Date | Plants | Evidence |
|---|---|---|
| 2021-07-19 | KCCP (57), LVPS 3 (34) | A combined report: the day's total is 24 percent above the neighbouring days, LVPS 3 exceeds its physical 24 hour maximum, and several plants report output only on this day. Without the two values the national total matches the neighbouring days |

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
