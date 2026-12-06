"""Meaning of every processed column and how it may be used in modelling.

The use column exists to prevent leakage:
  target            what the model predicts
  history           known only after the day ends, so usable as a lag of at least one day
  known in advance  calendar facts, usable for the forecast day itself
  quality label     built with windows that look at later days. Decides which days are trusted
                    as targets, never a model input
  context           event information recorded after the fact. Explains the data, not a model
                    input unless it would really be known at forecast time
"""
from __future__ import annotations

import pandas as pd

from lankagrid.data import build, quality

TARGET, HISTORY, KNOWN, LABEL, CONTEXT = "target", "history", "known in advance", "quality label", "context"
# Energy totals are written as 0 on days without a PUCSL report, so a 0 is only a real zero output on ok days.
NO_REPORT = ". 0 when status is no_data, because no report exists that day"

COLUMNS = {
    "date": ("Calendar day in Sri Lanka time (UTC+05:30)", KNOWN),
    "generation_mwh": ("Daily energy from the metered core sources (coal, major hydro, oil, wind, utility "
                       "solar). Empty when status is not ok", TARGET),
    "generation_filled_mwh": ("generation_mwh with the first 14 days of each gap filled from the same weekday "
                              "1 and 2 weeks earlier. Uses past days only. For lag features, never a target",
                              HISTORY),
    "is_filled": ("True where generation_filled_mwh was filled", HISTORY),
    "status": ("ok or the first quality reason that applies, in the order of the flag columns", LABEL),
    "flag_supply_disruption": ("Blackout, rationing after a blackout, or cyclone day", LABEL),
    "flag_demand_disruption": ("One off demand event, such as a nationwide curfew", LABEL),
    "flag_no_data": ("Core total is zero or blank", LABEL),
    "flag_implausible_value": ("A core plant value was removed as impossible", LABEL),
    "flag_incomplete_report": ("A coal or major hydro plant that reported within 7 days either side is blank",
                               LABEL),
    "flag_unexplained_anomaly": ("Outside the band around the centred rolling median and not a holiday, "
                                 "festival or event day", LABEL),
    "core_raw_mwh": ("Core total before bad days were masked (impossible plant values excluded)" + NO_REPORT,
                     HISTORY),
    "metered_total_mwh": ("Core plus mini hydro and biomass (both reported from 2021-05-06)" + NO_REPORT, HISTORY),
    "all_sources_mwh": ("All PUCSL sources, including estimated solar, estimated mini hydro and the battery"
                        + NO_REPORT, HISTORY),
    "battery_mwh": ("Net daily MWh of the grid battery energy storage system (BESS, 10 MWh capacity). Negative "
                    "when the battery charged more than it discharged that day, as reported by PUCSL. Not part "
                    "of the target" + NO_REPORT, HISTORY),
    "plants_reporting": ("Number of plants with a value that day", HISTORY),
    "firm_plants_missing": ("Active coal or major hydro plants with a blank value that day", LABEL),
    "firm_plants_missing_past": ("Same count, but active means reported in the previous 7 days, so it "
                                 "uses no later day", HISTORY),
    "implausible_core_values": ("Core plant values removed as impossible that day" + NO_REPORT, HISTORY),
    "coal_units_running": ("Norochcholai coal units with output above zero (0 to 3)" + NO_REPORT, HISTORY),
    "year": ("Calendar year", KNOWN), "month": ("Month 1 to 12", KNOWN),
    "day_of_week": ("0 Monday to 6 Sunday", KNOWN), "is_weekend": ("Saturday or Sunday", KNOWN),
    "is_public_holiday": ("Sri Lankan public holiday (holidays package, LK)", KNOWN),
    "holiday_name": ("Holiday names, joined with '; ' when several fall on the same day", KNOWN),
    "is_poya": ("Full moon Poya day", KNOWN),
    "is_special_holiday": ("Special public holiday declared by the government", KNOWN),
    "is_bridge_day": ("Working day with a holiday or weekend on both sides", KNOWN),
    "is_day_before_holiday": ("Day before a public holiday", KNOWN),
    "is_day_after_holiday": ("Day after a public holiday", KNOWN),
    "is_avurudu_period": ("Sinhala and Tamil New Year period (2 days before to 3 days after)", KNOWN),
    "is_vesak_period": ("Vesak Poya with the day before and after", KNOWN),
    "is_year_end_period": ("24 December to 1 January", KNOWN),
    "monsoon_season": ("northeast_monsoon, first_intermonsoon, southwest_monsoon or second_intermonsoon", KNOWN),
    "supply_event_id": ("Event id from sri_lanka_grid_events.csv", CONTEXT),
    "is_supply_disruption": ("Blackout, rationing or cyclone day", CONTEXT),
    "is_load_shedding": ("Scheduled power cut period (2019, 2022), kept in the target with this flag", CONTEXT),
    "demand_event_id": ("Event id from sri_lanka_demand_events.csv", CONTEXT),
    "is_covid_lockdown": ("Island wide COVID 19 lockdown", CONTEXT),
    "is_fuel_crisis_restriction": ("2022 fuel crisis work from home and school closures", CONTEXT),
    "is_curfew": ("Nationwide curfew (9 to 15 May 2022)", CONTEXT),
    "is_demand_disruption": ("One off demand event day, removed from the target", CONTEXT),
}


def describe(column: str) -> tuple[str, str]:
    if column in COLUMNS:
        return COLUMNS[column]
    group = column.removesuffix("_mwh")
    if column.endswith("_mwh") and group in set(quality.SOURCE_GROUPS.values()):
        return f"Daily MWh from source group '{group}'" + NO_REPORT, HISTORY
    raise KeyError(f"no description for column {column!r}")


def data_dictionary(processed: pd.DataFrame) -> pd.DataFrame:
    table = processed.reset_index()
    rows = []
    for col in table.columns:
        meaning, use = describe(col)
        rows.append({"column": col, "dtype": str(table[col].dtype), "use": use, "description": meaning})
    return pd.DataFrame(rows)


assert all(f"flag_{r}" in COLUMNS for r in build.REASONS)
