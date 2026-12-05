"""Sri Lankan calendar context: public holidays, Poya days, festival periods, monsoon seasons."""
from __future__ import annotations

import holidays
import pandas as pd

# Seasons as defined by the Department of Meteorology, Sri Lanka.
MONSOON_BY_MONTH = {
    12: "northeast_monsoon", 1: "northeast_monsoon", 2: "northeast_monsoon",
    3: "first_intermonsoon", 4: "first_intermonsoon",
    5: "southwest_monsoon", 6: "southwest_monsoon", 7: "southwest_monsoon",
    8: "southwest_monsoon", 9: "southwest_monsoon",
    10: "second_intermonsoon", 11: "second_intermonsoon",
}
AVURUDU_DAYS_BEFORE = 2
AVURUDU_DAYS_AFTER = 3


def holiday_table(start: pd.Timestamp, end: pd.Timestamp, strict: bool = True) -> pd.DataFrame:
    """Sri Lankan public holidays (python holidays package, LK) between start and end.

    The package lists Sri Lankan holidays only for years the government has gazetted. With strict=True a
    year without any holiday raises, so a forecast never runs silently without its holiday calendar.
    """
    years = range(start.year, end.year + 1)
    lk = holidays.country_holidays("LK", years=years, language="en_US")
    covered = {d.year for d in lk}
    missing = [y for y in years if y not in covered]
    if strict and missing:
        raise ValueError(f"no Sri Lankan holidays available for {missing}: update the holidays package")
    rows = [{"date": pd.Timestamp(d), "holiday_name": name} for d, name in lk.items()]
    table = pd.DataFrame(rows).sort_values("date")
    return table[(table["date"] >= start) & (table["date"] <= end)].reset_index(drop=True)


def _window(anchor_dates: pd.Series, index: pd.DatetimeIndex, before: int, after: int) -> pd.Series:
    flag = pd.Series(False, index=index)
    for day in anchor_dates:
        flag[(index >= day - pd.Timedelta(days=before)) & (index <= day + pd.Timedelta(days=after))] = True
    return flag


def build_calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per date with Sri Lankan calendar context columns."""
    hol = holiday_table(index.min(), index.max())
    names = hol.set_index("date")["holiday_name"].reindex(index)
    has = names.notna()
    cal = pd.DataFrame(index=index)
    cal["year"] = index.year.astype("int64")
    cal["month"] = index.month.astype("int64")
    cal["day_of_week"] = index.dayofweek.astype("int64")
    cal["is_weekend"] = index.dayofweek >= 5
    cal["is_public_holiday"] = has
    cal["holiday_name"] = names.fillna("")
    # A day can carry several holidays joined by "; ". "Day Following Vesak Full Moon Poya Day" is
    # a public holiday but not a Poya, so only names that start with the Poya name itself count.
    cal["is_poya"] = names.fillna("").str.split("; ").map(
        lambda parts: any(p.endswith("Full Moon Poya Day") and not p.startswith("Day Following") for p in parts))
    cal["is_special_holiday"] = names.str.contains("Special", na=False)

    off = cal["is_weekend"] | cal["is_public_holiday"]
    prev_off, next_off = off.shift(1, fill_value=False), off.shift(-1, fill_value=False)
    cal["is_bridge_day"] = ~off & prev_off & next_off
    cal["is_day_before_holiday"] = ~has & has.shift(-1, fill_value=False)
    cal["is_day_after_holiday"] = ~has & has.shift(1, fill_value=False)

    new_year = hol.loc[hol["holiday_name"].str.contains("Sinhala and Tamil New Year")
                       & ~hol["holiday_name"].str.contains("Day Before"), "date"]
    vesak = hol.loc[hol["holiday_name"].str.contains("Vesak Full Moon Poya Day")
                    & ~hol["holiday_name"].str.contains("Following"), "date"]
    christmas = pd.Series(pd.to_datetime([f"{y}-12-25" for y in range(index.min().year, index.max().year + 1)]))
    cal["is_avurudu_period"] = _window(new_year, index, AVURUDU_DAYS_BEFORE, AVURUDU_DAYS_AFTER)
    cal["is_vesak_period"] = _window(vesak, index, 1, 1)
    cal["is_year_end_period"] = _window(christmas, index, 1, 7)
    cal["monsoon_season"] = index.month.map(MONSOON_BY_MONTH)
    return cal
