"""LankaGrid Forecast: day ahead forecast of Sri Lanka's national electricity generation.

Run with: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lankagrid import serving as S  # noqa: E402
from lankagrid.data.calendar_lk import build_calendar  # noqa: E402
from lankagrid.models.config import TrainingConfig  # noqa: E402

HISTORY_DAYS = 60
SOURCE_URL = "https://www.pucsl.gov.lk/"

st.set_page_config(page_title="LankaGrid Forecast", page_icon="⚡", layout="wide")


@st.cache_resource
def get_bundle() -> S.Bundle:
    return S.load_bundle()


@st.cache_data
def get_data() -> pd.DataFrame:
    return S.load_data()


@st.cache_resource
def get_config() -> TrainingConfig:
    return TrainingConfig.from_json(S.CONFIG)


@st.cache_data(show_spinner="Building the forecast")
def get_forecast(_bundle: S.Bundle, model_name: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return S.forecast(_bundle, get_data(), start, end, get_config())


def day_label(day: pd.Timestamp) -> str:
    name = build_calendar(pd.date_range(day, day))["holiday_name"].iloc[0]
    return f"{day:%A %d %B %Y}" + (f", {name}" if name else "")


def change(now: float, before: float) -> str | None:
    if pd.isna(before) or before == 0:
        return None
    return f"{(now - before) / before:+.1%}"


def chart(window: pd.DataFrame, day: pd.Timestamp, band: tuple[float, float] | None) -> alt.Chart:
    frame = window.reset_index(names="date").melt("date", ["actual_gwh", "forecast_gwh"], "series", "gwh")
    frame["series"] = frame["series"].map({"actual_gwh": "Reported", "forecast_gwh": "Forecast"})
    lines = alt.Chart(frame.dropna()).mark_line(point=alt.OverlayMarkDef(size=18)).encode(
        x=alt.X("date:T", title=None), y=alt.Y("gwh:Q", title="GWh per day", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, scale=alt.Scale(range=["#1f6feb", "#d1495b"])),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y"), "series:N", alt.Tooltip("gwh:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"date": [day]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="date:T")
    layers = [lines, rule]
    if band:
        value = window.loc[day, "forecast_gwh"]
        box = pd.DataFrame({"date": [day], "low": [value + band[0]], "high": [value + band[1]]})
        layers.insert(0, alt.Chart(box).mark_errorbar(thickness=2, ticks=True, color="#d1495b").encode(
            x="date:T", y="low:Q", y2="high:Q"))
    return alt.layer(*layers).properties(height=360)


def forecast_page(bundle: S.Bundle) -> None:
    data, cfg = get_data(), get_config()
    first, last = S.forecastable(data, cfg)
    st.caption(f"Data reported up to {S.last_reported(data):%d %B %Y}. Each forecast uses only the data "
               f"available {cfg.features.min_lag} days before the forecast day.")
    picked = st.date_input("Forecast day", value=last.date(), min_value=first.date(), max_value=last.date())
    day = pd.Timestamp(picked)
    start = max(first, day - pd.Timedelta(days=HISTORY_DAYS))
    try:
        window = get_forecast(bundle, bundle.name, start, day)
    except (ValueError, KeyError) as error:
        st.error(f"No forecast for this day: {error}")
        return
    value = float(window.loc[day, "forecast_gwh"])
    actual = window.loc[day, "actual_gwh"]
    reported = window["actual_gwh"]
    week = reported.get(day - pd.Timedelta(days=7))
    year = data["generation_mwh"].get(day - pd.Timedelta(days=364))
    year = year / 1000 if year is not None else None

    st.subheader(day_label(day))
    cols = st.columns(4)
    cols[0].metric("Forecast", f"{value:,.2f} GWh", help=f"{value * 1000:,.0f} MWh")
    cols[1].metric("Same weekday last week", "n/a" if pd.isna(week) else f"{week:,.2f} GWh",
                   change(value, week), delta_color="off")
    cols[2].metric("Same weekday last year", "n/a" if year is None or pd.isna(year) else f"{year:,.2f} GWh",
                   change(value, year), delta_color="off")
    cols[3].metric("Reported", "not yet reported" if pd.isna(actual) else f"{actual:,.2f} GWh",
                   None if pd.isna(actual) else f"error {value - actual:+.2f} GWh", delta_color="off")
    band = bundle.metadata.get("interval_gwh")
    if band:
        level = bundle.metadata.get("interval_level", 0.8)
        st.write(f"{level:.0%} prediction interval: {value + band[0]:,.2f} to {value + band[1]:,.2f} GWh.")
    st.altair_chart(chart(window, day, tuple(band) if band else None), width="stretch")
    errors = (window["forecast_gwh"] - window["actual_gwh"]).abs().dropna()
    if len(errors):
        st.caption(f"Mean absolute error over the {len(errors)} reported days shown: {errors.mean():.2f} GWh.")


def model_page(bundle: S.Bundle) -> None:
    st.subheader(bundle.name)
    meta = bundle.metadata
    if meta.get("description"):
        st.write(meta["description"])
    metrics = meta.get("test_metrics")
    if metrics:
        st.write("Test year results (2025-12-04 to 2026-12-03), evaluated once:")
        st.dataframe(pd.DataFrame(metrics).T.style.format("{:.3f}"), width="stretch")
    st.write(f"Inputs: {len(bundle.features)} features built from past generation and the Sri Lankan "
             "calendar (lags, same weekday levels, holidays, the New Year window, election days).")
    with st.expander("Feature list"):
        st.write(", ".join(bundle.features))


def about_page() -> None:
    st.subheader("About the data")
    st.markdown(f"""
- **Source.** Daily generation reports of the [Public Utilities Commission of Sri Lanka]({SOURCE_URL}),
  one value per day for the whole national grid, in MWh.
- **Checks.** Every daily total was compared with an independent record, and days with incomplete reports,
  implausible values or supply disruptions are flagged and not used for training or scoring.
- **Calendar.** Public holidays come from the `holidays` package, including Poya days and the
  Sinhala and Tamil New Year.
- **Limitations.** The forecast covers total generation, not demand by region. Unannounced events
  (outages, sudden restrictions) cannot be foreseen from past data.
""")


def main() -> None:
    st.title("LankaGrid Forecast")
    st.write("Day ahead forecast of Sri Lanka's national daily electricity generation.")
    try:
        bundle = get_bundle()
    except (FileNotFoundError, TypeError) as error:
        st.warning(f"The forecasting model is not available yet. {error}")
        about_page()
        return
    forecast_tab, model_tab, about_tab = st.tabs(["Forecast", "Model", "About the data"])
    with forecast_tab:
        forecast_page(bundle)
    with model_tab:
        model_page(bundle)
    with about_tab:
        about_page()


main()
