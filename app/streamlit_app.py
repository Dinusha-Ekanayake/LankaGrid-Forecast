"""LankaGrid Forecast: day ahead forecast of Sri Lanka's national electricity generation.

Run with: streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from importlib import reload
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lankagrid import serving as S  # noqa: E402
from lankagrid.models import explain as X  # noqa: E402
from lankagrid.models.config import TrainingConfig  # noqa: E402

# Streamlit can rerun the updated entry point in a worker that still has the
# pre-refresh serving module loaded. Refresh that module before using its API.
if not hasattr(S, "live_release_key"):
    S = reload(S)

HISTORY_DAYS = 60
BLUE, RED, TEAL, AMBER = "#1f6feb", "#d1495b", "#16837A", "#F0A202"
ORDINARY = "As in the calendar"

st.set_page_config(page_title="LankaGrid Forecast", page_icon="⚡", layout="wide")


@st.cache_resource
def get_bundle() -> S.Bundle:
    return S.load_bundle()


@st.cache_data
def get_data(release_key: str) -> pd.DataFrame:
    return S.load_release_data(release_key)


@st.cache_resource
def get_config() -> TrainingConfig:
    return TrainingConfig.from_json(S.CONFIG)


@st.cache_data(show_spinner="Building the forecast")
def run_forecast(_bundle: S.Bundle, name: str, release_key: str, _data: pd.DataFrame,
                 day: pd.Timestamp, scenario: S.Scenario):
    start = max(S.forecastable(_data, get_config())[0], day - pd.Timedelta(days=HISTORY_DAYS))
    window = S.forecast(_bundle, _data, start, day, get_config(), scenario)
    return window, S.drivers(_bundle, _data, day, get_config(), scenario)


@st.cache_data(show_spinner="Measuring which inputs the model relies on")
def run_importance(_bundle: S.Bundle, name: str, release_key: str, _data: pd.DataFrame) -> pd.DataFrame:
    return S.global_importance(_bundle, _data, get_config())


@st.cache_data
def comparison_table() -> pd.DataFrame | None:
    path = ROOT / "models" / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


def bar(series: pd.Series, title: str, signed: bool) -> alt.Chart:
    frame = series.rename("gwh").rename_axis("group").reset_index()
    colour = (alt.condition(alt.datum.gwh > 0, alt.value(TEAL), alt.value(RED)) if signed else alt.value(TEAL))
    return alt.Chart(frame).mark_bar().encode(
        y=alt.Y("group:N", sort=None, title=None), x=alt.X("gwh:Q", title=title), color=colour,
        tooltip=["group", alt.Tooltip("gwh:Q", format="+.2f" if signed else ".2f")]).properties(height=300)


def trend(window: pd.DataFrame, day: pd.Timestamp, band: list[float] | None) -> alt.Chart:
    frame = window.reset_index(names="date").melt("date", ["actual_gwh", "forecast_gwh"], "series", "gwh")
    frame["series"] = frame["series"].map({"actual_gwh": "Reported", "forecast_gwh": "Forecast"})
    date_axis = alt.X("date:T", title="Date", axis=alt.Axis(format="%d %b", tickCount=6, labelAngle=0))
    generation_axis = alt.Axis(title="Generation (GWh per day)", domain=True, ticks=True, titlePadding=10)
    lines = alt.Chart(frame.dropna()).mark_line(point=alt.OverlayMarkDef(size=18)).encode(
        x=date_axis, y=alt.Y("gwh:Q", axis=generation_axis, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None, scale=alt.Scale(range=[BLUE, RED])),
        tooltip=[alt.Tooltip("date:T", format="%a %d %b %Y"), "series:N", alt.Tooltip("gwh:Q", format=".2f")])
    layers = [lines, alt.Chart(pd.DataFrame({"date": [day]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x=date_axis)]
    if band:
        value = window.loc[day, "forecast_gwh"]
        box = pd.DataFrame({"date": [day], "low": [value + band[0]], "high": [value + band[1]]})
        layers.insert(0, alt.Chart(box).mark_errorbar(thickness=2, ticks=True, color=RED).encode(
            x=date_axis, y=alt.Y("low:Q", axis=generation_axis), y2="high:Q"))
    return alt.layer(*layers).properties(height=340, padding={"left": 10, "right": 8, "top": 8, "bottom": 16})


def change(now: float, before: float) -> str | None:
    return None if pd.isna(before) or before == 0 else f"{(now - before) / before:+.1%}"


def observation_note(data: pd.DataFrame, day: pd.Timestamp) -> str:
    if day > data.index.max():
        return f"Latest date in this dataset: {data.index.max():%d %b %Y}."
    if day not in data.index:
        return f"No dataset row for {day:%d %b %Y}."
    reason = str(data.at[day, "status"]).replace("_", " ")
    return f"{day:%d %b %Y}: {reason}."


def sidebar(first: pd.Timestamp, last: pd.Timestamp) -> tuple[pd.Timestamp, S.Scenario]:
    st.sidebar.header("Inputs")
    day = pd.Timestamp(st.sidebar.date_input("Forecast day", value=last.date(), min_value=first.date(), max_value=last.date()))
    st.sidebar.caption(f"Forecasts are available from {first:%d %b %Y} to {last:%d %b %Y}.")
    with st.sidebar.expander("What if? Change the assumptions", expanded=True):
        holiday = st.selectbox("Type of day", [ORDINARY, *S.HOLIDAYS], help="Override the holiday calendar for the forecast day.")
        election = st.checkbox("Election day")
        level = st.slider("Recent generation level (%)", -20, 20, 0, help="Scale the last 28 reported days, for example to test a demand surge or a drop.")
    return day, S.Scenario(None if holiday == ORDINARY else holiday, election, float(level))


def forecast_tab(bundle: S.Bundle, data: pd.DataFrame, release_key: str, day: pd.Timestamp, scenario: S.Scenario) -> None:
    try:
        window, drivers = run_forecast(bundle, bundle.name, release_key, data, day, scenario)
    except (ValueError, KeyError) as error:
        st.error(f"No forecast for this day: {error}")
        return
    value, actual = float(window.loc[day, "forecast_gwh"]), window.loc[day, "actual_gwh"]
    week = data["generation_mwh"].get(day - pd.Timedelta(days=7), float("nan")) / 1000
    year = data["generation_mwh"].get(day - pd.Timedelta(days=364), float("nan")) / 1000
    st.subheader(f"{day:%A %d %B %Y}")
    if scenario != S.Scenario():
        st.info("This forecast uses your changed assumptions. Reset them in the sidebar for the calendar forecast.")
    cols = st.columns(4)
    cols[0].metric("Forecast", f"{value:,.2f} GWh", help=f"{value * 1000:,.0f} MWh")
    cols[1].metric("Same weekday last week", "n/a" if pd.isna(week) else f"{week:,.2f} GWh", change(value, week), delta_color="off")
    cols[2].metric("Same weekday last year", "Unavailable" if pd.isna(year) else f"{year:,.2f} GWh", change(value, year), delta_color="off")
    cols[3].metric("Reported", "Unavailable" if pd.isna(actual) else f"{actual:,.2f} GWh",
                   None if pd.isna(actual) else f"error {value - actual:+.2f} GWh", delta_color="off")
    if pd.isna(week):
        cols[1].caption(observation_note(data, day - pd.Timedelta(days=7)))
    if pd.isna(year):
        cols[2].caption(observation_note(data, day - pd.Timedelta(weeks=52)))
    if pd.isna(actual):
        cols[3].caption(observation_note(data, day))
    band = bundle.metadata.get("interval_gwh")
    if band:
        st.write(f"**{bundle.metadata.get('interval_level', 0.8):.0%} prediction interval:** {value + band[0]:,.2f} to {value + band[1]:,.2f} GWh.")
    st.altair_chart(trend(window, day, band), width="stretch")
    st.markdown("#### Why this forecast?")
    left, right = st.columns([3, 2])
    left.altair_chart(bar(drivers, "Effect on the forecast (GWh) against an ordinary day", True), width="stretch")
    right.markdown("\n".join(f"- {line}" for line in X.describe(drivers, top=4)))
    right.caption("Each group of inputs is swapped for its values on ordinary recent days. The change in the forecast is that group's effect.")


def explain_tab(bundle: S.Bundle, data: pd.DataFrame, release_key: str) -> None:
    st.subheader("What the model relies on")
    st.write("The inputs are shuffled in groups across the last 365 reported days. The more the error rises, the more the model relies on that group.")
    table = run_importance(bundle, bundle.name, release_key, data)
    st.altair_chart(bar(table["mae_rise_gwh"], "Rise in mean absolute error when shuffled (GWh)", False), width="stretch")
    st.caption(f"Baseline error on these days: {table.attrs.get('base_mae_gwh', float('nan')):.2f} GWh. Both explanations call only the model's predict, so they describe the whole ensemble.")
    with st.expander("Input groups"):
        for name, cols in X.groups_for(bundle.features).items():
            st.markdown(f"**{name}:** {', '.join(cols)}")


def model_tab(bundle: S.Bundle) -> None:
    st.subheader(bundle.name)
    st.write(bundle.metadata.get("description", "A combination of tuned tree, kernel and boosting models."))
    st.markdown("**Training procedure.** 24 selected inputs, a target expressed as the ratio to the recent level, five time ordered "
                "validation years (2021 to 2025), 40 Optuna trials per model with early stopping of weak trials, the final model chosen by a "
                "fixed rule, and a locked test year used once.")
    table = comparison_table()
    if table is not None:
        st.markdown("**Validation results of all candidates** (mean over the five years, GWh unless stated).")
        st.dataframe(table.drop(columns="skill").rename(columns={"model": "Model", "rank": "Complexity", "MAPE": "MAPE %"}),
                     hide_index=True, width="stretch")
    test = bundle.metadata.get("test_metrics")
    if test:
        st.markdown("**Test year (2025-12-04 to 2026-12-03), evaluated once.**")
        st.dataframe(pd.DataFrame(test).T.style.format("{:.3f}"), width="stretch")


def about_tab() -> None:
    st.subheader("About the data")
    st.markdown("""
- **Source.** Daily generation reports of the [Public Utilities Commission of Sri Lanka](https://www.pucsl.gov.lk/), one value per day for the national grid, in MWh.
- **Checks.** Daily totals were compared with an independent record. Days with incomplete reports, implausible values or supply disruptions are flagged and not used for training or scoring.
- **Calendar.** Public holidays come from the `holidays` package, including Poya days and the Sinhala and Tamil New Year.
- **Limitations.** National total only. No weather inputs. Unannounced outages and restrictions cannot be foreseen from past data.
""")


def main() -> None:
    st.title("LankaGrid Forecast")
    st.write("Day ahead forecast of Sri Lanka's national daily electricity generation.")
    try:
        bundle = get_bundle()
    except (FileNotFoundError, TypeError) as error:
        st.warning(f"The forecasting model is not available yet. {error}")
        about_tab()
        return
    try:
        release_key = S.live_release_key()
        data = get_data(release_key)
    except (ValueError, OSError) as error:
        st.error(f"Cannot load the live dataset: {error}")
        return
    st.caption(f"Latest trusted observation: {S.last_reported(data):%d %b %Y}")
    first, last = S.forecastable(data, get_config())
    day, scenario = sidebar(first, last)
    tabs = st.tabs(["Forecast", "Explainability", "Model and results", "About the data"])
    with tabs[0]:
        forecast_tab(bundle, data, release_key, day, scenario)
    with tabs[1]:
        explain_tab(bundle, data, release_key)
    with tabs[2]:
        model_tab(bundle)
    with tabs[3]:
        about_tab()


main()
