import pandas as pd
import pytest
import json
import shutil

from lankagrid import serving as S
from lankagrid.models.config import TrainingConfig
from lankagrid.data import release


class LastWeek:
    """Stand in for the final model: the same weekday one week earlier."""

    def predict(self, X):
        return X["lag_7"].to_numpy()


@pytest.fixture(scope="module")
def data():
    return S.load_data()


@pytest.fixture(scope="module")
def cfg():
    return TrainingConfig.from_json(S.CONFIG)


def test_new_days_take_their_calendar_and_unknown_generation(data):
    out = S.extend(data, 3)
    new = out.index[-3:]
    assert len(out) == len(data) + 3 and out.index.is_monotonic_increasing
    assert out.loc[new, "generation_mwh"].isna().all()
    assert not out.loc[new, S.F.CONTEXT].any().any()
    assert (out.loc[new, "day_of_week"] == new.dayofweek).all()


def test_forecasts_stop_where_the_data_cut_off_ends(data, cfg):
    first, last = S.forecastable(data, cfg)
    assert last == S.last_reported(data) + pd.Timedelta(days=cfg.features.min_lag)
    bundle = S.Bundle("last week", LastWeek(), ["lag_7"])
    with pytest.raises(ValueError):
        S.forecast(bundle, data, last, last + pd.Timedelta(days=1), cfg)
    with pytest.raises(ValueError):
        S.forecast(bundle, data, first - pd.Timedelta(days=1), first, cfg)


def test_forecast_matches_the_stand_in_model_and_reports_the_actuals(data, cfg):
    _, last = S.forecastable(data, cfg)
    start = last - pd.Timedelta(days=9)
    out = S.forecast(S.Bundle("last week", LastWeek(), ["lag_7"]), data, start, last, cfg)
    assert list(out.index) == list(pd.date_range(start, last))
    reported = out["actual_gwh"].dropna()
    assert len(reported) == 8  # the last two days are after the data ends
    week_before = data["generation_mwh"].shift(7).reindex(reported.index) / 1000
    assert out.loc[reported.index, "forecast_gwh"].round(6).equals(week_before.round(6))


def test_bundle_round_trip_and_clear_error_when_missing(tmp_path):
    path = tmp_path / "model.joblib"
    with pytest.raises(FileNotFoundError, match="notebook 07"):
        S.load_bundle(path)
    S.save_bundle(S.Bundle("last week", LastWeek(), ["lag_7"], {"mae": 1.0}), path)
    assert S.load_bundle(path).metadata == {"mae": 1.0}


def test_live_release_selection_and_corruption(tmp_path):
    live = tmp_path / "live"
    assert S.live_release_key(live) == "frozen"
    assert S.load_release_data("frozen", live).equals(S.load_data())
    live.mkdir()
    with pytest.raises(ValueError, match="manifest"):
        S.live_release_key(live)
    shutil.copyfile(S.DATA, live / release.DATA_FILE)
    shutil.copyfile(S.DATA.parent / release.DICTIONARY_FILE, live / release.DICTIONARY_FILE)
    manifest = release.create_manifest(live, {})
    (live / "release.json").write_text(json.dumps(manifest), encoding="utf-8")
    key = S.live_release_key(live)
    assert S.load_release_data(key, live).equals(S.load_data())
    (live / release.DICTIONARY_FILE).write_text("damaged", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        S.load_release_data(key, live)


def test_streamlit_updates_cached_forecast_for_new_release(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    live = tmp_path / "live"
    live.mkdir()
    shutil.copyfile(S.DATA, live / release.DATA_FILE)
    shutil.copyfile(S.DATA.parent / release.DICTIONARY_FILE, live / release.DICTIONARY_FILE)

    def publish():
        manifest = release.create_manifest(live, {})
        (live / "release.json").write_text(json.dumps(manifest), encoding="utf-8")

    publish()
    key_reader, data_loader = S.live_release_key, S.load_release_data
    monkeypatch.setattr(S, "live_release_key", lambda directory=live: key_reader(directory))
    monkeypatch.setattr(S, "load_release_data", lambda key: data_loader(key, live))
    monkeypatch.setattr(S, "load_bundle", lambda: S.Bundle("last week", LastWeek(), ["lag_7"]))
    monkeypatch.setattr(S, "drivers", lambda *args: pd.Series({"Recent history": 0.1}))
    monkeypatch.setattr(S, "global_importance", lambda *args: pd.DataFrame(
        {"mae_rise_gwh": [0.1]}, index=["Recent history"]))
    app = AppTest.from_file(str(S.ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
    assert not app.exception and not app.error
    original = app.metric[0].value
    data = pd.read_csv(live / release.DATA_FILE)
    data.loc[data["date"] == "2026-11-28", "generation_mwh"] += 1000
    data.loc[data["date"] == "2026-11-28", "core_raw_mwh"] += 1000
    new_row = data.iloc[-1].copy()
    new_row["date"] = "2026-12-04"
    data = pd.concat([data, pd.DataFrame([new_row])], ignore_index=True)
    data.to_csv(live / release.DATA_FILE, index=False, lineterminator="\n")
    publish()
    app.run()
    assert not app.exception and not app.error
    assert app.metric[0].value != original
    assert any("Latest trusted observation: 04 Dec 2026" in caption.value for caption in app.caption)
    assert any("06 Dec 2026" in caption.value for caption in app.caption)


def test_a_scenario_changes_the_inputs_it_names_and_the_forecast_follows(data, cfg):
    _, last = S.forecastable(data, cfg)
    base = S.features_for(data, last, cfg).iloc[-1]
    holiday = S.features_for(data, last, cfg, S.Scenario(holiday="Vesak Poya")).iloc[-1]
    assert str(base["holiday_type"]) != "vesak" and str(holiday["holiday_type"]) == "vesak"
    higher = S.features_for(data, last, cfg, S.Scenario(level_pct=10)).iloc[-1]
    assert higher["lag_2"] == pytest.approx(base["lag_2"] * 1.1) and higher["lag_2_rel"] == pytest.approx(base["lag_2_rel"])
    assert S.features_for(data, last, cfg, S.Scenario(election=True)).iloc[-1]["is_election_day"] == 1
