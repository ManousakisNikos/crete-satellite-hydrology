import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crete_hydro.fusion import GROUND_VARIABLES
from crete_hydro.ground.quality import screen_ground, summarize_ground, yearly_coverage


def sample(n=3):
    data = pd.DataFrame({"station_id": ["a"] * n, "station_name": ["A"] * n, "datetime": pd.date_range("2026-01-01", periods=n)})
    for variable in GROUND_VARIABLES:
        data[variable] = np.nan
    return data


def test_variable_specific_review_and_preservation():
    data = sample()
    data["water_level"] = [-0.4, 1, 2]
    data["conductivity"] = [0, -1, 20000]
    data["precipitation_sum"] = [0, -2, 0]
    data["water_temperature"] = [0, 52.8, 18]
    original = data.copy(deep=True)
    report = screen_ground(data)
    assert report.loc[report.variable.eq("water_level"), "qa_status"].tolist() == ["no_flag"] * 3
    assert report.loc[report.variable.eq("conductivity"), "qa_status"].tolist() == ["review", "review", "no_flag"]
    assert report.loc[report.variable.eq("precipitation_sum"), "qa_status"].tolist() == ["no_flag", "review", "no_flag"]
    assert report.loc[report.variable.eq("water_temperature"), "qa_status"].tolist() == ["review", "review", "no_flag"]
    pd.testing.assert_frame_equal(data, original)


def test_missing_invalid_and_coverage():
    data = sample()
    data["water_level"] = [None, "bad", 1.0]
    report = screen_ground(data)
    row = summarize_ground(report).query("variable == 'water_level'").iloc[0]
    assert (row["missing"], row["invalid_numeric"], row["no_flag"]) == (1, 1, 1)
    assert yearly_coverage(report).iloc[0]["days_with_values"] == 1


def test_duplicate_day_rejected():
    data = sample()
    data.loc[1, "datetime"] = data.loc[0, "datetime"] + pd.Timedelta(hours=2)
    with pytest.raises(ValueError, match="Multiple records"):
        screen_ground(data)


def test_isolated_jump_without_gap():
    data = sample(50)
    data["water_level"] = np.arange(50, dtype=float)
    data.loc[25, "water_level"] = 1000
    report = screen_ground(data)
    assert "isolated_jump_review" in report.loc[(report.variable == "water_level") & (report.date == data.loc[25, "datetime"]), "qa_reason"].iloc[0]
    data = data.drop(index=24)
    report = screen_ground(data)
    assert "isolated_jump_review" not in report.loc[(report.variable == "water_level") & (report.date == data.loc[25, "datetime"]), "qa_reason"].iloc[0]


def test_zero_scale_and_missing_do_not_create_spikes():
    data = sample(50)
    data["water_level"] = 1.0
    data.loc[20, "water_level"] = 10.0
    data.loc[30, "water_level"] = np.nan
    report = screen_ground(data)
    assert not report.qa_reason.str.contains("isolated_jump_review").any()
