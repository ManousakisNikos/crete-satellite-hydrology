import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crete_hydro.satellite.history_validation import (
    KEYS, coverage_status, expected_s2_keys
)
from crete_hydro.satellite.sentinel2_api import classify_cloud_priority


@pytest.mark.parametrize("probability", [None, float("nan"), -0.1, 1.1])
def test_invalid_cloud_probability(probability):
    assert classify_cloud_priority("clear_candidate", probability) == "review_cloud_or_unknown"


def test_cloud_threshold():
    assert classify_cloud_priority("clear_candidate", 0.19) == "preliminary_clear"
    assert classify_cloud_priority("clear_candidate", 0.20) == "review_high_probability"
    assert classify_cloud_priority("cloud_detected", 0.01) == "review_cloud_or_unknown"


def test_coverage():
    acquisitions = pd.DataFrame([{
        "bbox_id": "bbox_01",
        "first_datetime": "2018-06-02T08:55:49Z",
        "platform": "sentinel-2b",
        "absolute_orbit": 6468
    }])

    stations = pd.DataFrame({"station_id": ["api:1", "api:2"]})
    expected = expected_s2_keys(acquisitions, stations)
    data = pd.DataFrame(sorted(expected), columns=KEYS)

    assert len(expected) == 2
    assert coverage_status(expected, data, data)["complete"]

    wrong = data.copy()
    wrong.loc[0, "image_file"] = "wrong.tif"
    result = coverage_status(expected, wrong, data)

    assert not result["complete"]
    assert result["missing_satellite"] == 1
    assert result["unexpected_satellite"] == 1

    duplicate = pd.concat([data.iloc[:1], data.iloc[:1]])
    result = coverage_status(expected, data, duplicate)

    assert not result["complete"]
    assert result["duplicate_master"] == 1
    assert result["missing_master"] == 1
