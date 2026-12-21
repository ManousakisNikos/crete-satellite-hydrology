import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.audit_training_readiness import assess_targets, summarize_targets
from crete_hydro.fusion import GROUND_VARIABLES
from crete_hydro.ground.quality import screen_ground


def sample():
    ground = pd.DataFrame([{
        "station_id": "a", "station_name": "A", "datetime": "2018-06-01",
        **dict.fromkeys(GROUND_VARIABLES, None), "water_level": 1.0, "conductivity": 0.0
    }])
    master = pd.DataFrame([
        {"station_id": "a", "station_name": "A", "bbox_id": "b", "sensor": sensor,
         "image_file": sensor + ".tif", "acquisition_datetime": "2018-06-01T10:00:00Z",
         "qa_pair_valid": True, "olci_bright": bright,
         **dict.fromkeys(GROUND_VARIABLES, None), "water_level": 1.0, "conductivity": 0.0}
        for sensor, bright in [("S2", None), ("S3", 1)]
    ])
    return master, screen_ground(ground)


def test_target_specific_counts():
    master, report = sample()
    result = summarize_targets(assess_targets(master, report), ["target"]).set_index("target")
    assert result.loc["water_level", "candidate_no_flag"] == 2
    assert result.loc["water_level", "candidate_station_days"] == 1
    assert result.loc["water_level", "candidate_no_bright"] == 1
    assert result.loc["conductivity", "review_target"] == 2
    assert result.loc["water_temperature", "missing_target"] == 2


def test_stale_ground_values():
    master, report = sample()
    master.loc[0, "water_level"] = 2.0
    with pytest.raises(ValueError, match="Ground values changed"):
        assess_targets(master, report)


def test_unknown_bright():
    master, report = sample()
    master.loc[master.sensor.eq("S3"), "olci_bright"] = None
    with pytest.raises(ValueError, match="Unknown OLCI bright"):
        assess_targets(master, report)
