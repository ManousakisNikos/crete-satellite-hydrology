import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from crete_hydro.fusion import GROUND_VARIABLES
from crete_hydro.history_fusion import FUSION_COLUMNS, refresh_history_fusion
import build_historical_master as builder


def satellite_data():
    rows = []
    for i, sensor in enumerate(["S1", "S2", "S3", "S2"]):
        rows.append({
            "bbox_id": "bbox_01", "sensor": sensor,
            "image_file": f"{i}.tif", "station_id": "a",
            "acquisition_datetime": "2018-06-02T08:55:49Z" if i % 2 == 0 else "2018-06-02T09:10:30.123Z",
            "valid_data": True, "stac_product_match": True,
            "radar_qa_valid": True, "radar_status": "valid_radar",
            "spectral_valid": True, "ndvi_valid": True,
            "cloud_review_priority": "review_high_probability" if i == 3 else "preliminary_clear",
            "olci_qa_valid": True, "olci_status": "preliminary_valid",
            "has_ground_record": False, "has_ground_values": False,
            "basic_pair_valid": False, "qa_pair_valid": False,
            "water_level": 99.0, "ground_source_file": "old",
            "quality_flags": 2147483648 if sensor == "S3" else pd.NA,
            "raster_path_project": f"outputs/{i}.tif"
        })
    data = pd.DataFrame(rows)
    data["quality_flags"] = data["quality_flags"].astype("UInt32")
    return data


def ground_data():
    row = {column: None for column in GROUND_VARIABLES}
    row.update(station_id="a", datetime="2018-06-02 00:00:00", water_level=0.63, source_file="new")
    return pd.DataFrame([row])


def test_refresh_preserves_satellite_and_replaces_ground():
    old = satellite_data()
    result = refresh_history_fusion(old, ground_data())
    pd.testing.assert_frame_equal(old.drop(columns=FUSION_COLUMNS, errors="ignore"), result[old.drop(columns=FUSION_COLUMNS, errors="ignore").columns])
    assert result["water_level"].tolist() == [0.63] * 4
    assert result["ground_source_file"].tolist() == ["new"] * 4
    assert result["qa_pair_valid"].tolist() == [True, True, True, False]


def test_missing_ground_date_clears_stale_values():
    ground = ground_data()
    ground["datetime"] = "2018-06-03"
    result = refresh_history_fusion(satellite_data(), ground)
    assert result["water_level"].isna().all()
    assert not result["has_ground_record"].any()
    assert not result["qa_pair_valid"].any()


def test_ground_record_without_values_is_not_qa():
    ground = ground_data()
    ground["water_level"] = None
    result = refresh_history_fusion(satellite_data(), ground)
    assert result["has_ground_record"].all()
    assert not result["has_ground_values"].any()
    assert not result["qa_pair_valid"].any()


def test_duplicate_ground_date_rejected():
    ground = pd.concat([ground_data(), ground_data()], ignore_index=True)
    with pytest.raises(ValueError, match="Multiple ground measurements"):
        refresh_history_fusion(satellite_data(), ground)


def test_invalid_ground_values_rejected():
    ground = ground_data()
    ground["water_level"] = float("inf")
    with pytest.raises(ValueError, match="Invalid ground values"):
        refresh_history_fusion(satellite_data(), ground)


def test_unverified_product_rejected_from_qa():
    data = satellite_data()
    data.loc[0, "stac_product_match"] = False
    result = refresh_history_fusion(data, ground_data())
    assert result["qa_pair_valid"].tolist() == [False, True, True, False]


def test_build_refreshes_from_local_ground(tmp_path, monkeypatch):
    data = satellite_data()
    ground = ground_data()
    spatial = tmp_path / "data/processed/spatial"
    spatial.mkdir(parents=True)
    ground.to_csv(spatial / "hydrological_measurements_api_spatial.csv", index=False)
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "load_period", lambda sensor, start, end: data.loc[data.sensor.eq(sensor)].copy())
    start, end = date(2018, 6, 1), date(2018, 6, 30)
    output = builder.build_history(start, end)
    assert len(output) == 4
    assert output["qa_pair_valid"].sum() == 3
    folder = tmp_path / "data/processed/historical/2018-06-01_2018-06-30"
    assert pd.read_csv(folder / "dataset_summary.csv")["preliminary_qa_pairs"].sum() == 3
    assert pd.read_csv(folder / "satellite_ground_master.csv")["water_level"].tolist() == [0.63] * 4
