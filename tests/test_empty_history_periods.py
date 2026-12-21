import importlib
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.satellite.history_validation import KEYS
from build_historical_master import load_period


@pytest.mark.parametrize("sensor", ["s1", "s2"])
@pytest.mark.parametrize("has_acquisition", [False, True])
def test_period_with_empty_areas(tmp_path, monkeypatch, sensor, has_acquisition):
    runner = importlib.import_module(f"run_{sensor}_periods")
    all_bboxes = importlib.import_module(f"run_{sensor}_all_bboxes")
    builder = importlib.import_module("build_historical_master")
    start, end = date(2018, 6, 1), date(2018, 6, 30)
    period = "2018-06-01_2018-06-30"
    spatial = tmp_path / "data/processed/spatial"
    spatial.mkdir(parents=True)
    pd.DataFrame({"bbox_id": ["bbox_01", "bbox_02"], "stations": ["A", "B"]}).to_csv(spatial / "station_bboxes.csv", index=False)
    stations = pd.DataFrame({"station_id": ["api:1", "api:2"], "station_name": ["A", "B"], "active": [True, True]})
    stations.to_csv(spatial / "station_registry.csv", index=False)
    cols = ["bbox_id", "sensor", "first_datetime", "platform", "absolute_orbit"]
    acq = pd.DataFrame([["bbox_01", sensor.upper(), "2018-06-02T08:55:49Z", f"sentinel-{sensor[-1]}a", 1234]] if has_acquisition else [], columns=cols)
    stac = tmp_path / "outputs/reports/stac_periods" / period
    stac.mkdir(parents=True)
    acq.to_csv(stac / "satellite_acquisitions.csv", index=False)
    output = tmp_path / "outputs/api_pilot" / f"history_{sensor}" / period
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(all_bboxes, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "ensure_period", lambda *a: acq)
    calls = []

    def fake_run(command, **kwargs):
        script = Path(command[1]).name
        if script == f"run_{sensor}_all_bboxes.py":
            monkeypatch.setattr(sys, "argv", command[1:])
            all_bboxes.main()
        else:
            bbox = command[command.index("--bbox-id") + 1]
            calls.append(bbox)
            assert bbox == "bbox_01" and has_acquisition
            module = importlib.import_module(f"crete_hydro.satellite.sentinel{sensor[-1]}_api")
            image = module.sample_filename(acq.iloc[0], stations.iloc[0])
            row = pd.DataFrame([[bbox, sensor.upper(), image, "api:1"]], columns=KEYS)
            row["acquisition_datetime"] = acq.iloc[0]["first_datetime"]
            folder = output / bbox
            folder.mkdir(parents=True)
            row.to_csv(folder / f"{sensor}_history_pixels.csv", index=False)
            row.to_csv(folder / f"{sensor}_history_master.csv", index=False)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    runner.run_period(start, end, "download")
    summary = pd.read_csv(output / f"{sensor}_coverage_summary.csv")
    assert summary["bbox_id"].tolist() == ["bbox_01", "bbox_02"]
    assert summary["complete"].all()
    assert summary["expected_records"].tolist() == [int(has_acquisition), 0]
    assert calls == (["bbox_01"] if has_acquisition else [])
    if not has_acquisition:
        assert load_period(sensor.upper(), start, end).empty
    else:
        assert (output / f"{sensor}_history_master_combined.csv").is_file()
