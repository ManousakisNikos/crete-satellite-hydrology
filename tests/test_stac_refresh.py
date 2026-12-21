import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_stac_period as stac

START = date(2026, 1, 1)
END = date(2026, 1, 31)
PERIOD = "2026-01-01_2026-01-31"


@pytest.fixture
def setup_period(tmp_path, monkeypatch):
    monkeypatch.setattr(stac, "ROOT", tmp_path)
    monkeypatch.setattr(stac, "utc_today", lambda: date(2026, 12, 11))
    spatial = tmp_path / "data/processed/spatial"
    spatial.mkdir(parents=True)
    pd.DataFrame({"bbox_id": ["bbox_01"]}).to_csv(spatial / "station_bboxes.csv", index=False)
    folder = tmp_path / "outputs/reports/stac_periods" / PERIOD
    calls = []

    def write_reports(target, count):
        target.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{"bbox_id": "bbox_01", "S1": count, "S2": 0, "S3": 0}]).to_csv(target / "satellite_availability_summary.csv", index=False)
        pd.DataFrame([{"bbox_id": "bbox_01", "sensor": "S1", "date": "2026-01-02"}] * count, columns=["bbox_id", "sensor", "date"]).to_csv(target / "satellite_acquisitions.csv", index=False)

    def fake_run(command, **kwargs):
        calls.append(command)
        write_reports(Path(command[command.index("--output-dir") + 1]), 1)

    monkeypatch.setattr(stac.subprocess, "run", fake_run)
    return folder, calls, write_reports


def test_new_report_and_reuse(setup_period):
    folder, calls, _ = setup_period
    assert len(stac.ensure_period(START, END)) == 1
    assert (folder / "discovery_metadata.json").is_file()
    assert len(stac.ensure_period(START, END)) == 1
    assert len(calls) == 1


def test_refresh_preserves_previous_report(setup_period):
    folder, calls, write = setup_period
    write(folder, 0)
    assert len(stac.ensure_period(START, END, refresh=True)) == 1
    backups = list((folder.parent / "_backups").rglob("satellite_acquisitions.csv"))
    assert len(backups) == 1
    assert pd.read_csv(backups[0]).empty
    assert len(calls) == 1


def test_failed_refresh_leaves_original(setup_period, monkeypatch):
    folder, _, write = setup_period
    write(folder, 0)
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "check_stac")
    monkeypatch.setattr(stac.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        stac.ensure_period(START, END, refresh=True)
    assert pd.read_csv(folder / "satellite_acquisitions.csv").empty


def test_refresh_blocked_with_history(setup_period):
    folder, calls, write = setup_period
    write(folder, 0)
    (stac.ROOT / "outputs/api_pilot/history_s2" / PERIOD).mkdir(parents=True)
    with pytest.raises(ValueError, match="historical outputs"):
        stac.ensure_period(START, END, refresh=True)
    assert not calls
    assert pd.read_csv(folder / "satellite_acquisitions.csv").empty


def test_future_or_current_day_blocked(setup_period):
    _, calls, _ = setup_period
    with pytest.raises(ValueError, match="closed UTC"):
        stac.ensure_period(date(2026, 12, 1), date(2026, 12, 11))
    assert not calls


def test_premature_cache_blocked(setup_period):
    folder, calls, write = setup_period
    write(folder, 0)
    (folder / "discovery_metadata.json").write_text(json.dumps({"discovered_at_utc": "2026-01-25T10:00:00+00:00"}))
    with pytest.raises(ValueError, match="predates"):
        stac.ensure_period(START, END)
    assert not calls
