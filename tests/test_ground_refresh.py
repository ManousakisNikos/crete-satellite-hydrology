import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crete_hydro.ground import refresh
from crete_hydro.ground.harmonization import FINAL_COLUMNS


def raw(days, values):
    return pd.DataFrame({"date": days, "time": "00:00:00", "water_level": values})


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "data/reference").mkdir(parents=True)
    (tmp_path / "data/processed").mkdir(parents=True)
    pd.DataFrame({"station_name": ["A", "B"], "resource_id": ["a", "b"], "include": ["yes", "yes"]}).to_csv(tmp_path / "data/reference/api_sources.csv", index=False)
    old = pd.concat([refresh.clean_station_data(raw(["01/01/2026"], [1]), name, resource)[0] for name, resource in [("A", "a"), ("B", "b")]])
    old.to_csv(tmp_path / "data/processed/hydrological_measurements_api.csv", index=False)
    monkeypatch.setattr(refresh, "create_session", MagicMock())
    return tmp_path


def test_failure_fallback_and_resume(project, monkeypatch):
    calls = []
    def download(resource, **kwargs):
        calls.append(resource)
        if resource == "a":
            raise RuntimeError("locked")
        return raw(["01/01/2026", "02/01/2026"], [1, 2])
    monkeypatch.setattr(refresh, "download_station", download)
    baseline = project / "data/processed/hydrological_measurements_api.csv"
    original = baseline.read_bytes()
    report, folder = refresh.collect_refresh(project, "test")
    assert calls == ["a", "b"]
    assert report.status.tolist() == ["failed_keep_old", "downloaded"]
    assert len(pd.read_csv(folder / "candidate_ground.csv")) == 3
    assert baseline.read_bytes() == original
    calls.clear()
    def recover(resource, **kwargs):
        calls.append(resource)
        return raw(["01/01/2026", "02/01/2026"], [1, 3])
    monkeypatch.setattr(refresh, "download_station", recover)
    report, folder = refresh.collect_refresh(project, "test")
    assert calls == ["a"]
    assert report.status.tolist() == ["downloaded", "downloaded"]
    assert len(pd.read_csv(folder / "candidate_ground.csv")) == 4
    assert baseline.read_bytes() == original


def test_removed_days_kept(project, monkeypatch):
    monkeypatch.setattr(refresh, "download_station", lambda *a, **k: raw(["02/01/2026"], [2]))
    report, folder = refresh.collect_refresh(project, "test")
    assert report.status.tolist() == ["review_keep_old", "review_keep_old"]
    assert report.removed_days.tolist() == [1, 1]
    assert len(pd.read_csv(folder / "candidate_ground.csv")) == 2


def test_lost_values_kept(project, monkeypatch):
    monkeypatch.setattr(refresh, "download_station", lambda *a, **k: raw(["01/01/2026", "02/01/2026"], [None, 2]))
    report, folder = refresh.collect_refresh(project, "test")
    assert report.lost_values.tolist() == [1, 1]
    assert report.status.tolist() == ["review_keep_old", "review_keep_old"]


def test_changed_baseline_blocks_resume(project, monkeypatch):
    monkeypatch.setattr(refresh, "download_station", lambda *a, **k: raw(["01/01/2026"], [1]))
    refresh.collect_refresh(project, "test")
    path = project / "data/processed/hydrological_measurements_api.csv"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Baseline or sources changed"):
        refresh.collect_refresh(project, "test")


def test_wrong_checkpoint_identity_rejected():
    data = refresh.clean_station_data(raw(["01/01/2026"], [1]), "A", "a")[0]
    assert list(data.columns) == FINAL_COLUMNS
    with pytest.raises(ValueError, match="identity mismatch"):
        refresh.validate_station(data, "B", "b")
