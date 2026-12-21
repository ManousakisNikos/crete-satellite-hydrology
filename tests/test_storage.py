import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crete_hydro.storage import atomic_write_csv


def test_atomic_write_csv(tmp_path):
    path = tmp_path / "checkpoint.csv"
    data = pd.DataFrame({
        "station": ["Αλμυρός", "Κέρη"],
        "value": [1, 2]
    })

    atomic_write_csv(data, path)

    pd.testing.assert_frame_equal(pd.read_csv(path), data)
    assert list(tmp_path.iterdir()) == [path]


def test_failed_write_preserves_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.csv"
    original = pd.DataFrame({"value": [1]})

    atomic_write_csv(original, path)
    previous = path.read_bytes()

    def fail_write(self, file, **kwargs):
        file.write("partial data")
        raise OSError("Simulated write failure")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_write)

    with pytest.raises(OSError):
        atomic_write_csv(pd.DataFrame({"value": [2]}), path)

    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_failed_replace_preserves_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.csv"

    atomic_write_csv(pd.DataFrame({"value": [1]}), path)
    previous = path.read_bytes()

    def fail_replace(source, target):
        raise PermissionError("Simulated locked file")

    monkeypatch.setattr("crete_hydro.storage.time.sleep", lambda _: None)
    monkeypatch.setattr("crete_hydro.storage.os.replace", fail_replace)

    with pytest.raises(PermissionError):
        atomic_write_csv(pd.DataFrame({"value": [2]}), path)

    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]


def test_temporary_lock_recovers(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.csv"

    atomic_write_csv(pd.DataFrame({"value": [1]}), path)

    original_replace = os.replace
    attempts = []
    waits = []

    def transient_replace(source, target):
        attempts.append(1)

        if len(attempts) <= 2:
            raise PermissionError("Simulated temporary lock")

        original_replace(source, target)

    monkeypatch.setattr("crete_hydro.storage.os.replace", transient_replace)
    monkeypatch.setattr("crete_hydro.storage.time.sleep", waits.append)

    atomic_write_csv(pd.DataFrame({"value": [2]}), path)

    assert len(attempts) == 3
    assert waits == [0.25, 0.5]
    assert pd.read_csv(path)["value"].tolist() == [2]
    assert list(tmp_path.iterdir()) == [path]
