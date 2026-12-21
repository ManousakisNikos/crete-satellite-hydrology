import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crete_hydro.ground import acquisition


def response(payload):
    result = Mock(status_code=200)
    result.json.return_value = payload
    return result


def page(ids, total):
    return response({
        "success": True,
        "result": {"records": [{"entry_id": i} for i in ids], "total": total}
    })


def lock_error():
    return response({
        "success": False,
        "error": {"message": "Failed to get datastore variable lock, wait delay exceeded."}
    })


def test_retry_same_page(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(acquisition.time, "sleep", sleep)
    session = Mock()
    session.get.side_effect = [page([1, 2], 4), lock_error(), page([3, 4], 4)]

    data = acquisition.download_station("test", session=session, page_size=2)

    assert data["entry_id"].tolist() == [1, 2, 3, 4]
    assert [c.kwargs["params"]["offset"] for c in session.get.call_args_list] == [0, 2, 2]
    sleep.assert_called_once_with(5)


def test_persistent_lock_stops(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(acquisition.time, "sleep", sleep)
    session = Mock()
    session.get.side_effect = [page([1, 2], 4)] + [lock_error() for _ in range(4)]

    with pytest.raises(RuntimeError, match="Offset: 2.*datastore variable lock"):
        acquisition.download_station("test", session=session, page_size=2)

    assert [c.kwargs["params"]["offset"] for c in session.get.call_args_list] == [0, 2, 2, 2, 2]
    assert [c.args[0] for c in sleep.call_args_list] == [5, 15, 30]


def test_other_api_error_is_not_retried(monkeypatch):
    sleep = Mock()
    monkeypatch.setattr(acquisition.time, "sleep", sleep)
    session = Mock()
    session.get.return_value = response({"success": False, "error": {"message": "Resource not found"}})

    with pytest.raises(RuntimeError, match="Resource not found"):
        acquisition.download_station("test", session=session)

    assert session.get.call_count == 1
    sleep.assert_not_called()
