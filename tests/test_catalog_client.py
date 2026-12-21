import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from crete_hydro.satellite import catalog_client as client


class Response:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class Session:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return Response(next(self.pages))


def run_search(monkeypatch, pages):
    session = Session(pages)
    monkeypatch.setattr(client, "create_session", lambda retries: session)
    result = client.search_stac_items([23, 35, 24, 36], "2018-01-01", "2018-01-31", ["sentinel-1-grd"])
    return result, session.calls


def test_get_pagination(monkeypatch):
    items, calls = run_search(monkeypatch, [
        {"features": [{"id": "a"}], "links": [{"rel": "next", "href": "?page=2"}]},
        {"features": [{"id": "b"}], "links": []},
    ])
    assert [item["id"] for item in items] == ["a", "b"]
    assert calls[0][0] == "POST"
    assert calls[0][2]["json"]["datetime"] == "2018-01-01T00:00:00Z/2018-01-31T23:59:59Z"
    assert calls[1] == ("GET", client.SEARCH_URL + "?page=2", {"timeout": 60})


def test_post_pagination_merge(monkeypatch):
    items, calls = run_search(monkeypatch, [
        {"features": [{"id": "a"}], "links": [{"rel": "next", "href": client.SEARCH_URL,
          "method": "POST", "body": {"token": "page2"}, "merge": True}]},
        {"features": [{"id": "b"}], "links": []},
    ])
    assert len(items) == 2
    assert calls[1][2]["json"] == {**calls[0][2]["json"], "token": "page2"}


def test_empty_result(monkeypatch):
    items, _ = run_search(monkeypatch, [{"features": [], "links": []}])
    assert items == []


def test_repeated_page(monkeypatch):
    page = {"features": [], "links": [{"rel": "next", "href": client.SEARCH_URL, "method": "POST"}]}
    with pytest.raises(ValueError, match="Repeated"):
        run_search(monkeypatch, [page])


def test_invalid_response(monkeypatch):
    with pytest.raises(ValueError, match="FeatureCollection"):
        run_search(monkeypatch, [{"error": "unavailable"}])


def test_retry_configuration():
    with client.create_session(3) as session:
        retry = session.get_adapter(client.SEARCH_URL).max_retries
        assert retry.total == 3
        assert retry.is_retry("POST", 429)
        assert retry.is_retry("GET", 503)
        assert not retry.is_retry("POST", 400)
        assert retry.respect_retry_after_header
