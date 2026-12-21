from datetime import date
from urllib.parse import urljoin, urlsplit
import json

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


SEARCH_URL = "https://stac.dataspace.copernicus.eu/v1/search"


def create_session(max_retries):
    retry = Retry(
        total=max_retries,
        allowed_methods=frozenset({"GET", "POST"}),
        status_forcelist=(429, 500, 502, 503, 504),
        backoff_factor=1,
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def search_stac_items(bbox, start_date, end_date, collections, limit=100,
                      timeout_seconds=60, max_retries=3):
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    if start > end:
        raise ValueError("Start date must not be after end date")
    if len(bbox) != 4 or not collections or limit < 1:
        raise ValueError("Invalid STAC search parameters")

    original = {
        "collections": list(collections),
        "bbox": list(bbox),
        "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z",
        "limit": limit,
        "sortby": [{"field": "properties.datetime", "direction": "asc"}],
    }
    method, url, body = "POST", SEARCH_URL, original
    visited = set()
    items = []

    with create_session(max_retries) as session:
        while True:
            if urlsplit(url).scheme != "https" or urlsplit(url).netloc != urlsplit(SEARCH_URL).netloc:
                raise ValueError("Unexpected STAC pagination URL")
            key = (method, url, json.dumps(body, sort_keys=True))
            if key in visited:
                raise ValueError("Repeated STAC pagination request")
            visited.add(key)

            options = {"timeout": timeout_seconds}
            if method == "POST":
                options["json"] = body
            response = session.request(method, url, **options)
            response.raise_for_status()
            page = response.json()
            if not isinstance(page, dict) or not isinstance(page.get("features"), list):
                raise ValueError("Invalid STAC FeatureCollection")
            if not all(isinstance(item, dict) for item in page["features"]):
                raise ValueError("Invalid STAC item")
            items.extend(page["features"])
            links = page.get("links", [])
            if not isinstance(links, list):
                raise ValueError("Invalid STAC pagination links")
            next_links = [link for link in links if isinstance(link, dict) and link.get("rel") == "next"]
            if not next_links:
                return items
            if len(next_links) != 1 or not next_links[0].get("href"):
                raise ValueError("Invalid STAC next link")

            link = next_links[0]
            url = urljoin(url, link["href"])
            method = link.get("method", "GET").upper()
            if method == "GET":
                body = None
            elif method == "POST":
                next_body = link.get("body", original)
                if not isinstance(next_body, dict):
                    raise ValueError("Invalid STAC next request body")
                body = {**(body if body is not None else original), **next_body} if link.get("merge") else next_body
            else:
                raise ValueError(f"Unsupported STAC pagination method: {method}")
