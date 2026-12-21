import argparse
import time
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


API_URL = "https://data.apdkritis.gov.gr/api/action/datastore/search.json"


def load_sources(file_path):
    sources = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
        dtype=str
    ).fillna("")

    sources.columns = sources.columns.str.strip()

    required = {"station_name", "resource_id", "include"}
    missing = required - set(sources.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    for column in required:
        sources[column] = sources[column].str.strip()

    selected = sources[
        sources["include"].str.lower() == "yes"
    ].copy()

    if selected.empty:
        raise ValueError("No stations selected")

    if selected["resource_id"].eq("").any():
        raise ValueError("Selected station has empty resource_id")

    if selected["station_name"].duplicated().any():
        raise ValueError("Duplicate selected station names")

    if selected["resource_id"].duplicated().any():
        raise ValueError("Duplicate selected resource IDs")

    return sources, selected


def create_session():
    retry = Retry(
        total=3,
        backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True
    )

    session = requests.Session()

    session.mount(
        "https://",
        HTTPAdapter(max_retries=retry)
    )

    return session


def request_page(session, resource_id, page_size, offset):
    delays = (5, 15, 30)

    for attempt in range(len(delays) + 1):
        response = session.get(
            API_URL,
            params={
                "resource_id": resource_id,
                "limit": page_size,
                "offset": offset
            },
            timeout=30
        )

        try:
            response.raise_for_status()
            payload = response.json()
            status = response.status_code
        finally:
            response.close()

        if payload.get("success") is True:
            return payload

        detail = payload.get(
            "error", payload.get("message", "Unknown API error")
        )

        locked = "failed to get datastore variable lock" in str(detail).lower()

        if not locked or attempt == len(delays):
            raise RuntimeError(
                f"API request failed for {resource_id} | "
                f"HTTP: {status} | Offset: {offset} | Details: {detail}"
            )

        delay = delays[attempt]
        print(
            f"Ground API datastore locked | Resource: {resource_id} | "
            f"Offset: {offset} | Retry {attempt + 1}/{len(delays)} in {delay}s",
            flush=True
        )
        time.sleep(delay)


def download_station(
    resource_id,
    session=None,
    page_size=100,
    max_pages=None
):
    if page_size < 1:
        raise ValueError("page_size must be positive")

    own_session = session is None
    session = session or create_session()

    records = []
    offset = 0
    pages = 0

    try:
        while True:
            payload = request_page(
                session, resource_id, page_size, offset
            )

            result = payload.get("result", {})
            batch = result.get("records")

            if not isinstance(batch, list):
                raise RuntimeError(
                    f"Invalid API records for {resource_id}"
                )

            if not batch:
                break

            records.extend(batch)
            offset += len(batch)
            pages += 1

            if max_pages is not None and pages >= max_pages:
                break

            total = result.get("total")

            if total is not None and offset >= int(total):
                break

            if total is None and len(batch) < page_size:
                break

    finally:
        if own_session:
            session.close()

    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-station", default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[3]
    source_file = project_root / "data" / "reference" / "api_sources.csv"

    sources, selected = load_sources(source_file)

    print("Registered stations:", len(sources))
    print("Selected stations:", len(selected))
    print("Excluded stations:", len(sources) - len(selected))
    print()
    print(selected[["station_name", "resource_id"]].to_string(index=False))

    if args.test_station:
        match = selected[
            selected["station_name"] == args.test_station
        ]

        if match.empty:
            raise ValueError(
                f"Station not selected: {args.test_station}"
            )

        resource_id = match.iloc[0]["resource_id"]

        data = download_station(
            resource_id,
            max_pages=1
        )

        print()
        print("API test station:", args.test_station)
        print("Preview records:", len(data))
        print("Columns:", data.columns.tolist())
        print(data.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
