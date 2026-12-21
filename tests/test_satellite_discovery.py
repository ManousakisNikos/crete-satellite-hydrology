import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.satellite.discovery import (
    items_to_table,
    build_unique_acquisitions
)


def make_item(item_id, timestamp, platform, orbit):
    return {
        "id": item_id,
        "properties": {
            "datetime": timestamp,
            "platform": platform,
            "sat:orbit_state": "descending",
            "sat:absolute_orbit": orbit,
            "sat:relative_orbit": 109
        }
    }


def test_s1_acquisition_grouping():
    items = [
        make_item("a", "2026-06-25T04:23:17Z", "sentinel-1c", 8257),
        make_item("b", "2026-06-25T04:23:20Z", "sentinel-1c", 8257),
        make_item("c", "2026-06-26T04:23:17Z", "sentinel-1c", 8257)
    ]

    table = items_to_table(items)
    result = build_unique_acquisitions(table, "S1")

    assert len(result) == 2
    assert sorted(result["item_count"].tolist()) == [1, 2]


def test_s2_acquisition_grouping():
    items = [
        make_item("a", "2026-06-25T09:05:49Z", "sentinel-2c", 9415),
        make_item("b", "2026-06-25T09:05:49Z", "sentinel-2c", 9415),
        make_item("c", "2026-06-25T09:10:00Z", "sentinel-2c", 9415)
    ]

    result = build_unique_acquisitions(
        items_to_table(items),
        "S2"
    )

    assert len(result) == 2
    assert sorted(result["item_count"].tolist()) == [1, 2]


def test_s3_acquisition_grouping():
    items = [
        make_item("a", "2026-06-25T08:00:00Z", "sentinel-3b", 42529),
        make_item("b", "2026-06-25T08:02:00Z", "sentinel-3b", 42529),
        make_item("c", "2026-06-25T08:04:00Z", "sentinel-3b", 42529)
    ]

    result = build_unique_acquisitions(
        items_to_table(items),
        "S3"
    )

    assert len(result) == 1
    assert result.iloc[0]["item_count"] == 3


def test_duplicate_stac_items():
    item = make_item(
        "same-id",
        "2026-06-25T04:23:17Z",
        "sentinel-1c",
        8257
    )

    result = build_unique_acquisitions(
        items_to_table([item, item]),
        "S1"
    )

    assert len(result) == 1
    assert result.iloc[0]["item_count"] == 1


def test_empty_stac_results():
    table = items_to_table([])

    result = build_unique_acquisitions(table, "S2")

    assert result.empty
