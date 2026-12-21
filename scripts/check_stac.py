import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.satellite.catalog_client import search_stac_items
from crete_hydro.satellite.discovery import (
    COLLECTIONS,
    discover_bbox
)


def format_datetime(value):
    if pd.isna(value):
        return ""

    return value.isoformat()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--bbox", default="bbox_03")
    parser.add_argument("--start", default="2026-06-22")
    parser.add_argument("--end", default="2026-06-28")

    parser.add_argument(
    "--output-dir",
    type=Path,
    default=ROOT / "outputs/reports"
    )

    args = parser.parse_args()

    if pd.Timestamp(args.start) > pd.Timestamp(args.end):
        raise ValueError("Start date must be before end date")

    bbox_file = (
        ROOT / "data" / "processed" / "spatial"
        / "station_bboxes.csv"
    )

    bboxes = pd.read_csv(bbox_file)

    if args.all:
        selected = bboxes
    else:
        selected = bboxes[
            bboxes["bbox_id"] == args.bbox
        ]

    if selected.empty:
        raise ValueError("No matching bounding boxes")

    summary_rows = []
    acquisition_rows = []

    for bbox in selected.itertuples(index=False):
        bbox_coords = [
            float(bbox.min_lon),
            float(bbox.min_lat),
            float(bbox.max_lon),
            float(bbox.max_lat)
        ]

        print()
        print("Processing:", bbox.bbox_id)
        print("Stations:", bbox.stations)

        results = discover_bbox(
            bbox=bbox_coords,
            start_date=args.start,
            end_date=args.end,
            search_items=search_stac_items
        )

        summary = {"bbox_id": bbox.bbox_id}

        for sensor, acquisitions in results.items():
            summary[sensor] = len(acquisitions)

            print(
                sensor,
                "unique acquisitions:",
                len(acquisitions)
            )

            for _, acquisition in acquisitions.iterrows():
                acquisition_rows.append({
                    "bbox_id": bbox.bbox_id,
                    "stations": bbox.stations,
                    "sensor": sensor,
                    "collection": COLLECTIONS[sensor],
                    "date": str(acquisition["date"]),
                    "first_datetime": format_datetime(
                        acquisition["first_datetime"]
                    ),
                    "last_datetime": format_datetime(
                        acquisition["last_datetime"]
                    ),
                    "platform": acquisition["platform"],
                    "orbit_state": acquisition["orbit_state"],
                    "absolute_orbit": acquisition["absolute_orbit"],
                    "relative_orbit": acquisition["relative_orbit"],
                    "item_count": int(acquisition["item_count"]),
                    "item_ids": json.dumps(
                        acquisition["item_ids"],
                        ensure_ascii=False
                    ),
                    "request_from": format_datetime(
                        acquisition["request_from"]
                    ),
                    "request_to": format_datetime(
                        acquisition["request_to"]
                    )
                })

        summary_rows.append(summary)

    summary = pd.DataFrame(summary_rows)

    print()
    print("Discovery summary:")
    print(summary.to_string(index=False))

    if args.all:
        output_dir = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        acquisitions_file = (
            output_dir / "satellite_acquisitions.csv"
        )

        summary_file = (
            output_dir / "satellite_availability_summary.csv"
        )

        pd.DataFrame(
            acquisition_rows,
            columns=[
                "bbox_id",
                "stations",
                "sensor",
                "collection",
                "date",
                "first_datetime",
                "last_datetime",
                "platform",
                "orbit_state",
                "absolute_orbit",
                "relative_orbit",
                "item_count",
                "item_ids",
                "request_from",
                "request_to"
            ]
        ).to_csv(
            acquisitions_file,
            index=False,
            encoding="utf-8-sig"
        )

        summary.to_csv(
            summary_file,
            index=False,
            encoding="utf-8-sig"
        )

        print()
        print("Saved:", acquisitions_file)
        print("Saved:", summary_file)


if __name__ == "__main__":
    main()
