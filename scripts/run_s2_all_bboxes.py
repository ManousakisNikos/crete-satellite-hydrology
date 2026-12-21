import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.storage import atomic_write_csv
from crete_hydro.satellite.history_validation import (
    KEYS, expected_s2_keys, coverage_status
)


def count_true(data, column):
    if column not in data.columns:
        return 0
    return int(data[column].astype(str).str.lower().eq("true").sum())


def summarize(bbox_ids, acquisitions, bboxes, output_root):
    summaries = []
    datasets = []

    registry = pd.read_csv(
        ROOT / "data/processed/spatial/station_registry.csv"
    )

    for bbox_id in bbox_ids:
        station_names = [
            name.strip()
            for name in bboxes.loc[bbox_id, "stations"].split(",")
        ]


        stations = registry.loc[
            registry["active"].astype(str).str.lower().eq("true")
            & registry["station_name"].isin(station_names)
        ]

        if len(stations) != len(station_names) or set(stations["station_name"]) != set(station_names):
            raise ValueError(f"Station registry mismatch: {bbox_id}")

        expected = expected_s2_keys(
            acquisitions[acquisitions["bbox_id"].eq(bbox_id)],
            stations
        )


        area_dir = output_root / bbox_id
        satellite_file = area_dir / "s2_history_pixels.csv"
        master_file = area_dir / "s2_history_master.csv"

        satellite = (
            pd.read_csv(
                satellite_file,
                dtype={"station_id": str},
                low_memory=False
            )
            if satellite_file.exists()
            else pd.DataFrame()
        )

        master = (
            pd.read_csv(
                master_file,
                dtype={"station_id": str},
                low_memory=False
            )
            if master_file.exists()
            else pd.DataFrame()
        )

        if not master.empty:
            datasets.append(master)

        summaries.append({
            "bbox_id": bbox_id,
            "stations": len(station_names),
            "acquisitions": int(acquisitions["bbox_id"].eq(bbox_id).sum()),
            "expected_records": len(expected),
            "saved_records": len(satellite),
            "fused_records": len(master),
            "ground_matches": count_true(master, "has_ground_record"),
            "stac_matches": count_true(satellite, "stac_product_match"),
            "preliminary_qa_pairs": count_true(master, "qa_pair_valid"),
            **coverage_status(expected, satellite, master)
        })

    summary = pd.DataFrame(summaries)

    atomic_write_csv(summary, output_root / "s2_coverage_summary.csv")

    complete = bool(summary["complete"].all())

    if complete and datasets:
        combined = pd.concat(
            datasets,
            ignore_index=True,
            sort=False
        )

        if combined.duplicated(KEYS).any():
            raise ValueError("Duplicate records across bounding boxes")

        combined = combined.sort_values(
            ["bbox_id", "acquisition_datetime", "station_id"]
        )

        atomic_write_csv(combined, output_root / "s2_history_master_combined.csv")

    print("\nCOVERAGE SUMMARY")
    print(summary.to_string(index=False))

    print(
        "\nSaved:",
        int(summary["saved_records"].sum()),
        "/",
        int(summary["expected_records"].sum())
    )

    print(
        "Preliminary QA:",
        int(summary["preliminary_qa_pairs"].sum())
    )

    print("Complete:", complete)
    print("Reports:", output_root)

    return complete


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", default="2018-06-01_2018-06-30")
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be positive")

    discovery_file = (
        ROOT / "outputs" / "reports" / "stac_periods"
        / args.period / "satellite_acquisitions.csv"
    )

    acquisitions = pd.read_csv(discovery_file)
    acquisitions = acquisitions[
        acquisitions["sensor"] == "S2"
    ].copy()

    bboxes = pd.read_csv(
        ROOT / "data/processed/spatial/station_bboxes.csv"
    ).set_index("bbox_id")

    bbox_ids = sorted(bboxes.index)

    missing = set(acquisitions["bbox_id"]) - set(bboxes.index)

    if missing:
        raise ValueError(f"Unknown bounding boxes: {sorted(missing)}")

    output_root = (
        ROOT / "outputs" / "api_pilot" / "history_s2"
        / args.period
    )

    output_root.mkdir(parents=True, exist_ok=True)

    failed = None

    for bbox_id in bbox_ids:
        print(f"\n===== {bbox_id} =====", flush=True)

        if not acquisitions["bbox_id"].eq(bbox_id).any():
            print("No Sentinel-2 acquisitions")
            continue

        command = [
            sys.executable,
            str(ROOT / "scripts" / "run_s2_history.py"),
            "--period", args.period,
            "--bbox-id", bbox_id,
            "--limit", str(args.limit)
        ]

        result = subprocess.run(
            command,
            cwd=ROOT,
            check=False
        )

        if result.returncode != 0:
            failed = bbox_id
            print(
                f"Stopped after failure in {bbox_id} "
                f"(exit {result.returncode})"
            )
            break

    complete = summarize(
        bbox_ids,
        acquisitions,
        bboxes,
        output_root
    )

    if failed or not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
