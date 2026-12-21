import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from run_stac_period import ensure_period
from run_s2_periods import monthly_periods

ROOT = Path(__file__).resolve().parents[1]


def run_period(start, end, mode):
    period = f"{start.isoformat()}_{end.isoformat()}"
    folder = ROOT / "outputs/reports/stac_periods" / period

    print(f"\n===== {period} =====", flush=True)

    if mode == "plan":
        print("STAC folder exists:", folder.is_dir())
        return

    acquisitions = ensure_period(start, end)

    s3 = acquisitions.loc[
        acquisitions["sensor"].eq("S3")
    ]

    bboxes = pd.read_csv(
        ROOT / "data/processed/spatial/station_bboxes.csv"
    )

    bbox_ids = bboxes["bbox_id"].tolist()

    if not set(s3["bbox_id"]).issubset(bbox_ids):
        raise ValueError("Unknown Sentinel-3 bounding box")

    counts = s3.groupby("bbox_id").size().reindex(
        bbox_ids,
        fill_value=0
    )

    print("S3 acquisitions:", len(s3), flush=True)
    print(counts.to_string(), flush=True)

    if mode == "discover":
        return

    subprocess.run([
        sys.executable,
        str(ROOT / "scripts/run_s3_all_bboxes.py"),
        "--period", period
    ], cwd=ROOT, check=True)

    output = (
        ROOT / "outputs/api_pilot/history_s3"
        / period
    )

    summary = pd.read_csv(
        output / "s3_coverage_summary.csv"
    )

    if (
        summary["bbox_id"].duplicated().any()
        or set(summary["bbox_id"]) != set(bbox_ids)
    ):
        raise RuntimeError(f"Invalid S3 bbox coverage: {period}")

    summary = summary.set_index("bbox_id").reindex(bbox_ids)

    expected = counts * summary["stations"]

    if (
        not summary["acquisitions"].eq(counts).all()
        or not summary["expected_records"].eq(expected).all()
        or not summary["complete"].astype(str).str.lower().eq("true").all()
        or not summary["expected_records"].eq(summary["saved_records"]).all()
        or not summary["expected_records"].eq(summary["fused_records"]).all()
    ):
        raise RuntimeError(f"Incomplete S3 coverage: {period}")

    total = int(expected.sum())

    if total > 0:
        master = pd.read_csv(
            output / "s3_history_master_combined.csv",
            dtype={"quality_flags": "UInt32"},
            low_memory=False
        )

        keys = [
            "bbox_id",
            "sensor",
            "image_file",
            "station_id"
        ]

        if (
            len(master) != total
            or master[keys].isna().any().any()
            or master.duplicated(keys).any()
            or not master["sensor"].eq("S3").all()
        ):
            raise RuntimeError(f"Invalid S3 master dataset: {period}")

        print("Combined master records:", len(master))

    else:
        print("No Sentinel-3 acquisitions in this period")

    print("Period complete:", period, flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start",
        required=True,
        type=date.fromisoformat
    )

    parser.add_argument(
        "--end",
        required=True,
        type=date.fromisoformat
    )

    parser.add_argument(
        "--mode",
        choices=["plan", "discover", "download"],
        default="plan"
    )

    args = parser.parse_args()

    if args.start > args.end:
        parser.error("--start must not be after --end")

    for start, end in monthly_periods(args.start, args.end):
        run_period(start, end, args.mode)

    print("\nFinished:", args.mode)


if __name__ == "__main__":
    main()
