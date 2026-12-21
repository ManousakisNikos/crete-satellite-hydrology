import argparse
import calendar
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from run_stac_period import ensure_period

ROOT = Path(__file__).resolve().parents[1]


def monthly_periods(start, end):
    if start > end:
        raise ValueError("Start date must not be after end date")

    current = start

    while current <= end:
        last_day = calendar.monthrange(
            current.year, current.month
        )[1]

        stop = min(end, current.replace(day=last_day))

        yield current, stop

        if stop == end:
            break

        current = stop + timedelta(days=1)


def run_period(start, end, mode):
    period = f"{start.isoformat()}_{end.isoformat()}"

    folder = (
        ROOT / "outputs/reports/stac_periods" / period
    )

    print(f"\n===== {period} =====", flush=True)

    if mode == "plan":
        print("STAC folder exists:", folder.is_dir())
        return

    acquisitions = ensure_period(start, end)

    s2 = acquisitions.loc[
        acquisitions["sensor"].eq("S2")
    ]

    bbox_ids = pd.read_csv(
        ROOT / "data/processed/spatial/station_bboxes.csv"
    )["bbox_id"].tolist()

    if not set(s2["bbox_id"]).issubset(bbox_ids):
        raise ValueError("Unknown Sentinel-2 bounding box")

    counts = s2.groupby("bbox_id").size().reindex(bbox_ids, fill_value=0)

    print("S2 acquisitions:", len(s2), flush=True)

    limit = max(1, int(counts.max()))

    print(counts.to_string(), flush=True)
    print("Required limit:", limit, flush=True)

    if mode == "discover":
        return

    subprocess.run([
        sys.executable,
        str(ROOT / "scripts/run_s2_all_bboxes.py"),
        "--period", period,
        "--limit", str(limit)
    ], cwd=ROOT, check=True)

    output = ROOT / "outputs/api_pilot/history_s2" / period
    summary = pd.read_csv(output / "s2_coverage_summary.csv")

    if (
        summary["bbox_id"].duplicated().any()
        or set(summary["bbox_id"]) != set(counts.index)
        or not summary["complete"].astype(str).str.lower().eq("true").all()
        or not summary["expected_records"].eq(summary["saved_records"]).all()
        or not summary["expected_records"].eq(summary["fused_records"]).all()
        or (counts.sum() > 0 and not (output / "s2_history_master_combined.csv").is_file())
    ):
        raise RuntimeError(f"Incomplete S2 coverage: {period}")

    aligned = summary.set_index("bbox_id").reindex(bbox_ids)

    if (
        not aligned["acquisitions"].eq(counts).all()
        or not aligned["expected_records"].eq(counts * aligned["stations"]).all()
    ):
        raise RuntimeError(f"Invalid acquisition counts: {period}")

    print("Period complete:", period, flush=True)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start", required=True, type=date.fromisoformat
    )

    parser.add_argument(
        "--end", required=True, type=date.fromisoformat
    )

    parser.add_argument(
        "--mode",
        choices=["plan", "discover", "download"],
        default="plan"
    )

    args = parser.parse_args()

    for start, end in monthly_periods(args.start, args.end):
        run_period(start, end, args.mode)

    print("\nFinished:", args.mode)


if __name__ == "__main__":
    main()
