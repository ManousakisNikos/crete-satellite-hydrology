import argparse
import subprocess
import sys
import tempfile
import json
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read_period(folder, start, end):
    acquisitions = pd.read_csv(
        folder / "satellite_acquisitions.csv"
    )

    summary = pd.read_csv(
        folder / "satellite_availability_summary.csv"
    )

    bboxes = pd.read_csv(
        ROOT / "data/processed/spatial/station_bboxes.csv"
    )

    expected = set(bboxes["bbox_id"])

    if summary["bbox_id"].duplicated().any() or set(summary["bbox_id"]) != expected:
        raise ValueError(f"Invalid bbox coverage: {folder}")

    dates = pd.to_datetime(
        acquisitions["date"], errors="coerce"
    )

    if dates.isna().any() or not dates.between(
        pd.Timestamp(start), pd.Timestamp(end)
    ).all():
        raise ValueError(f"Invalid acquisition dates: {folder}")

    if not set(acquisitions["bbox_id"]).issubset(expected):
        raise ValueError(f"Unexpected bbox: {folder}")

    if not acquisitions["sensor"].isin(["S1", "S2", "S3"]).all():
        raise ValueError(f"Unexpected sensor: {folder}")

    for sensor in ["S1", "S2", "S3"]:
        counts = acquisitions.loc[
            acquisitions["sensor"].eq(sensor)
        ].groupby("bbox_id").size()

        for row in summary.itertuples(index=False):
            if counts.get(row.bbox_id, 0) != getattr(row, sensor):
                raise ValueError(
                    f"STAC count mismatch: {folder}, "
                    f"{row.bbox_id}, {sensor}"
                )

    return acquisitions


def utc_today():
    return datetime.now(timezone.utc).date()


def history_exists(period):
    parent = ROOT / "outputs/api_pilot"
    return any(
        (parent / f"history_{sensor}" / period).exists()
        for sensor in ("s1", "s2", "s3")
    )


def check_cache_date(folder, end):
    manifest = folder / "discovery_metadata.json"
    if not manifest.is_file():
        print("STAC cache: legacy report; discovery date unknown", flush=True)
        return

    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    created = datetime.fromisoformat(metadata["discovered_at_utc"])
    if created.tzinfo is None or created.astimezone(timezone.utc).date() <= end:
        raise ValueError(f"STAC report predates period closure: {folder}")


def ensure_period(start, end, refresh=False):
    if start > end:
        raise ValueError("Start date must not be after end date")
    if end >= utc_today():
        raise ValueError("Discovery requires a closed UTC date range")

    parent = ROOT / "outputs/reports/stac_periods"
    parent.mkdir(parents=True, exist_ok=True)
    folder = parent / f"{start.isoformat()}_{end.isoformat()}"

    if folder.exists() and not refresh:
        data = read_period(folder, start, end)
        check_cache_date(folder, end)
        print("STAC cache:", folder.name, flush=True)
        return data

    if refresh and history_exists(folder.name):
        raise ValueError(
            "Refresh blocked: historical outputs exist for this period. "
            "A separate reconciliation is required before replacing STAC reports."
        )

    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        staging = Path(temporary) / "reports"

        subprocess.run([
            sys.executable,
            str(ROOT / "scripts/check_stac.py"),
            "--all",
            "--start", start.isoformat(),
            "--end", end.isoformat(),
            "--output-dir", str(staging)
        ], cwd=ROOT, check=True)

        data = read_period(staging, start, end)
        (staging / "discovery_metadata.json").write_text(
            json.dumps({
                "start": start.isoformat(),
                "end": end.isoformat(),
                "discovered_at_utc": datetime.now(timezone.utc).isoformat()
            }, indent=2), encoding="utf-8"
        )

        if folder.exists():
            if not refresh or history_exists(folder.name):
                raise FileExistsError(folder)

            backups = parent / "_backups"
            backups.mkdir(exist_ok=True)
            backup = Path(tempfile.mkdtemp(prefix=folder.name + "_", dir=backups)) / "reports"
            folder.rename(backup)
            try:
                staging.rename(folder)
            except BaseException:
                backup.rename(folder)
                raise
            print("Previous STAC report preserved:", backup, flush=True)
        else:
            staging.rename(folder)

    print("STAC saved:", folder.name, flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start", required=True, type=date.fromisoformat
    )

    parser.add_argument(
        "--end", required=True, type=date.fromisoformat
    )

    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    ensure_period(args.start, args.end, refresh=args.refresh)


if __name__ == "__main__":
    main()
