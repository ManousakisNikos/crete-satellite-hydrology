import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.storage import atomic_write_csv
from crete_hydro.history_fusion import refresh_history_fusion
from crete_hydro.satellite.history_validation import KEYS
from run_s2_periods import monthly_periods


SENSORS = ["S1", "S2", "S3"]

BOOLEAN_COLUMNS = [
    "valid_data",
    "stac_product_match",
    "has_ground_record",
    "has_ground_values",
    "basic_pair_valid",
    "qa_pair_valid"
]


def boolean_values(series):
    values = series.astype(str).str.strip().str.lower()

    if not values.isin(["true", "false"]).all():
        raise ValueError(f"Invalid boolean values: {series.name}")

    return values.eq("true")


def load_period(sensor, start, end):
    period = f"{start.isoformat()}_{end.isoformat()}"
    prefix = sensor.lower()

    folder = (
        ROOT / "outputs/api_pilot"
        / f"history_{prefix}" / period
    )

    summary = pd.read_csv(
        folder / f"{prefix}_coverage_summary.csv"
    )

    if (
        summary.empty
        or summary["bbox_id"].duplicated().any()
        or not boolean_values(summary["complete"]).all()
        or not summary["expected_records"].eq(
            summary["saved_records"]
        ).all()
        or not summary["expected_records"].eq(
            summary["fused_records"]
        ).all()
    ):
        raise ValueError(f"Incomplete coverage: {sensor} {period}")

    expected = int(summary["expected_records"].sum())

    if expected == 0:
        print(sensor, period, "No acquisitions")
        return pd.DataFrame()

    master = pd.read_csv(
        folder / f"{prefix}_history_master_combined.csv",
        dtype={"quality_flags": "UInt32"},
        low_memory=False
    )

    if (
        len(master) != expected
        or master[KEYS].isna().any().any()
        or master.duplicated(KEYS).any()
        or not master["sensor"].eq(sensor).all()
    ):
        raise ValueError(f"Invalid master: {sensor} {period}")

    expected_counts = summary.set_index(
        "bbox_id"
    )["expected_records"]

    actual_counts = master.groupby("bbox_id").size()

    if (
        not set(actual_counts.index).issubset(
            expected_counts.index
        )
        or not actual_counts.reindex(
            expected_counts.index, fill_value=0
        ).eq(expected_counts).all()
    ):
        raise ValueError(f"Invalid bbox counts: {sensor} {period}")

    for column in BOOLEAN_COLUMNS:
        master[column] = boolean_values(master[column])

    if (
        master["qa_pair_valid"]
        & (
            ~master["valid_data"]
            | ~master["stac_product_match"]
            | ~master["has_ground_record"]
            | ~master["has_ground_values"]
        )
    ).any():
        raise ValueError(f"Inconsistent QA: {sensor} {period}")

    if int(master["qa_pair_valid"].sum()) != int(
        summary["preliminary_qa_pairs"].sum()
    ):
        raise ValueError(f"QA count mismatch: {sensor} {period}")

    timestamps = master["acquisition_datetime"].map(
        lambda value: pd.to_datetime(value, utc=True)
    )

    dates = timestamps.dt.date

    if dates.isna().any() or not dates.between(start, end).all():
        raise ValueError(f"Invalid acquisition dates: {sensor} {period}")

    master["acquisition_datetime"] = timestamps.map(
        lambda value: value.isoformat()
    )

    master["acquisition_date"] = dates.astype(str)
    master["history_period"] = period

    raster_paths = []
    metadata_paths = []

    for row in master.itertuples(index=False):
        area = folder / row.bbox_id

        raster = area / "rasters" / row.image_file

        metadata = (
            area / "metadata"
            / f"{Path(row.image_file).stem}.json"
        )

        if not raster.is_file():
            raise FileNotFoundError(raster)

        if not metadata.is_file():
            raise FileNotFoundError(metadata)

        raster_paths.append(
            raster.relative_to(ROOT).as_posix()
        )

        metadata_paths.append(
            metadata.relative_to(ROOT).as_posix()
        )

    master["raster_path_project"] = raster_paths
    master["metadata_path_project"] = metadata_paths

    print(
        sensor,
        period,
        "Records:", len(master),
        "QA:", int(master["qa_pair_valid"].sum()),
        flush=True
    )

    return master


def build_history(start, end):
    if start > end:
        raise ValueError("Invalid date range")

    datasets = []

    for first, last in monthly_periods(start, end):
        for sensor in SENSORS:
            data = load_period(sensor, first, last)

            if not data.empty:
                datasets.append(data)

    if not datasets:
        raise ValueError("No historical datasets found")

    master = pd.concat(
        datasets,
        ignore_index=True,
        sort=False
    )

    if master[KEYS].isna().any().any():
        raise ValueError("Missing historical record keys")

    if master.duplicated(KEYS).any():
        raise ValueError("Duplicate historical records")

    if "quality_flags" in master.columns:
        master["quality_flags"] = master[
            "quality_flags"
        ].astype("UInt32")

    ground_path = ROOT / "data/processed/spatial/hydrological_measurements_api_spatial.csv"
    ground = pd.read_csv(ground_path, low_memory=False, dtype={"station_id": str})

    old_matches = int(master["has_ground_record"].sum())
    old_qa = int(master["qa_pair_valid"].sum())
    master = refresh_history_fusion(master, ground)

    print("\nGROUND FUSION REFRESH")
    print("Ground source:", ground_path)
    print("Ground matches:", old_matches, "->", int(master["has_ground_record"].sum()))
    print("Preliminary QA:", old_qa, "->", int(master["qa_pair_valid"].sum()))
    print("Satellite records preserved:", len(master))

    master = master.sort_values([
        "acquisition_datetime",
        "sensor",
        "bbox_id",
        "station_id"
    ]).reset_index(drop=True)

    summary = master.groupby("sensor").agg(
        records=("station_id", "size"),
        stations=("station_id", "nunique"),
        valid_pixels=("valid_data", "sum"),
        stac_matches=("stac_product_match", "sum"),
        ground_matches=("has_ground_record", "sum"),
        preliminary_qa_pairs=("qa_pair_valid", "sum")
    ).reset_index()

    period = f"{start.isoformat()}_{end.isoformat()}"

    output = (
        ROOT / "data/processed/historical" / period
    )

    atomic_write_csv(
        master,
        output / "satellite_ground_master.csv"
    )

    atomic_write_csv(
        summary,
        output / "dataset_summary.csv"
    )

    print("\nHISTORICAL DATASET SUMMARY")
    print(summary.to_string(index=False))

    print("\nTotal records:", len(master))
    print("Stations:", master["station_id"].nunique())
    print("Sensors:", master["sensor"].nunique())
    print("First date:", master["acquisition_date"].min())
    print("Last date:", master["acquisition_date"].max())
    print("Preliminary QA:", int(master["qa_pair_valid"].sum()))
    print("Duplicate records:", int(master.duplicated(KEYS).sum()))
    print("Saved:", output)

    return master


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--start", required=True, type=date.fromisoformat
    )

    parser.add_argument(
        "--end", required=True, type=date.fromisoformat
    )

    args = parser.parse_args()

    build_history(args.start, args.end)


if __name__ == "__main__":
    main()
