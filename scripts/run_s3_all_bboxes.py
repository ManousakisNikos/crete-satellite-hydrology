import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.storage import atomic_write_csv
from crete_hydro.satellite.sentinel3_api import sample_filename
from crete_hydro.satellite.history_validation import KEYS, coverage_status


def read_csv(path):
    if path.exists():
        return pd.read_csv(
            path,
            dtype={"quality_flags": "UInt32"},
            low_memory=False
        )

    return pd.DataFrame(columns=KEYS)


def count_true(data, column):
    if column not in data.columns:
        return 0

    return int(
        data[column].astype(str).str.lower().eq("true").sum()
    )


def count_status(data, status):
    if "olci_status" not in data.columns:
        return 0

    return int(data["olci_status"].eq(status).sum())


def expected_keys(acquisitions, stations):
    keys = [
        (
            str(acquisition["bbox_id"]),
            "S3",
            sample_filename(acquisition, station),
            str(station["station_id"])
        )
        for _, acquisition in acquisitions.iterrows()
        for _, station in stations.iterrows()
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate expected Sentinel-3 keys")

    return set(keys)


def summarize(areas, output_root):
    summaries = []
    datasets = []

    for bbox_id, area in areas.items():
        folder = output_root / bbox_id

        satellite = read_csv(
            folder / "s3_history_pixels.csv"
        )

        master = read_csv(
            folder / "s3_history_master.csv"
        )

        if not master.empty:
            datasets.append(master)

        coverage = coverage_status(
            area["expected"], satellite, master
        )

        summaries.append({
            "bbox_id": bbox_id,
            "stations": area["stations"],
            "acquisitions": area["acquisitions"],
            "expected_records": len(area["expected"]),
            "saved_records": len(satellite),
            "fused_records": len(master),
            "valid_pixels": count_true(satellite, "valid_data"),
            "ground_matches": count_true(master, "has_ground_record"),
            "stac_matches": count_true(satellite, "stac_product_match"),
            "preliminary_valid": count_status(satellite, "preliminary_valid"),
            "review_olci": count_status(satellite, "review_olci"),
            "no_data": count_status(satellite, "no_data"),
            "invalid_radiance": count_status(satellite, "invalid_radiance"),
            "unverified_product": count_status(satellite, "unverified_product"),
            "sun_glint_risk": count_true(
                satellite, "olci_sun_glint_risk"
            ) if "olci_sun_glint_risk" not in satellite.columns else int(
                pd.to_numeric(
                    satellite["olci_sun_glint_risk"],
                    errors="coerce"
                ).eq(1).sum()
            ),
            "preliminary_qa_pairs": count_true(master, "qa_pair_valid"),
            **coverage
        })

    summary = pd.DataFrame(summaries)

    atomic_write_csv(
        summary,
        output_root / "s3_coverage_summary.csv"
    )

    complete = bool(summary["complete"].all())

    if complete and datasets:
        combined = pd.concat(
            datasets,
            ignore_index=True,
            sort=False
        )

        if combined.duplicated(KEYS).any():
            raise ValueError("Duplicate combined Sentinel-3 records")

        combined["quality_flags"] = (
            combined["quality_flags"].astype("UInt32")
        )

        combined = combined.sort_values([
            "bbox_id",
            "acquisition_datetime",
            "station_id"
        ])

        atomic_write_csv(
            combined,
            output_root / "s3_history_master_combined.csv"
        )

        platform_summary = combined.groupby("platform").agg(
            records=("station_id", "size"),
            valid_pixels=("valid_data", lambda s: s.astype(str).str.lower().eq("true").sum()),
            stac_matches=("stac_product_match", lambda s: s.astype(str).str.lower().eq("true").sum()),
            ground_matches=("has_ground_record", lambda s: s.astype(str).str.lower().eq("true").sum()),
            qa_pairs=("qa_pair_valid", lambda s: s.astype(str).str.lower().eq("true").sum())
        ).reset_index()

        atomic_write_csv(
            platform_summary,
            output_root / "s3_platform_summary.csv"
        )

        print("\nPLATFORM SUMMARY")
        print(platform_summary.to_string(index=False))

    print("\nCOVERAGE SUMMARY")
    print(summary.to_string(index=False))

    print(
        "\nSaved:",
        int(summary["saved_records"].sum()),
        "/",
        int(summary["expected_records"].sum())
    )

    columns = [
        "valid_pixels",
        "stac_matches",
        "ground_matches",
        "preliminary_valid",
        "review_olci",
        "no_data",
        "invalid_radiance",
        "unverified_product",
        "sun_glint_risk",
        "preliminary_qa_pairs"
    ]

    for column in columns:
        print(
            column.replace("_", " ").capitalize() + ":",
            int(summary[column].sum())
        )

    print("Complete:", complete)
    print("Reports:", output_root)

    return complete


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--period",
        default="2018-06-01_2018-06-30"
    )

    args = parser.parse_args()

    acquisitions = pd.read_csv(
        ROOT / "outputs/reports/stac_periods"
        / args.period / "satellite_acquisitions.csv"
    )

    acquisitions = acquisitions.loc[
        acquisitions["sensor"].eq("S3")
    ]

    spatial = ROOT / "data/processed/spatial"

    bboxes = pd.read_csv(
        spatial / "station_bboxes.csv"
    ).set_index("bbox_id")

    registry = pd.read_csv(
        spatial / "station_registry.csv"
    )

    registry = registry.loc[
        registry["active"].astype(str).str.lower().eq("true")
    ]

    if not set(acquisitions["bbox_id"]).issubset(bboxes.index):
        raise ValueError("Unknown bounding box in STAC report")

    areas = {}

    for bbox_id in sorted(bboxes.index):
        names = [
            name.strip()
            for name in bboxes.loc[bbox_id, "stations"].split(",")
        ]

        stations = registry.loc[
            registry["station_name"].isin(names)
        ]

        if len(stations) != len(names) or set(stations["station_name"]) != set(names):
            raise ValueError(f"Station registry mismatch: {bbox_id}")

        selected = acquisitions.loc[
            acquisitions["bbox_id"].eq(bbox_id)
        ]

        areas[bbox_id] = {
            "stations": len(stations),
            "acquisitions": len(selected),
            "expected": expected_keys(selected, stations)
        }

    output_root = (
        ROOT / "outputs/api_pilot/history_s3"
        / args.period
    )

    output_root.mkdir(parents=True, exist_ok=True)

    failed = False

    for bbox_id, area in areas.items():
        print(f"\n===== {bbox_id} =====", flush=True)

        print(
            "Expected records:",
            len(area["expected"]),
            flush=True
        )

        if area["acquisitions"] == 0:
            print("No Sentinel-3 acquisitions")
            continue

        result = subprocess.run([
            sys.executable,
            str(ROOT / "scripts/run_s3_history.py"),
            "--period", args.period,
            "--bbox-id", bbox_id,
            "--limit", str(area["acquisitions"])
        ], cwd=ROOT, check=False)

        if result.returncode != 0:
            failed = True

            print(
                f"Stopped after failure in {bbox_id}",
                flush=True
            )

            break

    complete = summarize(areas, output_root)

    if failed or not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
