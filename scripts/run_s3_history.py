import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.fusion import build_master
from crete_hydro.storage import atomic_write_csv
from crete_hydro.satellite.api_client import SentinelHubClient
from crete_hydro.satellite.sentinel3_api import extract_api_station, sample_filename
from crete_hydro.satellite.history_validation import KEYS, coverage_status


def record_key(record):
    return tuple(str(record[k]) for k in KEYS)


def is_true(value):
    return str(value).lower() == "true"


def save_records(records, path):
    data = pd.DataFrame(list(records.values()))

    if data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError("Invalid Sentinel-3 record keys")

    data["quality_flags"] = data["quality_flags"].astype("UInt32")

    atomic_write_csv(data, path)

    return data


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--period", default="2018-06-01_2018-06-30")
    parser.add_argument("--bbox-id", default="bbox_01")
    parser.add_argument("--limit", type=int, default=4)

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be positive")

    acquisitions = pd.read_csv(
        ROOT / "outputs/reports/stac_periods"
        / args.period / "satellite_acquisitions.csv"
    )

    acquisitions = acquisitions.loc[
        acquisitions["sensor"].eq("S3")
        & acquisitions["bbox_id"].eq(args.bbox_id)
    ].sort_values("first_datetime")

    if acquisitions.empty:
        raise ValueError("No Sentinel-3 acquisitions found")

    spatial = ROOT / "data/processed/spatial"

    bboxes = pd.read_csv(
        spatial / "station_bboxes.csv"
    ).set_index("bbox_id")

    names = [
        name.strip()
        for name in bboxes.loc[args.bbox_id, "stations"].split(",")
    ]

    registry = pd.read_csv(
        spatial / "station_registry.csv"
    )

    stations = registry.loc[
        registry["active"].astype(str).str.lower().eq("true")
        & registry["station_name"].isin(names)
    ]

    if len(stations) != len(names) or set(stations["station_name"]) != set(names):
        raise ValueError("Station registry and bbox do not match")

    tasks = []

    for _, acquisition in acquisitions.iterrows():
        for _, station in stations.iterrows():
            key = (
                str(acquisition["bbox_id"]),
                "S3",
                sample_filename(acquisition, station),
                str(station["station_id"])
            )

            tasks.append((key, acquisition, station))

    expected = {key for key, _, _ in tasks}

    if len(expected) != len(tasks):
        raise ValueError("Duplicate expected Sentinel-3 keys")

    output = (
        ROOT / "outputs/api_pilot/history_s3"
        / args.period / args.bbox_id
    )

    satellite_file = output / "s3_history_pixels.csv"
    master_file = output / "s3_history_master.csv"

    records = {}

    if satellite_file.exists():
        saved = pd.read_csv(
            satellite_file,
            dtype={"quality_flags": "UInt32"},
            low_memory=False
        )

        if saved[KEYS].isna().any().any() or saved.duplicated(KEYS).any():
            raise ValueError("Invalid checkpoint keys")

        records = {
            record_key(r): r
            for r in saved.to_dict("records")
        }

        if not set(records).issubset(expected):
            raise ValueError("Unexpected records in checkpoint")

    client = SentinelHubClient()

    try:
        for key, acquisition, station in tasks[:args.limit * len(stations)]:

            if key in records:
                print(
                    "Already saved:",
                    acquisition["date"],
                    acquisition["platform"],
                    station["station_name"],
                    flush=True
                )
                continue

            print(
                "Processing:",
                acquisition["date"],
                acquisition["platform"],
                station["station_name"],
                flush=True
            )

            record = extract_api_station(
                client, acquisition, station, output
            )

            if record_key(record) != key:
                raise ValueError("Unexpected returned record key")

            records[key] = record

            save_records(records, satellite_file)

            print(
                "OLCI status:", record["olci_status"],
                "STAC:", record["stac_product_match"],
                flush=True
            )

    finally:
        client.close()

    satellite = save_records(records, satellite_file)

    for column in [
        "valid_data",
        "stac_product_match",
        "olci_qa_valid"
    ]:
        satellite[column] = satellite[column].map(is_true)

    ground = pd.read_csv(
        spatial / "hydrological_measurements_api_spatial.csv",
        low_memory=False
    )

    ground = ground.loc[
        ground["station_id"].isin(stations["station_id"])
    ]

    master = build_master(satellite, ground)

    master["qa_pair_valid"] = (
        master["basic_pair_valid"]
        & master["stac_product_match"]
        & master["olci_qa_valid"]
        & master["olci_status"].eq("preliminary_valid")
    )

    atomic_write_csv(master, master_file)

    coverage = coverage_status(
        expected, satellite, master
    )

    columns = [
        "station_name",
        "acquisition_datetime",
        "platform",
        "olci_status",
        "quality_flags",
        "stac_product_match",
        "qa_pair_valid"
    ]

    print("\nRESULTS")
    print(master[columns].to_string(index=False))

    print("\nOLCI STATUS")
    print(satellite["olci_status"].value_counts().to_string())

    print("\nPLATFORM SUMMARY")

    summary = master.groupby("platform").agg(
        records=("station_id", "size"),
        valid_pixels=("valid_data", "sum"),
        stac_matches=("stac_product_match", "sum"),
        ground_matches=("has_ground_record", "sum"),
        qa_pairs=("qa_pair_valid", "sum")
    )

    print(summary.to_string())

    print("\nSaved:", len(satellite), "/", len(expected))
    print("Ground matches:", int(master["has_ground_record"].sum()))
    print("Preliminary QA pairs:", int(master["qa_pair_valid"].sum()))
    print("Coverage:", coverage)
    print("Reports:", output)


if __name__ == "__main__":
    main()
