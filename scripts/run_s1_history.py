import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.fusion import build_master
from crete_hydro.storage import atomic_write_csv
from crete_hydro.satellite.api_client import SentinelHubClient
from crete_hydro.satellite.sentinel1_api import extract_api_station, sample_filename
from crete_hydro.satellite.history_validation import KEYS, coverage_status


def record_key(record):
    return tuple(str(record[k]) for k in KEYS)


def is_true(value):
    return str(value).lower() == "true"


def radar_status(record):
    if is_true(record["inside_image"]) and record["data_mask"] == 0:
        return "no_data"

    if not is_true(record["radar_valid"]):
        return "invalid_radar"

    if not is_true(record["stac_product_match"]):
        return "unverified_product"

    if not is_true(record["radar_qa_valid"]):
        return "review_radar"

    return "valid_radar"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--period", default="2018-06-01_2018-06-30")
    parser.add_argument("--bbox-id", default="bbox_01")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--retry-no-data", action="store_true")

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be positive")

    acquisitions = pd.read_csv(
        ROOT / "outputs/reports/stac_periods"
        / args.period / "satellite_acquisitions.csv"
    )

    acquisitions = acquisitions.loc[
        acquisitions["sensor"].eq("S1")
        & acquisitions["bbox_id"].eq(args.bbox_id)
    ].sort_values("first_datetime")

    if acquisitions.empty:
        raise ValueError("No Sentinel-1 acquisitions found")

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
                "S1",
                sample_filename(acquisition, station),
                str(station["station_id"])
            )

            tasks.append((key, acquisition, station))

    expected = {key for key, _, _ in tasks}

    if len(expected) != len(tasks):
        raise ValueError("Duplicate expected acquisition keys")

    output = (
        ROOT / "outputs/api_pilot/history_s1"
        / args.period / args.bbox_id
    )

    satellite_file = output / "s1_history_pixels.csv"
    master_file = output / "s1_history_master.csv"

    records = {}

    if satellite_file.exists():
        saved = pd.read_csv(
            satellite_file,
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
                retry = (
                    args.retry_no_data
                    and radar_status(records[key]) == "no_data"
                )

                if not retry:
                    print(
                        "Already saved:",
                        acquisition["date"],
                        station["station_name"]
                    )
                    continue

            print(
                "Processing:",
                acquisition["date"],
                station["station_name"],
                flush=True
            )

            record = extract_api_station(
                client, acquisition, station, output
            )

            if record_key(record) != key:
                raise ValueError("Unexpected returned record key")

            record["radar_status"] = radar_status(record)

            records[key] = record

            atomic_write_csv(
                pd.DataFrame(list(records.values())),
                satellite_file
            )

            print(
                "Radar status:",
                record["radar_status"],
                flush=True
            )

    finally:
        client.close()

    satellite = pd.DataFrame(list(records.values()))

    satellite["radar_status"] = [
        radar_status(r) for r in records.values()
    ]

    satellite["valid_data"] = satellite["valid_data"].map(is_true)

    satellite["radar_qa_valid"] = (
        satellite["radar_qa_valid"].map(is_true)
    )

    atomic_write_csv(satellite, satellite_file)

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
        & master["radar_qa_valid"]
        & master["radar_status"].eq("valid_radar")
    )

    atomic_write_csv(master, master_file)

    coverage = coverage_status(
        expected, satellite, master
    )

    columns = [
        "station_name",
        "acquisition_datetime",
        "radar_status",
        "vv_db",
        "vh_db",
        "stac_product_match",
        "qa_pair_valid"
    ]

    print("\nRESULTS")
    print(master[columns].to_string(index=False))

    print("\nRADAR STATUS")
    print(satellite["radar_status"].value_counts().to_string())

    print("Saved:", len(satellite), "/", len(expected))
    print("Ground matches:", int(master["has_ground_record"].sum()))
    print("Preliminary QA pairs:", int(master["qa_pair_valid"].sum()))
    print("Coverage:", coverage)
    print("Reports:", output)


if __name__ == "__main__":
    main()
