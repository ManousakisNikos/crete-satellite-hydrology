import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.fusion import build_master
from crete_hydro.storage import atomic_write_csv
from crete_hydro.satellite.api_client import SentinelHubClient
from crete_hydro.satellite.sentinel2_api import (
    extract_api_station, sample_filename, classify_cloud_priority
)


KEYS = ["bbox_id", "sensor", "image_file", "station_id"]



def save_records(records, path):
    data = pd.DataFrame(records)

    if data.duplicated(KEYS).any():
        raise ValueError("Duplicate Sentinel-2 history records")

    data["cloud_review_priority"] = [
        classify_cloud_priority(status, probability)
        for status, probability in zip(
            data["cloud_status"], data["cloud_probability"]
        )
    ]

    atomic_write_csv(data, path)
    return data



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--period", default="2018-06-01_2018-06-30")
    parser.add_argument("--bbox-id", default="bbox_01")
    parser.add_argument("--limit", type=int, default=1)
    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be positive")

    discovery = (
        ROOT / "outputs" / "reports" / "stac_periods"
        / args.period / "satellite_acquisitions.csv"
    )

    acquisitions = pd.read_csv(discovery)

    selected = acquisitions.loc[
        (acquisitions["sensor"] == "S2")
        & (acquisitions["bbox_id"] == args.bbox_id)
    ].sort_values("first_datetime").head(args.limit)

    if selected.empty:
        raise ValueError("No Sentinel-2 acquisitions found")

    bboxes = pd.read_csv(
        ROOT / "data/processed/spatial/station_bboxes.csv"
    ).set_index("bbox_id")

    names = [
        name.strip()
        for name in bboxes.loc[args.bbox_id, "stations"].split(",")
    ]

    registry = pd.read_csv(
        ROOT / "data/processed/spatial/station_registry.csv"
    )

    stations = registry.loc[
        registry["active"].astype(str).str.lower().eq("true")
        & registry["station_name"].isin(names)
    ]

    if len(stations) != len(names) or set(stations["station_name"]) != set(names):
        raise ValueError("Station registry and bbox do not match")

    output_dir = (
        ROOT / "outputs/api_pilot/history_s2"
        / args.period / args.bbox_id
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    satellite_file = output_dir / "s2_history_pixels.csv"
    master_file = output_dir / "s2_history_master.csv"

    records = []

    if satellite_file.exists():
        records = pd.read_csv(
            satellite_file,
            dtype={"station_id": str}
        ).to_dict("records")

        if pd.DataFrame(records).duplicated(KEYS).any():
            raise ValueError("Duplicate records in checkpoint")

    completed = {
        (
            str(r["bbox_id"]),
            str(r["sensor"]),
            str(r["image_file"]),
            str(r["station_id"])
        )
        for r in records
    }

    client = SentinelHubClient()

    try:
        for _, acquisition in selected.iterrows():
            for _, station in stations.iterrows():
                key = (
                    str(acquisition["bbox_id"]),
                    "S2",
                    sample_filename(acquisition, station),
                    str(station["station_id"])
                )

                if key in completed:
                    print(
                        "Already saved:",
                        acquisition["date"],
                        station["station_name"]
                    )
                    continue

                print(
                    "Processing:",
                    acquisition["date"],
                    station["station_name"]
                )

                record = extract_api_station(
                    client,
                    acquisition,
                    station,
                    output_dir
                )

                records.append(record)
                completed.add(key)
                save_records(records, satellite_file)

                print(
                    "Pixel:", record["valid_data"],
                    "STAC:", record["stac_product_match"],
                    "Cloud:", record["cloud_status"]
                )
    finally:
        client.close()

    satellite = save_records(records, satellite_file)

    station_ids = set(stations["station_id"].astype(str))

    ground = pd.read_csv(
        ROOT / "data/processed/spatial/hydrological_measurements_api_spatial.csv",
        low_memory=False,
        dtype={"station_id": str}
    )

    ground = ground.loc[
        ground["station_id"].isin(station_ids)
    ].copy()

    master = build_master(satellite, ground)

    master["qa_pair_valid"] = (
        master["basic_pair_valid"]
        & master["spectral_valid"].fillna(False).astype(bool)
        & master["ndvi_valid"].fillna(False).astype(bool)
        & master["stac_product_match"].fillna(False).astype(bool)
        & master["cloud_review_priority"].eq("preliminary_clear")
    )

    atomic_write_csv(master, master_file)

    columns = [
        "station_name",
        "acquisition_datetime",
        "product_id",
        "ndvi",
        "clm",
        "cloud_probability",
        "cloud_review_priority",
        "stac_product_match",
        "has_ground_values",
        "qa_pair_valid"
    ]

    print("\nRESULTS")
    print(master[columns].to_string(index=False))

    print("\nSatellite records:", len(satellite))
    print("Ground matches:", int(master["has_ground_record"].sum()))
    print("Preliminary QA pairs:", int(master["qa_pair_valid"].sum()))
    print("Saved:", satellite_file)
    print("Saved:", master_file)


if __name__ == "__main__":
    main()
