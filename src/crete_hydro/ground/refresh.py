import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from crete_hydro.ground.acquisition import load_sources, create_session, download_station
from crete_hydro.ground.harmonization import clean_station_data, FINAL_COLUMNS, MEASUREMENT_ALIASES
from crete_hydro.storage import atomic_write_csv


VARIABLES = list(MEASUREMENT_ALIASES)


def validate_station(data, name, resource):
    if list(data.columns) != FINAL_COLUMNS or data.empty:
        raise ValueError(f"Empty or invalid station schema: {name}")
    data = data.copy()
    if not data["station_name"].eq(name).all() or not data["source_file"].eq(resource).all():
        raise ValueError(f"Station identity mismatch: {name}")
    if not data["source_repository"].eq("Open Data Crete API").all():
        raise ValueError(f"Unexpected source: {name}")
    data["datetime"] = pd.to_datetime(data["datetime"], errors="raise")
    if data["datetime"].isna().any() or data["datetime"].dt.normalize().duplicated().any():
        raise ValueError(f"Invalid or duplicate station-days: {name}")
    for column in VARIABLES:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if np.isinf(data[column].astype(float)).any():
            raise ValueError(f"Infinite measurement: {name} / {column}")
    return data.sort_values("datetime").reset_index(drop=True)


def compare_station(old, new):
    a = old.set_index(old["datetime"].dt.normalize())[VARIABLES]
    b = new.set_index(new["datetime"].dt.normalize())[VARIABLES]
    common = a.index.intersection(b.index)
    x, y = a.loc[common], b.loc[common]
    lost = int((x.notna() & y.isna()).sum().sum())
    changed = int((x.notna() & y.notna() & ~np.isclose(x.astype(float), y.astype(float), rtol=1e-10, atol=1e-10)).sum().sum())
    return {
        "old_rows": len(old), "downloaded_rows": len(new),
        "new_days": len(b.index.difference(a.index)),
        "removed_days": len(a.index.difference(b.index)),
        "lost_values": lost, "changed_values": changed,
        "new_last_date": new["datetime"].max(),
        "new_last_numeric_date": new.loc[new[VARIABLES].notna().any(axis=1), "datetime"].max()
    }


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_refresh(root, batch):
    root = Path(root)
    if not batch or not batch.isascii() or not batch.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid batch name")
    source = root / "data/reference/api_sources.csv"
    baseline = root / "data/processed/hydrological_measurements_api.csv"
    _, selected = load_sources(source)
    old = pd.read_csv(baseline, encoding="utf-8-sig")
    expected = set(zip(selected["station_name"], selected["resource_id"]))
    if set(zip(old["station_name"], old["source_file"])) != expected:
        raise ValueError("Baseline and selected station identities differ")
    previous = {
        resource: validate_station(old.loc[old["source_file"].eq(resource)], name, resource)
        for name, resource in expected
    }
    folder = root / "outputs/ground_refresh" / batch
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "batch.csv"
    identity = {"baseline_sha256": fingerprint(baseline), "sources_sha256": fingerprint(source)}
    if manifest.exists():
        if pd.read_csv(manifest, dtype=str).to_dict("records") != [identity]:
            raise ValueError("Baseline or sources changed; use a new batch name")
    else:
        if any(folder.iterdir()):
            raise ValueError("Non-empty batch without manifest")
        atomic_write_csv(pd.DataFrame([identity]), manifest)
    records, datasets = [], []
    with create_session() as session:
        for row in selected.itertuples(index=False):
            name, resource = row.station_name, row.resource_id
            old_station = previous[resource]
            key = hashlib.sha256(resource.encode()).hexdigest()
            checkpoint = folder / "stations" / f"{key}.csv"
            record = {"station_name": name, "resource_id": resource, "old_rows": len(old_station), "status": "", "details": ""}
            if checkpoint.exists():
                new = validate_station(pd.read_csv(checkpoint, encoding="utf-8-sig"), name, resource)
                print(f"Checkpoint reused: {name}", flush=True)
                record["checkpoint"] = "reused"
            else:
                print(f"Processing: {name}", flush=True)
                try:
                    raw = download_station(resource, session=session)
                    new, _, _, _ = clean_station_data(raw, name, resource)
                    new = validate_station(new, name, resource)
                except (requests.RequestException, RuntimeError, ValueError, TypeError) as error:
                    record.update(status="failed_keep_old", details=str(error), checkpoint="missing", candidate_rows=len(old_station))
                    records.append(record)
                    datasets.append(old_station)
                    print(f"Failed; keeping previous data in candidate: {name}", flush=True)
                    continue
                atomic_write_csv(new, checkpoint)
                record["checkpoint"] = "saved"
            comparison = compare_station(old_station, new)
            record.update(comparison)
            if comparison["removed_days"] or comparison["lost_values"]:
                record.update(status="review_keep_old", details="Previously available days or values are missing from new download")
                chosen = old_station
            else:
                record["status"] = "downloaded"
                chosen = new
            record["candidate_rows"] = len(chosen)
            records.append(record)
            datasets.append(chosen)
    if fingerprint(baseline) != identity["baseline_sha256"] or fingerprint(source) != identity["sources_sha256"]:
        raise ValueError("Baseline or sources changed during collection")
    candidate = pd.concat(datasets, ignore_index=True).sort_values(["station_name", "datetime"])
    report = pd.DataFrame(records)
    atomic_write_csv(candidate, folder / "candidate_ground.csv")
    atomic_write_csv(report, folder / "refresh_report.csv")
    return report, folder
