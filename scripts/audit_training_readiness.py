import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.fusion import GROUND_VARIABLES, SATELLITE_KEY
from crete_hydro.ground.quality import screen_ground
from crete_hydro.history_fusion import strict_boolean
from crete_hydro.storage import atomic_write_csv


def assess_targets(master, report):
    if master.empty or master.duplicated(SATELLITE_KEY).any():
        raise ValueError("Empty or duplicate historical records")
    data = master.copy()
    data["acquisition_date"] = pd.to_datetime(
        data["acquisition_datetime"], utc=True, format="mixed"
    ).dt.strftime("%Y-%m-%d")
    if data["acquisition_date"].isna().any():
        raise ValueError("Invalid acquisition date")
    data = data.loc[strict_boolean(data["qa_pair_valid"])].copy()
    data["bright_clear"] = True
    s3 = data["sensor"].eq("S3")
    if s3.any():
        bright = pd.to_numeric(data.loc[s3, "olci_bright"], errors="coerce")
        if not bright.isin([0, 1]).all():
            raise ValueError("Unknown OLCI bright flag in accepted pairs")
        data.loc[s3, "bright_clear"] = bright.eq(0)

    report = report.copy()
    report["acquisition_date"] = pd.to_datetime(report["date"]).dt.strftime("%Y-%m-%d")
    keys = ["station_id", "acquisition_date"]
    results = []
    for target in GROUND_VARIABLES:
        qa = report.loc[report["variable"].eq(target), keys + ["value", "qa_status", "qa_reason"]]
        rows = data[SATELLITE_KEY + ["station_name", "acquisition_date", "bright_clear", target]].merge(
            qa, on=keys, how="left", validate="many_to_one", indicator=True
        )
        if rows["_merge"].ne("both").any():
            raise ValueError("Ground source changed; rebuild historical master first")
        x = pd.to_numeric(rows[target], errors="coerce").astype(float)
        y = pd.to_numeric(rows["value"], errors="coerce").astype(float)
        if not np.isclose(x, y, rtol=1e-10, atol=1e-10, equal_nan=True).all():
            raise ValueError(f"Ground values changed for {target}; rebuild historical master first")
        rows["target"] = target
        rows["target_value"] = x
        rows["candidate_no_flag"] = rows["qa_status"].eq("no_flag") & np.isfinite(x)
        rows["candidate_no_bright"] = rows["candidate_no_flag"] & rows["bright_clear"]
        results.append(rows.drop(columns=[target, "value", "_merge"]))
    return pd.concat(results, ignore_index=True)


def summarize_targets(rows, keys):
    result = []
    for group, part in rows.groupby(keys, sort=True):
        if not isinstance(group, tuple):
            group = (group,)
        candidate = part.loc[part["candidate_no_flag"]]
        strict = part.loc[part["candidate_no_bright"]]
        result.append(dict(zip(keys, group)) | {
            "preliminary_pairs": len(part),
            "missing_target": int(part["qa_status"].eq("missing").sum()),
            "invalid_numeric": int(part["qa_status"].eq("invalid_numeric").sum()),
            "review_target": int(part["qa_status"].eq("review").sum()),
            "candidate_no_flag": len(candidate),
            "candidate_station_days": len(candidate[["station_id", "acquisition_date"]].drop_duplicates()),
            "candidate_no_bright": len(strict),
            "no_bright_station_days": len(strict[["station_id", "acquisition_date"]].drop_duplicates())
        })
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    start = pd.Timestamp(args.start).date()
    end = pd.Timestamp(args.end).date()
    if start > end:
        parser.error("Start date must not follow end date")
    period = f"{start}_{end}"
    source = ROOT / "data/processed/historical" / period / "satellite_ground_master.csv"
    ground = ROOT / "data/processed/spatial/hydrological_measurements_api_spatial.csv"
    master = pd.read_csv(source, low_memory=False)
    report = screen_ground(pd.read_csv(ground, low_memory=False))
    rows = assess_targets(master, report)
    summary = summarize_targets(rows, ["target"])
    by_sensor = summarize_targets(rows, ["target", "sensor"])
    by_station = summarize_targets(rows, ["target", "station_id", "station_name"])
    out = ROOT / "outputs/reports/training_readiness" / period
    atomic_write_csv(rows, out / "target_qa_records.csv")
    atomic_write_csv(summary, out / "target_qa_summary.csv")
    atomic_write_csv(by_sensor, out / "target_qa_by_sensor.csv")
    atomic_write_csv(by_station, out / "target_qa_by_station.csv")
    print(summary.to_string(index=False))
    s3 = master.loc[master["sensor"].eq("S3") & strict_boolean(master["qa_pair_valid"])]
    print("\nS3 preliminary pairs:", len(s3))
    print("S3 bright pairs:", int(pd.to_numeric(s3["olci_bright"], errors="coerce").eq(1).sum()) if len(s3) else 0)
    print("Reports:", out)
    print("Original datasets unchanged. Retrospective QA only.")


if __name__ == "__main__":
    main()
