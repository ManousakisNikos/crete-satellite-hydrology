import numpy as np
import pandas as pd

from crete_hydro.fusion import GROUND_VARIABLES


def screen_ground(data):
    required = {"station_id", "station_name", "datetime", *GROUND_VARIABLES}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(data.columns))}")
    if data.empty:
        raise ValueError("Empty ground dataset")

    data = data.copy()
    data["date"] = pd.to_datetime(data["datetime"], format="mixed", errors="coerce").dt.normalize()
    if data["date"].isna().any() or data["station_id"].isna().any():
        raise ValueError("Invalid ground dates or station IDs")
    data = data.sort_values(["station_id", "date"]).reset_index(drop=True)
    if data.duplicated(["station_id", "date"]).any():
        raise ValueError("Multiple records per station and day")

    reports = []
    for variable in GROUND_VARIABLES:
        raw = data[variable]
        values = pd.to_numeric(raw, errors="coerce").astype(float)
        finite = np.isfinite(values)
        flags = pd.Series("no_flag", index=data.index, dtype="object")
        flags.loc[raw.isna()] = "missing"
        flags.loc[raw.notna() & ~finite] = "invalid_numeric"

        def flag(mask, reason):
            selected = mask & finite
            existing = flags.loc[selected]
            flags.loc[selected] = np.where(existing.eq("no_flag"), reason, existing + "|" + reason)

        if variable in {"conductivity", "dam_volume", "precipitation_sum"}:
            flag(values.lt(0), "negative_nonnegative_quantity")
        if variable in {"conductivity", "water_temperature"}:
            flag(values.eq(0), "zero_review")
        if variable == "water_temperature":
            flag(values.gt(40), "high_temperature_review")
        if variable == "water_depth":
            flag(values.lt(0), "negative_depth_review")

        spikes = pd.Series(False, index=data.index)
        if variable != "precipitation_sum":
            for _, group in data.groupby("station_id", sort=False):
                x = values.loc[group.index].where(finite.loc[group.index])
                consecutive = group["date"].diff().eq(pd.Timedelta(days=1))
                change = x.diff().where(consecutive)
                magnitudes = change.abs().dropna()
                if len(magnitudes) < 30:
                    continue
                threshold = 10 * magnitudes.median()
                if threshold <= 0 or not np.isfinite(threshold):
                    continue
                following = change.shift(-1)
                spikes.loc[group.index] = (change.abs().gt(threshold) & following.abs().gt(threshold) & (change * following).lt(0))
        flag(spikes, "isolated_jump_review")

        report = data[["station_id", "station_name", "datetime", "date"]].copy()
        report["variable"] = variable
        report["value"] = raw
        report["qa_reason"] = flags
        report["qa_status"] = np.select(
            [flags.eq("missing"), flags.eq("invalid_numeric"), flags.eq("no_flag")],
            ["missing", "invalid_numeric", "no_flag"],
            default="review"
        )
        reports.append(report)

    return pd.concat(reports, ignore_index=True)


def summarize_ground(report):
    keys = ["station_id", "station_name", "variable"]
    counts = report.groupby(keys + ["qa_status"], dropna=False).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["missing", "invalid_numeric", "review", "no_flag"], fill_value=0)
    counts["records"] = counts.sum(axis=1)
    counts["observed"] = counts["review"] + counts["no_flag"]
    last = report.loc[report["qa_status"].isin(["review", "no_flag"])].groupby(keys, dropna=False)["date"].max()
    counts["last_numeric_date"] = last
    return counts.reset_index()


def yearly_coverage(report):
    daily = report.assign(numeric=report["qa_status"].isin(["review", "no_flag"]))
    daily = daily.groupby(["station_id", "station_name", "date"], dropna=False)["numeric"].any().reset_index()
    daily["year"] = daily["date"].dt.year
    keys = ["station_id", "station_name", "year"]
    result = daily.groupby(keys, dropna=False).agg(recorded_days=("date", "size"), days_with_values=("numeric", "sum"), first_record=("date", "min"), last_record=("date", "max"))
    result["last_numeric_date"] = daily.loc[daily["numeric"]].groupby(keys, dropna=False)["date"].max()
    result["days_without_values"] = result["recorded_days"] - result["days_with_values"]
    return result.reset_index()
