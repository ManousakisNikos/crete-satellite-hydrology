import numpy as np
import pandas as pd

from crete_hydro.fusion import GROUND_VARIABLES, build_master


FUSION_COLUMNS = GROUND_VARIABLES + [
    "acquisition_date", "ground_datetime",
    "ground_source_repository", "ground_source_file",
    "has_ground_record", "has_ground_values", "basic_pair_valid",
    "temporal_match_method", "qa_pair_valid"
]

QA_RULES = {
    "S1": (["radar_qa_valid"], "radar_status", "valid_radar"),
    "S2": (["spectral_valid", "ndvi_valid"], "cloud_review_priority", "preliminary_clear"),
    "S3": (["olci_qa_valid"], "olci_status", "preliminary_valid")
}


def strict_boolean(series):
    values = series.astype(str).str.strip().str.lower()
    if not values.isin(["true", "false"]).all():
        raise ValueError(f"Invalid boolean values: {series.name}")
    return values.eq("true")


def refresh_history_fusion(master, ground):
    if master.empty or not master["sensor"].isin(QA_RULES).all():
        raise ValueError("Invalid historical satellite records")

    ground = ground.copy()
    if ground.empty:
        raise ValueError("Ground dataset is empty")

    required = {"station_id", "datetime", *GROUND_VARIABLES}
    if not required.issubset(ground.columns):
        raise ValueError(f"Missing ground columns: {sorted(required - set(ground.columns))}")

    for column in GROUND_VARIABLES:
        values = pd.to_numeric(ground[column], errors="coerce")
        if (ground[column].notna() & ~np.isfinite(values)).any():
            raise ValueError(f"Invalid ground values: {column}")
        ground[column] = values

    satellite = master.drop(columns=FUSION_COLUMNS, errors="ignore").copy()
    satellite["valid_data"] = strict_boolean(satellite["valid_data"])
    satellite["stac_product_match"] = strict_boolean(satellite["stac_product_match"])

    ground = ground.loc[ground["station_id"].isin(satellite["station_id"])].copy()
    if ground.empty:
        raise ValueError("No ground station IDs match the historical dataset")

    result = build_master(satellite, ground)
    result["qa_pair_valid"] = False

    for sensor, (flags, status, accepted) in QA_RULES.items():
        selected = result["sensor"].eq(sensor)
        if not selected.any():
            continue
        rows = result.loc[selected]
        qa = rows["basic_pair_valid"] & rows["stac_product_match"]
        for flag in flags:
            qa &= strict_boolean(rows[flag])
        qa &= rows[status].eq(accepted)
        result.loc[selected, "qa_pair_valid"] = qa

    result = result.reindex(columns=list(dict.fromkeys([*master.columns, *result.columns])))
    return result
