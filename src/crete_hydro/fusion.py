import pandas as pd


GROUND_VARIABLES = [
    "conductivity",
    "water_temperature",
    "water_depth",
    "water_level",
    "dam_volume",
    "precipitation_sum",
    "absolute_level"
]

SATELLITE_KEY = [
    "bbox_id",
    "sensor",
    "image_file",
    "station_id"
]


def build_master(satellite, ground):
    satellite = satellite.copy()
    ground = ground.copy()

    if satellite.empty:
        raise ValueError("Satellite dataset is empty")

    if satellite["station_id"].isna().any():
        raise ValueError("Missing satellite station IDs")

    if satellite.duplicated(SATELLITE_KEY).any():
        raise ValueError("Duplicate satellite station-acquisition records")

    satellite_time = pd.to_datetime(
        satellite["acquisition_datetime"],
        utc=True,
        format="mixed",
        errors="coerce"
    )

    if satellite_time.isna().any():
        raise ValueError("Invalid satellite acquisition datetimes")

    satellite["acquisition_date"] = (
        satellite_time.dt.strftime("%Y-%m-%d")
    )

    ground["ground_datetime"] = pd.to_datetime(
        ground["datetime"],
        format="mixed",
        errors="coerce"
    )

    if ground["ground_datetime"].isna().any():
        raise ValueError("Invalid ground measurement datetimes")

    if ground["station_id"].isna().any():
        raise ValueError("Missing ground station IDs")

    ground["acquisition_date"] = (
        ground["ground_datetime"].dt.strftime("%Y-%m-%d")
    )

    target_dates = set(satellite["acquisition_date"])

    ground = ground[
        ground["acquisition_date"].isin(target_dates)
    ].copy()

    daily_key = ["station_id", "acquisition_date"]

    duplicates = ground[
        ground.duplicated(daily_key, keep=False)
    ]

    if not duplicates.empty:
        print(
            duplicates[
                daily_key + ["ground_datetime"]
            ].head(20).to_string(index=False)
        )

        raise ValueError(
            "Multiple ground measurements for the same station and date"
        )

    measurement_columns = [
        column
        for column in GROUND_VARIABLES
        if column in ground.columns
    ]

    if not measurement_columns:
        raise ValueError("No ground measurement variables found")

    ground_columns = (
        daily_key
        + ["ground_datetime"]
        + measurement_columns
    )

    for column in ["source_repository", "source_file"]:
        if column in ground.columns:
            ground_columns.append(column)

    selected_ground = ground[ground_columns].copy()

    selected_ground = selected_ground.rename(
        columns={
            "source_repository": "ground_source_repository",
            "source_file": "ground_source_file"
        }
    )

    master = satellite.merge(
        selected_ground,
        on=daily_key,
        how="left",
        validate="many_to_one",
        indicator=True
    )

    master["has_ground_record"] = (
        master["_merge"] == "both"
    )

    master = master.drop(columns=["_merge"])

    master["has_ground_values"] = (
        master[measurement_columns].notna().any(axis=1)
    )

    master["basic_pair_valid"] = (
        master["valid_data"].fillna(False).astype(bool)
        & master["has_ground_values"]
    )

    master["temporal_match_method"] = (
        "satellite_utc_date_to_api_recorded_date"
    )

    if len(master) != len(satellite):
        raise ValueError("Satellite record count changed during fusion")

    if master.duplicated(SATELLITE_KEY).any():
        raise ValueError("Duplicate records after fusion")

    return master
