from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

VARIABLES = [
    "conductivity",
    "water_temperature",
    "water_depth",
    "water_level",
    "dam_volume",
    "precipitation_sum",
    "absolute_level"
]


def add_site_key(data):
    data["longitude"] = pd.to_numeric(
        data["longitude"], errors="coerce"
    )

    data["latitude"] = pd.to_numeric(
        data["latitude"], errors="coerce"
    )

    data["site_key"] = (
        data["longitude"].round(6).astype(str)
        + "_"
        + data["latitude"].round(6).astype(str)
    )

    return data


def main():
    input_file = (
        ROOT / "data" / "processed" / "spatial"
        / "hydrological_measurements_api_spatial.csv"
    )

    registry_file = (
        ROOT / "data" / "processed" / "spatial"
        / "station_registry.csv"
    )

    output_dir = (
        ROOT / "outputs" / "reports"
        / "historical_coverage"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(input_file, low_memory=False)

    required = [
        "datetime", "longitude", "latitude"
    ] + VARIABLES

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data["date"] = pd.to_datetime(
        data["datetime"], errors="coerce"
    ).dt.normalize()

    data = data.dropna(
        subset=["date", "longitude", "latitude"]
    ).copy()

    data = add_site_key(data)

    for variable in VARIABLES:
        data[variable] = pd.to_numeric(
            data[variable], errors="coerce"
        )

    daily = data[["site_key", "date"]].copy()

    for variable in VARIABLES:
        daily[variable] = data[variable].notna()

    daily = (
        daily.groupby(
            ["site_key", "date"],
            as_index=False
        )[VARIABLES]
        .max()
    )

    names = {}

    if "station_name" in data.columns:
        names.update(
            data.dropna(subset=["station_name"])
            .drop_duplicates("site_key")
            .set_index("site_key")["station_name"]
            .to_dict()
        )

    if registry_file.exists():
        registry = pd.read_csv(registry_file)

        if {
            "longitude", "latitude", "station_name"
        }.issubset(registry.columns):
            registry = add_site_key(registry)

            names.update(
                registry.dropna(subset=["station_name"])
                .drop_duplicates("site_key")
                .set_index("site_key")["station_name"]
                .to_dict()
            )

    daily["station_name"] = (
        daily["site_key"]
        .map(names)
        .fillna(daily["site_key"])
    )

    daily["year"] = daily["date"].dt.year
    daily["month"] = (
        daily["date"].dt.to_period("M").astype(str)
    )

    daily["any_valid"] = daily[VARIABLES].any(axis=1)

    yearly = (
        daily.groupby("year")
        .agg(
            stations=("site_key", "nunique"),
            recorded_station_days=("date", "size"),
            valid_station_days=("any_valid", "sum")
        )
        .reset_index()
    )

    station_year = (
        daily.groupby(["station_name", "year"])
        .agg(
            recorded_days=("date", "size"),
            valid_days=("any_valid", "sum")
        )
        .reset_index()
    )

    station_month = (
        daily.groupby(["station_name", "month"])
        .agg(
            recorded_days=("date", "size"),
            valid_days=("any_valid", "sum")
        )
        .reset_index()
    )

    variable_year = (
        daily.groupby("year")[VARIABLES]
        .sum()
        .reset_index()
    )

    last_valid = (
        daily[daily["any_valid"]]
        .groupby("station_name")["date"]
        .max()
    )

    station_status = (
        daily.groupby("station_name")
        .agg(
            first_record=("date", "min"),
            last_record=("date", "max"),
            recorded_days=("date", "size"),
            valid_days=("any_valid", "sum")
        )
        .reset_index()
    )

    station_status["last_valid_date"] = (
        station_status["station_name"].map(last_valid)
    )

    reports = {
        "ground_coverage_by_year.csv": yearly,
        "ground_coverage_by_station_year.csv": station_year,
        "ground_coverage_by_station_month.csv": station_month,
        "ground_coverage_by_variable_year.csv": variable_year,
        "ground_station_status.csv": station_status
    }

    for filename, report in reports.items():
        report.to_csv(
            output_dir / filename,
            index=False,
            encoding="utf-8-sig"
        )

    print("Ground records:", len(data))
    print("Unique stations:", daily["site_key"].nunique())
    print("Unique station-days:", len(daily))

    print()
    print("Coverage by year:")
    print(yearly.to_string(index=False))

    print()
    print("Valid station-days by variable:")
    print(variable_year.to_string(index=False))

    print()
    print("Station status:")
    print(station_status.to_string(index=False))

    print()
    print("Reports saved:", output_dir)


if __name__ == "__main__":
    main()
