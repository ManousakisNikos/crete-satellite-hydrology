from pathlib import Path

import pandas as pd
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[3]
REFERENCE = ROOT / "data" / "reference"
PROCESSED = ROOT / "data" / "processed"
OUTPUT = PROCESSED / "spatial"


def prepare_coordinates(path):
    coordinates = pd.read_csv(
        path,
        encoding="utf-8-sig"
    )

    coordinates.columns = coordinates.columns.str.strip()

    coordinates = coordinates.rename(columns={
        "X(EGSA)": "x_egsa87",
        "Y(EGSA)": "y_egsa87"
    })

    required = {"station_name", "x_egsa87", "y_egsa87"}

    if not required.issubset(coordinates.columns):
        raise ValueError("Missing coordinate columns")

    coordinates["station_name"] = (
        coordinates["station_name"].astype(str).str.strip()
    )

    if coordinates["station_name"].duplicated().any():
        raise ValueError("Duplicate station names")

    for column in ["x_egsa87", "y_egsa87"]:
        coordinates[column] = pd.to_numeric(
            coordinates[column]
            .astype(str)
            .str.replace(",", ".", regex=False),
            errors="coerce"
        )

    if coordinates[["x_egsa87", "y_egsa87"]].isna().any().any():
        raise ValueError("Invalid station coordinates")

    transformer = Transformer.from_crs(
        "EPSG:2100",
        "EPSG:4326",
        always_xy=True
    )

    longitude, latitude = transformer.transform(
        coordinates["x_egsa87"].to_numpy(),
        coordinates["y_egsa87"].to_numpy()
    )

    coordinates["longitude"] = longitude.round(6)
    coordinates["latitude"] = latitude.round(6)
    coordinates["projected_crs"] = "EPSG:2100"
    coordinates["geographic_crs"] = "EPSG:4326"

    return coordinates


def build_registry(coordinates, sources):
    sources = sources.copy()

    sources.columns = sources.columns.str.strip()
    sources["station_name"] = sources["station_name"].str.strip()

    if sources["station_name"].duplicated().any():
        raise ValueError("Duplicate station names in sources")

    registry = sources.merge(
        coordinates,
        on="station_name",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if not registry["_merge"].eq("both").all():
        raise ValueError("Stations missing coordinates")

    registry = registry.drop(columns="_merge")
    registry["station_id"] = "apdkritis:" + registry["resource_id"]
    registry["active"] = (
        registry["include"].str.lower().eq("yes")
    )

    return registry


def add_spatial_information(measurements, registry):
    active_stations = registry[registry["active"]].copy()

    columns = [
        "station_id",
        "station_name",
        "resource_id",
        "longitude",
        "latitude",
        "x_egsa87",
        "y_egsa87",
        "projected_crs",
        "geographic_crs"
    ]

    spatial = measurements.merge(
        active_stations[columns],
        left_on=["source_file", "station_name"],
        right_on=["resource_id", "station_name"],
        how="left",
        validate="many_to_one",
        indicator=True
    )

    if not spatial["_merge"].eq("both").all():
        raise ValueError("Some measurements have no matching station")

    spatial = spatial.drop(
        columns=["resource_id", "_merge"]
    )

    first_columns = [
        "station_id",
        "station_name",
        "longitude",
        "latitude",
        "x_egsa87",
        "y_egsa87",
        "projected_crs",
        "geographic_crs"
    ]

    other_columns = [
        column for column in spatial.columns
        if column not in first_columns
    ]

    return spatial[first_columns + other_columns]


def main():
    coordinates = prepare_coordinates(
        REFERENCE / "station_coordinates.csv"
    )

    sources = pd.read_csv(
        REFERENCE / "api_sources.csv",
        encoding="utf-8-sig",
        dtype=str
    ).fillna("")

    measurements = pd.read_csv(
        PROCESSED / "hydrological_measurements_api.csv",
        encoding="utf-8-sig"
    )

    registry = build_registry(coordinates, sources)

    spatial = add_spatial_information(
        measurements,
        registry
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    coordinates.to_csv(
        OUTPUT / "station_coordinates_processed.csv",
        index=False,
        encoding="utf-8-sig"
    )

    registry.to_csv(
        OUTPUT / "station_registry.csv",
        index=False,
        encoding="utf-8-sig"
    )

    spatial.to_csv(
        OUTPUT / "hydrological_measurements_api_spatial.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("Registered stations:", len(registry))
    print("Active stations:", int(registry["active"].sum()))
    print("Measurements:", len(spatial))
    print("Unique measured stations:", spatial["station_id"].nunique())
    print("Missing coordinates:", spatial["longitude"].isna().sum())
    print()
    print(spatial.head().to_string(index=False))
    print()
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
