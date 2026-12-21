from pathlib import Path

import geopandas as gpd
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SPATIAL_DIR = ROOT / "data" / "processed" / "spatial"


def create_station_points(registry):
    stations = registry[
        registry["active"].astype(str).str.lower() == "true"
    ].copy()

    if stations.empty:
        raise ValueError("No active stations found")

    if stations["station_id"].duplicated().any():
        raise ValueError("Duplicate station IDs")

    if stations[["longitude", "latitude"]].isna().any().any():
        raise ValueError("Missing station coordinates")

    columns = [
        "station_id",
        "station_name",
        "resource_id",
        "longitude",
        "latitude",
        "x_egsa87",
        "y_egsa87"
    ]

    stations = stations[columns].copy()

    points = gpd.GeoDataFrame(
        stations,
        geometry=gpd.points_from_xy(
            stations["longitude"],
            stations["latitude"]
        ),
        crs="EPSG:4326"
    )

    return points


def main():
    registry = pd.read_csv(
        SPATIAL_DIR / "station_registry.csv"
    )

    points = create_station_points(registry)

    output_file = (
        SPATIAL_DIR / "hydrological_station_points.geojson"
    )

    points.to_file(
        output_file,
        driver="GeoJSON"
    )

    print("Stations:", len(points))
    print("CRS:", points.crs)
    print("Geometry types:", points.geom_type.unique().tolist())
    print()
    print(points[["station_name", "longitude", "latitude"]].to_string(index=False))
    print()
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
