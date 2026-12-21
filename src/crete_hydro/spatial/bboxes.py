from itertools import combinations
from pathlib import Path

import pandas as pd
from pyproj import Transformer


ROOT = Path(__file__).resolve().parents[3]
SPATIAL_DIR = ROOT / "data" / "processed" / "spatial"
REFERENCE_FILE = ROOT / "data" / "reference" / "station_bboxes.csv"

BBOX_SIZE_M = 24000
RESOLUTION_M = 10


def load_active_stations():
    registry = pd.read_csv(
        SPATIAL_DIR / "station_registry.csv"
    )

    measurements = pd.read_csv(
        SPATIAL_DIR / "hydrological_measurements_api_spatial.csv",
        usecols=["station_id"]
    )

    active = registry[
        registry["active"].astype(str).str.lower() == "true"
    ].copy()

    active = active[
        active["station_id"].isin(measurements["station_id"])
    ].copy()

    if active.empty:
        raise ValueError("No active stations found")

    if active["station_id"].duplicated().any():
        raise ValueError("Duplicate station IDs")

    if active[["x_egsa87", "y_egsa87"]].isna().any().any():
        raise ValueError("Missing projected coordinates")

    return active.reset_index(drop=True)


def subset_fits(indices, stations):
    subset = stations.iloc[list(indices)]

    width = subset["x_egsa87"].max() - subset["x_egsa87"].min()
    height = subset["y_egsa87"].max() - subset["y_egsa87"].min()

    return width <= BBOX_SIZE_M and height <= BBOX_SIZE_M


def find_station_groups(stations):
    indices = list(range(len(stations)))
    valid_groups = []

    for size in range(1, len(indices) + 1):
        for group in combinations(indices, size):
            if subset_fits(group, stations):
                valid_groups.append(group)

    valid_groups.sort(
        key=len,
        reverse=True
    )

    best_solution = None

    def search_cover(remaining, selected):
        nonlocal best_solution

        if not remaining:
            if (
                best_solution is None
                or len(selected) < len(best_solution)
            ):
                best_solution = selected.copy()
            return

        if (
            best_solution is not None
            and len(selected) >= len(best_solution)
        ):
            return

        target = min(remaining)

        for group in valid_groups:
            if target not in group:
                continue

            search_cover(
                remaining - set(group),
                selected + [group]
            )

    search_cover(set(indices), [])

    if best_solution is None:
        raise ValueError("Unable to cover all stations")

    return best_solution


def create_bboxes(stations, groups):
    transformer = Transformer.from_crs(
        "EPSG:2100",
        "EPSG:4326",
        always_xy=True
    )

    records = []

    for index, group in enumerate(groups, start=1):
        subset = stations.iloc[list(group)]

        center_x = (
            subset["x_egsa87"].min()
            + subset["x_egsa87"].max()
        ) / 2

        center_y = (
            subset["y_egsa87"].min()
            + subset["y_egsa87"].max()
        ) / 2

        half_size = BBOX_SIZE_M / 2

        corners = [
            (center_x - half_size, center_y - half_size),
            (center_x - half_size, center_y + half_size),
            (center_x + half_size, center_y - half_size),
            (center_x + half_size, center_y + half_size)
        ]

        transformed = [
            transformer.transform(x, y)
            for x, y in corners
        ]

        longitudes = [point[0] for point in transformed]
        latitudes = [point[1] for point in transformed]

        records.append({
            "bbox_id": f"bbox_{index:02d}",
            "min_lon": min(longitudes),
            "min_lat": min(latitudes),
            "max_lon": max(longitudes),
            "max_lat": max(latitudes),
            "stations": ", ".join(subset["station_name"]),
            "station_count": len(subset),
            "width_m": BBOX_SIZE_M,
            "height_m": BBOX_SIZE_M,
            "resolution_m": RESOLUTION_M,
            "expected_width_pixels": BBOX_SIZE_M // RESOLUTION_M,
            "expected_height_pixels": BBOX_SIZE_M // RESOLUTION_M
        })

    return pd.DataFrame(records)


def compare_with_reference(current):
    if not REFERENCE_FILE.exists():
        print("Reference bbox file not found, comparison skipped")
        return

    reference = pd.read_csv(REFERENCE_FILE)

    def station_group(value):
        return frozenset(
            name.strip()
            for name in value.split(",")
        )

    current_groups = {
        station_group(row["stations"]): row
        for _, row in current.iterrows()
    }

    reference_groups = {
        station_group(row["stations"]): row
        for _, row in reference.iterrows()
    }

    if set(current_groups) != set(reference_groups):
        raise ValueError("Station groups differ from reference")

    coordinate_columns = [
        "min_lon",
        "min_lat",
        "max_lon",
        "max_lat"
    ]

    for group, old_row in reference_groups.items():
        new_row = current_groups[group]

        for column in coordinate_columns:
            difference = abs(
                float(old_row[column]) - float(new_row[column])
            )

            if difference > 1e-7:
                raise ValueError(
                    f"BBox coordinate mismatch: {column}"
                )

    print("Reference comparison: MATCH")


def main():
    stations = load_active_stations()
    groups = find_station_groups(stations)
    bboxes = create_bboxes(stations, groups)

    covered = [
        index
        for group in groups
        for index in group
    ]

    if set(covered) != set(range(len(stations))):
        raise ValueError("Some stations are not covered")

    compare_with_reference(bboxes)

    output_file = SPATIAL_DIR / "station_bboxes.csv"

    bboxes.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print()
    print("Active stations:", len(stations))
    print("Bounding boxes:", len(bboxes))
    print("Coverage:", len(set(covered)), "/", len(stations))
    print()

    for row in bboxes.itertuples(index=False):
        print(row.bbox_id, ":", row.stations)

    print()
    print("Saved:", output_file)


if __name__ == "__main__":
    main()
