import json
import sys
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.ground.acquisition import load_sources
from crete_hydro.ground.harmonization import clean_station_data
from crete_hydro.spatial import coordinates, bboxes, points


REFERENCE = ROOT / "data" / "reference"
PROCESSED = ROOT / "data" / "processed"
SPATIAL = PROCESSED / "spatial"


@pytest.fixture(scope="module")
def synthetic_spatial(tmp_path_factory):
    root = tmp_path_factory.mktemp("spatial_pipeline")
    processed = root / "processed"
    processed.mkdir()
    spatial = processed / "spatial"
    _, selected = load_sources(REFERENCE / "api_sources.csv")
    rows = []
    for station in selected.itertuples(index=False):
        raw = pd.DataFrame([{
            "date": "01/06/2026",
            "time": "00:00:00",
            "water_level": "10.0"
        }])
        clean, _, _, _ = clean_station_data(raw, station.station_name, station.resource_id)
        rows.append(clean)
    pd.concat(rows, ignore_index=True).to_csv(
        processed / "hydrological_measurements_api.csv", index=False
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(coordinates, "REFERENCE", REFERENCE)
        patch.setattr(coordinates, "PROCESSED", processed)
        patch.setattr(coordinates, "OUTPUT", spatial)
        patch.setattr(bboxes, "SPATIAL_DIR", spatial)
        patch.setattr(bboxes, "REFERENCE_FILE", REFERENCE / "station_bboxes.csv")
        patch.setattr(points, "SPATIAL_DIR", spatial)
        coordinates.main()
        bboxes.main()
        points.main()
    return spatial


@pytest.fixture(params=["synthetic", pytest.param("local", marks=pytest.mark.integration)])
def spatial_folder(request):
    if request.param == "synthetic":
        return request.getfixturevalue("synthetic_spatial")
    if not SPATIAL.exists():
        pytest.skip("Run the ground and spatial pipelines to enable local-data checks")
    return SPATIAL


def test_station_sources():
    sources, selected = load_sources(
        REFERENCE / "api_sources.csv"
    )

    assert len(sources) == 14
    assert len(selected) == 10
    assert selected["resource_id"].is_unique
    assert selected["station_name"].is_unique


def test_harmonization():
    raw = pd.DataFrame([
        {
            "date": "01/06/2026",
            "time": "00:00:00",
            "entry_id": 1,
            "temperature": "18.0",
            "conductivity": "1,25"
        },
        {
            "date": "01/06/2026",
            "time": "00:00:00",
            "entry_id": 2,
            "temperature": "18.5",
            "conductivity": "1,50"
        },
        {
            "date": "invalid",
            "time": "00:00:00",
            "entry_id": 3,
            "temperature": "20.0"
        }
    ])

    clean, raw_count, invalid, duplicates = clean_station_data(
        raw,
        "Test Station",
        "test-resource"
    )

    assert raw_count == 3
    assert invalid == 1
    assert duplicates == 1
    assert len(clean) == 1
    assert clean.iloc[0]["water_temperature"] == 18.5
    assert clean.iloc[0]["conductivity"] == 1.5


def test_spatial_measurements(spatial_folder):
    registry = pd.read_csv(
        spatial_folder / "station_registry.csv"
    )

    measurements = pd.read_csv(
        spatial_folder / "hydrological_measurements_api_spatial.csv"
    )

    active = registry[
        registry["active"].astype(str).str.lower() == "true"
    ]

    assert len(registry) == 14
    assert len(active) == 10
    assert registry["station_id"].is_unique

    assert set(measurements["station_id"]) == set(active["station_id"])

    assert measurements["longitude"].notna().all()
    assert measurements["latitude"].notna().all()

    assert not measurements.duplicated(
        ["station_id", "datetime"]
    ).any()

    assert (
        measurements["projected_crs"] == "EPSG:2100"
    ).all()

    assert (
        measurements["geographic_crs"] == "EPSG:4326"
    ).all()


def test_bounding_boxes(spatial_folder):
    current = pd.read_csv(
        spatial_folder / "station_bboxes.csv"
    )

    reference = pd.read_csv(
        REFERENCE / "station_bboxes.csv"
    )

    assert len(current) == 5

    def groups(data):
        return {
            frozenset(
                name.strip()
                for name in value.split(",")
            ): row
            for _, row in data.iterrows()
            for value in [row["stations"]]
        }

    current_groups = groups(current)
    reference_groups = groups(reference)

    assert set(current_groups) == set(reference_groups)

    all_names = [
        name
        for group in current_groups
        for name in group
    ]

    assert len(all_names) == 10
    assert len(set(all_names)) == 10

    for group, old in reference_groups.items():
        new = current_groups[group]

        for column in [
            "min_lon",
            "min_lat",
            "max_lon",
            "max_lat"
        ]:
            assert abs(
                new[column] - old[column]
            ) < 1e-7


def test_station_geojson(spatial_folder):
    geojson_file = (
        spatial_folder / "hydrological_station_points.geojson"
    )

    with open(geojson_file, encoding="utf-8") as file:
        geojson = json.load(file)

    features = geojson["features"]

    assert geojson["type"] == "FeatureCollection"
    assert len(features) == 10

    ids = set()

    for feature in features:
        assert feature["geometry"]["type"] == "Point"

        properties = feature["properties"]
        longitude, latitude = feature["geometry"]["coordinates"]

        assert longitude == properties["longitude"]
        assert latitude == properties["latitude"]
        assert properties["station_id"].startswith("apdkritis:")

        ids.add(properties["station_id"])

    assert len(ids) == 10
