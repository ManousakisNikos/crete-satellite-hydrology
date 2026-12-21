import hashlib
import io
import json
import math
import sys
import tarfile
import webbrowser
from pathlib import Path
from tempfile import TemporaryDirectory

import folium
import numpy as np
import pandas as pd
import rasterio

from rasterio.transform import array_bounds
from rasterio.warp import (
    Resampling,
    calculate_default_transform,
    reproject,
    transform_bounds
)

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from crete_hydro.satellite.api_client import SentinelHubClient
from dashboard_rasters import colorize, rgb_image


EVALSCRIPT = """//VERSION=3
const expected = __EXPECTED__;

function setup() {
    return {
        input: ["B02", "B03", "B04", "B08", "dataMask"],
        mosaicking: Mosaicking.TILE,
        output: {
            id: "spectral",
            bands: 6,
            sampleType: "FLOAT32"
        }
    };
}

function evaluatePixel(samples, scenes) {
    for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        const tile = scenes.tiles[i] || {};
        const id = String(
            tile.productId || tile.sentinel2ProductId || ""
        ).replace(/\\.SAFE$/i, "");

        if (s.dataMask === 1 && expected.includes(id)) {
            return [s.B02, s.B03, s.B04, s.B08, 1, i + 1];
        }
    }

    return [0, 0, 0, 0, 0, 0];
}

function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
    outputMetadata.userData = {tiles: scenes.tiles};
}
"""


def build_request(acquisition, bbox, resolution):
    expected = sorted({
        str(p).removesuffix(".SAFE")
        for p in json.loads(acquisition["item_ids"])
    })

    lon = (bbox["min_lon"] + bbox["max_lon"]) / 2
    crs = 32600 + int((lon + 180) // 6) + 1

    west, south, east, north = transform_bounds(
        "EPSG:4326",
        f"EPSG:{crs}",
        bbox["min_lon"],
        bbox["min_lat"],
        bbox["max_lon"],
        bbox["max_lat"]
    )

    west = math.floor(west / resolution) * resolution
    south = math.floor(south / resolution) * resolution
    east = math.ceil(east / resolution) * resolution
    north = math.ceil(north / resolution) * resolution

    width = round((east - west) / resolution)
    height = round((north - south) / resolution)

    if not (0 < width <= 2500 and 0 < height <= 2500):
        raise ValueError("Invalid image dimensions")

    start = pd.Timestamp(
        acquisition["request_from"]
    ).floor("s").strftime("%Y-%m-%dT%H:%M:%SZ")

    end = pd.Timestamp(
        acquisition["request_to"]
    ).ceil("s").strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = {
        "input": {
            "bounds": {
                "bbox": [west, south, east, north],
                "properties": {
                    "crs": f"http://www.opengis.net/def/crs/EPSG/0/{crs}"
                }
            },
            "data": [{
                "type": "sentinel-2-l1c",
                "dataFilter": {
                    "timeRange": {
                        "from": start,
                        "to": end
                    }
                },
                "processing": {
                    "upsampling": "NEAREST",
                    "downsampling": "NEAREST"
                }
            }]
        },
        "output": {
            "width": width,
            "height": height,
            "responses": [
                {
                    "identifier": "spectral",
                    "format": {"type": "image/tiff"}
                },
                {
                    "identifier": "userdata",
                    "format": {"type": "application/json"}
                }
            ]
        },
        "evalscript": EVALSCRIPT.replace(
            "__EXPECTED__", json.dumps(expected)
        )
    }

    return payload, expected, crs


def validate_raster(folder, payload, expected, crs):
    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    with rasterio.open(folder / "spectral.tif") as src:
        if (
            src.count != 6
            or src.crs is None
            or src.crs.to_epsg() != crs
            or src.width != payload["output"]["width"]
            or src.height != payload["output"]["height"]
            or not np.allclose(
                tuple(src.bounds),
                payload["input"]["bounds"]["bbox"],
                atol=0.01,
                rtol=0
            )
        ):
            raise ValueError("Unexpected raster grid")

        mask, indices = src.read([5, 6])

    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Invalid data mask")

    valid = mask == 1

    if not valid.any():
        raise ValueError("No matching satellite pixels")

    tiles = metadata.get("tiles", [])
    used = set()

    for index in np.unique(indices[valid]):
        if (
            not np.isfinite(index)
            or index != int(index)
            or not 1 <= int(index) <= len(tiles)
        ):
            raise ValueError("Invalid scene index")

        tile = tiles[int(index) - 1]

        product = str(
            tile.get("productId")
            or tile.get("sentinel2ProductId")
            or ""
        ).removesuffix(".SAFE")

        if product not in expected:
            raise ValueError(f"Unexpected product: {product}")

        used.add(product)

    return sorted(used), int(valid.sum()), valid.size



def get_cached_image(
    payload, expected, crs,
    prefix="s2",
    validator=validate_raster
):
    cache = ROOT / "outputs/imagery_cache"
    cache.mkdir(parents=True, exist_ok=True)

    key = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()[:20]

    folder = cache / f"{prefix}_{key}"

    if folder.is_dir():
        stats = validator(
            folder, payload, expected, crs
        )

        print("Cache hit: True")
        return folder, stats

    print("Cache hit: False")
    print("Requesting satellite imagery...", flush=True)

    client = SentinelHubClient()

    try:
        response = client.process(
            payload,
            accept="application/tar",
            timeout=180
        )
    finally:
        client.close()

    with TemporaryDirectory(dir=cache) as temporary:
        stage = Path(temporary) / "image"
        stage.mkdir()

        with tarfile.open(
            fileobj=io.BytesIO(response),
            mode="r:*"
        ) as archive:
            (stage / "spectral.tif").write_bytes(
                archive.extractfile("spectral.tif").read()
            )

            metadata = json.load(
                archive.extractfile("userdata.json")
            )

        (stage / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8"
        )

        (stage / "request.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8"
        )

        stats = validator(
            stage, payload, expected, crs
        )

        stage.rename(folder)

    return folder, stats



def project_image(image, src):
    transform, width, height = calculate_default_transform(
        src.crs,
        "EPSG:3857",
        src.width,
        src.height,
        *src.bounds
    )

    result = np.zeros(
        (height, width, 4),
        dtype=np.uint8
    )

    for i in range(4):
        reproject(
            source=image[..., i],
            destination=result[..., i],
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs="EPSG:3857",
            resampling=Resampling.nearest
        )

    west, south, east, north = transform_bounds(
        "EPSG:3857",
        "EPSG:4326",
        *array_bounds(height, width, transform)
    )

    return result, [[south, west], [north, east]]


def create_preview(folder, bbox):
    with rasterio.open(folder / "spectral.tif") as src:
        blue, green, red, nir, mask, indices = src.read()

        valid = mask == 1

        rgb, _ = rgb_image(
            np.stack([red, green, blue]),
            valid,
            0.3,
            0.55
        )

        denominator = nir + red

        ndvi = np.full(
            red.shape,
            np.nan,
            dtype=np.float32
        )

        ndvi_mask = (
            valid
            & (red >= 0)
            & (nir >= 0)
            & (denominator > 0)
        )

        np.divide(
            nir - red,
            denominator,
            out=ndvi,
            where=ndvi_mask
        )

        ndvi_image, _ = colorize(
            ndvi,
            ndvi_mask,
            -1,
            1,
            "RdYlGn"
        )

        rgb, bounds = project_image(rgb, src)
        ndvi_image, _ = project_image(ndvi_image, src)

        m = folium.Map(
            tiles=None,
            control_scale=True,
            max_zoom=19
        )

    folium.raster_layers.ImageOverlay(
        image=rgb,
        bounds=bounds,
        name="Sentinel-2 True Color",
        opacity=1.0,
        overlay=False,
        pixelated=True,
        show=True
    ).add_to(m)

    folium.raster_layers.ImageOverlay(
        image=ndvi_image,
        bounds=bounds,
        name="Sentinel-2 NDVI",
        opacity=1.0,
        overlay=False,
        pixelated=True,
        show=False
    ).add_to(m)

    folium.Rectangle(
        bounds=[
            [bbox["min_lat"], bbox["min_lon"]],
            [bbox["max_lat"], bbox["max_lon"]]
        ],
        color="#38bdf8",
        weight=2,
        fill=False,
        tooltip="bbox_01"
    ).add_to(m)

    stations = pd.read_csv(
        ROOT / "data/processed/spatial/station_registry.csv"
    )

    names = [
        name.strip()
        for name in bbox["stations"].split(",")
    ]

    stations = stations.loc[
        stations["station_name"].isin(names)
    ]

    station_layer = folium.FeatureGroup(
        name="Hydrological stations"
    )

    for station in stations.itertuples(index=False):
        folium.CircleMarker(
            location=[
                station.latitude,
                station.longitude
            ],
            radius=6,
            color="#38bdf8",
            fill=True,
            fill_opacity=0.9,
            tooltip=station.station_name
        ).add_to(station_layer)

    station_layer.add_to(m)

    folium.LayerControl().add_to(m)
    m.fit_bounds(bounds)

    preview = folder / "preview.html"
    m.save(str(preview))

    return preview


def main():
    period = "2018-06-01_2018-06-30"

    acquisitions = pd.read_csv(
        ROOT / "outputs/reports/stac_periods"
        / period / "satellite_acquisitions.csv"
    )

    acquisition = acquisitions.loc[
        acquisitions["sensor"].eq("S2")
        & acquisitions["bbox_id"].eq("bbox_01")
        & acquisitions["date"].eq("2018-06-02")
    ].sort_values("first_datetime").iloc[0]

    bboxes = pd.read_csv(
        ROOT / "data/processed/spatial/station_bboxes.csv"
    )

    bbox = bboxes.loc[
        bboxes["bbox_id"].eq("bbox_01")
    ].iloc[0]

    payload, expected, crs = build_request(
        acquisition, bbox, resolution=20
    )

    print("Satellite:", acquisition["platform"])
    print("Date:", acquisition["date"])
    print("Bounding box:", acquisition["bbox_id"])
    print("Resolution: 20 m")
    print("Width:", payload["output"]["width"])
    print("Height:", payload["output"]["height"])
    print("Expected products:", len(expected))

    folder, stats = get_cached_image(
        payload, expected, crs
    )

    products, valid, total = stats

    print("\nUSED PRODUCTS")

    for product in products:
        print(product)

    print("\nSTAC match: True")
    print("Valid pixels:", valid, "/", total)
    print("Coverage:", f"{100 * valid / total:.2f}%")

    preview = create_preview(folder, bbox)

    print("Saved:", folder)
    print("Preview:", preview)

    webbrowser.open(preview.resolve().as_uri())


if __name__ == "__main__":
    main()
