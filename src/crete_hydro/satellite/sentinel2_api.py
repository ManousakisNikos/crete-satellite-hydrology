import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.windows import Window

from crete_hydro.satellite.sentinel2 import BANDS, acquisition_id, extract_station_pixels


EVALSCRIPT = """//VERSION=3
function setup() {
    return {
        input: [{ bands: __INPUT__ }],
        mosaicking: Mosaicking.TILE,
        output: [
            { id: "spectral", bands: 14, sampleType: "FLOAT32" },
            { id: "quality", bands: 3, sampleType: "FLOAT32" }
        ]
    };
}

function evaluatePixel(samples) {
    for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        if (s.dataMask === 1) {
            return {
                spectral: [__SPECTRAL__],
                quality: [s.CLM, s.CLP, i]
            };
        }
    }
    return {
        spectral: Array(14).fill(0),
        quality: [255, 255, -1]
    };
}

function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
    outputMetadata.userData = { tiles: scenes.tiles };
}
""".replace(
    "__INPUT__", json.dumps(BANDS + ["CLM", "CLP", "dataMask"])
).replace(
    "__SPECTRAL__", ", ".join("s." + band for band in BANDS + ["dataMask"])
)


def sample_filename(acquisition, station):
    timestamp = pd.Timestamp(acquisition["first_datetime"]).strftime("%Y%m%dT%H%M%S")
    identifier = acquisition_id(
        acquisition["first_datetime"], acquisition["platform"], acquisition["absolute_orbit"]
    )
    station_key = str(station["station_id"]).split(":")[-1]
    return f"{acquisition['bbox_id']}_{identifier}_{timestamp}_{station_key}.tif"


def extract_api_station(client, acquisition, station, output_dir):
    output_dir = Path(output_dir)
    lon = float(station["longitude"])
    lat = float(station["latitude"])
    utm_zone = int((lon + 180) // 6) + 1
    crs_code = 32600 + utm_zone
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{crs_code}", always_xy=True)
    x, y = transformer.transform(lon, lat)

    start = pd.to_datetime(acquisition["request_from"], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    end = pd.to_datetime(acquisition["request_to"], utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = {
        "input": {
            "bounds": {
                "bbox": [x - 25, y - 25, x + 25, y + 25],
                "properties": {
                    "crs": f"http://www.opengis.net/def/crs/EPSG/0/{crs_code}"
                }
            },
            "data": [{
                "type": "sentinel-2-l1c",
                "dataFilter": {
                    "timeRange": {"from": start, "to": end},
                    "mosaickingOrder": "mostRecent"
                }
            }]
        },
        "output": {
            "width": 5,
            "height": 5,
            "responses": [
                {"identifier": "spectral", "format": {"type": "image/tiff"}},
                {"identifier": "quality", "format": {"type": "image/tiff"}},
                {"identifier": "userdata", "format": {"type": "application/json"}}
            ]
        },
        "evalscript": EVALSCRIPT
    }

    data = client.process(payload, accept="application/tar")

    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        spectral_file = archive.extractfile("spectral.tif")
        quality_file = archive.extractfile("quality.tif")
        metadata_file = archive.extractfile("userdata.json")

        if spectral_file is None or quality_file is None or metadata_file is None:
            raise ValueError("Incomplete Process API response")

        spectral_bytes = spectral_file.read()
        quality_bytes = quality_file.read()
        metadata = json.load(metadata_file)

    name = sample_filename(acquisition, station)
    raster_dir = output_dir / "rasters"
    metadata_dir = output_dir / "metadata"
    raster_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    image_file = raster_dir / name
    image_file.write_bytes(spectral_bytes)

    (metadata_dir / f"{Path(name).stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    record = extract_station_pixels(
        image_file,
        pd.DataFrame([station]),
        acquisition["bbox_id"],
        acquisition["first_datetime"]
    )[0]

    with MemoryFile(quality_bytes) as memory:
        with memory.open() as raster:
            if raster.count != 3 or raster.crs is None or raster.width != 5 or raster.height != 5:
                raise ValueError("Invalid quality raster")

            coords = Transformer.from_crs("EPSG:4326", raster.crs, always_xy=True)
            px, py = coords.transform(lon, lat)
            row, col = raster.index(px, py)

            if not (0 <= row < raster.height and 0 <= col < raster.width):
                raise ValueError("Station outside quality raster")

            clm, clp, scene_index = raster.read(
                window=Window(col, row, 1, 1)
            )[:, 0, 0]

    tiles = metadata.get("tiles", [])
    index = int(scene_index) if np.isfinite(scene_index) else -1
    scene = tiles[index] if 0 <= index < len(tiles) else {}

    product_id = str(scene.get("productId") or "").removesuffix(".SAFE")
    expected = set(json.loads(acquisition["item_ids"]))
    product_match = bool(product_id and product_id in expected)

    red, nir = record["B04"], record["B08"]
    ndvi = np.nan

    if (
        record["spectral_valid"]
        and np.isfinite(red)
        and np.isfinite(nir)
        and red >= 0
        and nir >= 0
        and red + nir > 0
    ):
        ndvi = (nir - red) / (nir + red)

    ndvi_valid = bool(np.isfinite(ndvi) and -1 <= ndvi <= 1)

    cloud_status = "unknown"

    if record["valid_data"] and clm == 0:
        cloud_status = "clear_candidate"
    elif record["valid_data"] and clm == 1:
        cloud_status = "cloud_detected"

    cloud_probability = (
        float(clp / 255)
        if np.isfinite(clp) and 0 <= clp <= 255 and clm != 255
        else np.nan
    )

    priority = classify_cloud_priority(cloud_status, cloud_probability)

    record.update({
        "collection": acquisition["collection"],
        "stac_item_ids": acquisition["item_ids"],
        "product_id": product_id,
        "stac_product_match": product_match,
        "tile_metadata_datetime": scene.get("date"),
        "clm": float(clm),
        "cloud_probability": cloud_probability,
        "cloud_status": cloud_status,
        "cloud_review_priority": priority,
        "ndvi": float(ndvi),
        "ndvi_valid": ndvi_valid,
        "source_type": "sentinel_hub_process_api",
        "raster_path": str(image_file.relative_to(output_dir))
    })

    return record




def classify_cloud_priority(cloud_status, probability):
    if not isinstance(cloud_status, str) or cloud_status != "clear_candidate":
        return "review_cloud_or_unknown"

    try:
        probability = float(probability)
    except (TypeError, ValueError):
        return "review_cloud_or_unknown"

    if not np.isfinite(probability) or not 0 <= probability <= 1:
        return "review_cloud_or_unknown"

    if probability >= 0.20:
        return "review_high_probability"

    return "preliminary_clear"
