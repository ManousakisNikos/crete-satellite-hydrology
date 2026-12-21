import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from crete_hydro.satellite.sentinel1 import acquisition_id, extract_station_pixels


EVALSCRIPT = """//VERSION=3
function setup() {
    return {
        input: ["VV", "VH", "dataMask", "localIncidenceAngle", "shadowMask"],
        mosaicking: Mosaicking.ORBIT,
        output: [
            {id: "radar", bands: 3, sampleType: "FLOAT32"},
            {id: "quality", bands: 3, sampleType: "FLOAT32"}
        ]
    };
}

function evaluatePixel(samples) {
    for (let i = 0; i < samples.length; i++) {
        let s = samples[i];

        if (s.dataMask === 1) {
            return {
                radar: [s.VV, s.VH, s.dataMask],
                quality: [s.localIncidenceAngle, Number(s.shadowMask), i]
            };
        }
    }

    return {
        radar: [0, 0, 0],
        quality: [-1, -1, -1]
    };
}

function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
    outputMetadata.userData = {orbits: scenes.orbits};
}
"""


def normalize_product(value):
    return str(value or "").removesuffix(".SAFE").removesuffix("_COG")


def sample_filename(acquisition, station):
    identifier = acquisition_id(
        acquisition["first_datetime"],
        acquisition["platform"],
        acquisition["absolute_orbit"]
    )

    timestamp = pd.Timestamp(
        acquisition["first_datetime"]
    ).strftime("%Y%m%dT%H%M%S")

    station_key = str(station["station_id"]).split(":")[-1]

    return f"{acquisition['bbox_id']}_{identifier}_{timestamp}_{station_key}.tif"


def extract_api_station(client, acquisition, station, output_dir):
    output_dir = Path(output_dir)

    lon = float(station["longitude"])
    lat = float(station["latitude"])

    crs = 32600 + int((lon + 180) // 6) + 1

    x, y = Transformer.from_crs(
        "EPSG:4326", crs, always_xy=True
    ).transform(lon, lat)

    start = pd.Timestamp(
        acquisition["request_from"]
    ).floor("s").strftime("%Y-%m-%dT%H:%M:%SZ")

    end = pd.Timestamp(
        acquisition["request_to"]
    ).ceil("s").strftime("%Y-%m-%dT%H:%M:%SZ")

    direction = str(acquisition["orbit_state"]).upper()

    if direction not in {"ASCENDING", "DESCENDING"}:
        raise ValueError("Missing orbit direction")

    payload = {
        "input": {
            "bounds": {
                "bbox": [x-25, y-25, x+25, y+25],
                "properties": {
                    "crs": f"http://www.opengis.net/def/crs/EPSG/0/{crs}"
                }
            },
            "data": [{
                "type": "sentinel-1-grd",
                "dataFilter": {
                    "timeRange": {
                        "from": start,
                        "to": end
                    },
                    "acquisitionMode": "IW",
                    "polarization": "DV",
                    "resolution": "HIGH",
                    "orbitDirection": direction
                },
                "processing": {
                    "orthorectify": True,
                    "backCoeff": "GAMMA0_TERRAIN",
                    "demInstance": "COPERNICUS_30",
                    "speckleFilter": {
                        "type": "NONE"
                    }
                }
            }]
        },
        "output": {
            "width": 5,
            "height": 5,
            "responses": [
                {
                    "identifier": "radar",
                    "format": {"type": "image/tiff"}
                },
                {
                    "identifier": "quality",
                    "format": {"type": "image/tiff"}
                },
                {
                    "identifier": "userdata",
                    "format": {"type": "application/json"}
                }
            ]
        },
        "evalscript": EVALSCRIPT
    }

    data = client.process(payload, accept="application/tar")

    with tarfile.open(
        fileobj=io.BytesIO(data), mode="r:*"
    ) as archive:
        radar = archive.extractfile("radar.tif").read()
        quality = archive.extractfile("quality.tif").read()
        metadata = json.load(
            archive.extractfile("userdata.json")
        )

    name = sample_filename(acquisition, station)

    raster_dir = output_dir / "rasters"
    quality_dir = output_dir / "quality"
    metadata_dir = output_dir / "metadata"

    for folder in (raster_dir, quality_dir, metadata_dir):
        folder.mkdir(parents=True, exist_ok=True)

    image_file = raster_dir / name
    quality_file = quality_dir / name

    image_file.write_bytes(radar)
    quality_file.write_bytes(quality)

    (metadata_dir / f"{Path(name).stem}.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    record = extract_station_pixels(
        image_file,
        pd.DataFrame([station]),
        acquisition["bbox_id"],
        acquisition["first_datetime"]
    )[0]

    with rasterio.open(image_file) as r, rasterio.open(quality_file) as q:
        if (
            q.count != 3
            or q.crs != r.crs
            or q.transform != r.transform
            or (q.width, q.height) != (5, 5)
            or (r.width, r.height) != (5, 5)
        ):
            raise ValueError("Invalid radar or quality grid")

        if record["inside_image"]:
            angle, shadow, index = q.read()[
                :, record["pixel_row"], record["pixel_column"]
            ]
        else:
            angle, shadow, index = -1, -1, -1

    orbits = metadata.get("orbits", [])

    i = (
        int(index)
        if np.isfinite(index) and index >= 0 and index == int(index)
        else -1
    )

    tiles = (
        orbits[i].get("tiles", [])
        if 0 <= i < len(orbits)
        else []
    )

    raw_ids = [
        tile.get("sentinel1ProductId")
        for tile in tiles
    ]

    products = {
        normalize_product(p)
        for p in raw_ids
    }

    expected = {
        normalize_product(p)
        for p in json.loads(acquisition["item_ids"])
    }

    match = bool(
        products
        and "" not in products
        and products.issubset(expected)
    )

    vv, vh = record["vv"], record["vh"]

    radar_valid = bool(
        record["valid_data"]
        and vv > 0
        and vh > 0
    )

    record.update({
        "collection": acquisition["collection"],
        "platform": acquisition["platform"],
        "orbit_state": acquisition["orbit_state"],
        "absolute_orbit": acquisition["absolute_orbit"],
        "relative_orbit": acquisition["relative_orbit"],
        "stac_item_ids": acquisition["item_ids"],
        "product_id": (
            next(iter(products))
            if match and len(products) == 1
            else None
        ),
        "orbit_product_ids": json.dumps(raw_ids),
        "stac_product_match": match,
        "vv_db": float(10*np.log10(vv)) if vv > 0 else np.nan,
        "vh_db": float(10*np.log10(vh)) if vh > 0 else np.nan,
        "local_incidence_angle": float(angle),
        "shadow_mask": float(shadow),
        "radar_valid": radar_valid,
        "radar_qa_valid": bool(
            radar_valid
            and match
            and shadow == 0
            and 0 < angle < 90
        ),
        "backscatter_coefficient": "GAMMA0_TERRAIN",
        "source_type": "sentinel_hub_process_api",
        "raster_path": str(image_file.relative_to(output_dir))
    })

    return record
