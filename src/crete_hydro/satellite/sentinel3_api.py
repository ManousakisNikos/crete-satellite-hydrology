import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

from crete_hydro.satellite.sentinel3 import BANDS, acquisition_id, extract_station_pixels


API_BANDS = [f"B{i:02d}" for i in range(1, 22)]

FLAGS = [
    "invalid", "cosmetic", "duplicated", "dubious",
    "straylight_risk", "sun_glint_risk", "bright", "saturated_any"
]

EVALSCRIPT = """//VERSION=3
const expected = __EXPECTED__;
const bands = __BANDS__;

function setup() {
    return {
        input: [{
            bands: bands.concat(["QUALITY_FLAGS", "dataMask"]),
            units: bands.map(b => "RADIANCE").concat(["DN", "DN"])
        }],
        mosaicking: Mosaicking.TILE,
        output: [
            {id: "spectral", bands: 21, sampleType: "FLOAT32"},
            {id: "quality", bands: 12, sampleType: "UINT16"}
        ]
    };
}

function evaluatePixel(samples, scenes) {
    let selected = -1;

    for (let i = 0; i < samples.length; i++) {
        if (samples[i].dataMask !== 1) continue;

        let id = String(scenes.tiles[i].sentinel3ProductId || "").replace(/\\.SEN3$/i, "");

        if (selected === -1) selected = i;

        if (expected.includes(id)) {
            selected = i;
            break;
        }
    }

    if (selected === -1) {
        return {
            spectral: Array(21).fill(0),
            quality: Array(12).fill(0)
        };
    }

    let s = samples[selected];
    let q = decodeS3OLCIQualityFlags(s.QUALITY_FLAGS);
    let saturated = bands.some(b => q["saturated" + b] === 1);

    return {
        spectral: bands.map(b => s[b]),
        quality: [
            1, selected + 1,
            s.QUALITY_FLAGS & 65535,
            s.QUALITY_FLAGS >>> 16,
            q.invalid, q.cosmetic, q.duplicated,
            q.dubious, q.straylight_risk,
            q.sun_glint_risk, q.bright,
            Number(saturated)
        ]
    };
}

function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
    outputMetadata.userData = {tiles: scenes.tiles};
}
"""


def normalize_product(value):
    return str(value or "").removesuffix(".SEN3")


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

    expected = {
        normalize_product(p)
        for p in json.loads(acquisition["item_ids"])
    }

    lon = float(station["longitude"])
    lat = float(station["latitude"])

    crs = 32600 + int((lon + 180) // 6) + 1

    x, y = Transformer.from_crs(
        4326, crs, always_xy=True
    ).transform(lon, lat)

    start = (
        pd.Timestamp(acquisition["first_datetime"])
        - pd.Timedelta(minutes=1)
    ).floor("s")

    end = (
        pd.Timestamp(acquisition["last_datetime"])
        + pd.Timedelta(minutes=5)
    ).ceil("s")

    start = start.strftime("%Y-%m-%dT%H:%M:%SZ")
    end = end.strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = {
        "input": {
            "bounds": {
                "bbox": [x-450, y-450, x+450, y+450],
                "properties": {
                    "crs": f"http://www.opengis.net/def/crs/EPSG/0/{crs}"
                }
            },
            "data": [{
                "type": "sentinel-3-olci",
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
            "width": 3,
            "height": 3,
            "responses": [
                {"identifier": "spectral", "format": {"type": "image/tiff"}},
                {"identifier": "quality", "format": {"type": "image/tiff"}},
                {"identifier": "userdata", "format": {"type": "application/json"}}
            ]
        },
        "evalscript": EVALSCRIPT.replace(
            "__EXPECTED__", json.dumps(sorted(expected))
        ).replace(
            "__BANDS__", json.dumps(API_BANDS)
        )
    }

    data = client.process(payload, accept="application/tar")

    with tarfile.open(
        fileobj=io.BytesIO(data), mode="r:*"
    ) as archive:
        spectral = archive.extractfile("spectral.tif").read()
        quality = archive.extractfile("quality.tif").read()
        metadata = json.load(archive.extractfile("userdata.json"))

    name = sample_filename(acquisition, station)

    image_file = output_dir / "rasters" / name
    quality_file = output_dir / "quality" / name
    metadata_file = output_dir / "metadata" / f"{Path(name).stem}.json"

    for path in (image_file, quality_file, metadata_file):
        path.parent.mkdir(parents=True, exist_ok=True)

    image_file.write_bytes(spectral)
    quality_file.write_bytes(quality)

    metadata_file.write_text(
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
            q.count != 12
            or q.dtypes != ("uint16",) * 12
            or q.crs != r.crs
            or q.transform != r.transform
            or (q.width, q.height) != (3, 3)
            or (r.width, r.height) != (3, 3)
        ):
            raise ValueError("Invalid OLCI quality grid")

        if not record["inside_image"]:
            raise ValueError("Station outside OLCI grid")

        values = q.read()[
            :, record["pixel_row"], record["pixel_column"]
        ]

    mask, index, low, high = map(int, values[:4])

    raw_flags = low + (high << 16)

    flags = dict(zip(FLAGS, map(int, values[4:])))

    tiles = metadata.get("tiles", [])

    scene = (
        tiles[index-1]
        if 1 <= index <= len(tiles)
        else {}
    )

    product = normalize_product(scene.get("sentinel3ProductId"))

    match = bool(
        mask == 1
        and product
        and product in expected
    )

    valid = bool(mask == 1 and record["valid_data"])

    if not valid:
        for band in BANDS:
            record[band] = np.nan

    flagged = any(
        flags[k] != 0
        for k in FLAGS
        if k != "bright"
    )

    if mask == 0:
        status = "no_data"
    elif not valid:
        status = "invalid_radiance"
    elif not match:
        status = "unverified_product"
    elif flagged:
        status = "review_olci"
    else:
        status = "preliminary_valid"

    record.update({
        "valid_data": valid,
        "collection": acquisition["collection"],
        "platform": acquisition["platform"],
        "absolute_orbit": acquisition["absolute_orbit"],
        "relative_orbit": acquisition["relative_orbit"],
        "stac_item_ids": acquisition["item_ids"],
        "product_id": product or None,
        "tile_metadata_datetime": scene.get("date"),
        "stac_product_match": match,
        "data_mask": mask,
        "quality_flags": raw_flags if mask == 1 else None,
        **{
            f"olci_{k}": v if mask == 1 else None
            for k, v in flags.items()
        },
        "olci_status": status,
        "olci_qa_valid": status == "preliminary_valid",
        "radiance_units": "mW m-2 sr-1 nm-1",
        "request_from": start,
        "request_to": end,
        "source_type": "sentinel_hub_process_api",
        "raster_path": str(image_file.relative_to(output_dir))
    })

    return record
