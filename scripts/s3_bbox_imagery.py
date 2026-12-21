import json

import numpy as np
import pandas as pd
import rasterio

from dashboard_rasters import colorize, rgb_image

from scripts.s2_bbox_imagery import (
    build_request,
    get_cached_image,
    project_image
)


BANDS = [f"B{i:02d}" for i in range(1, 22)]

LAYERS = ["OLCI RGB Radiance"] + [
    f"Oa{i:02d} Radiance"
    for i in range(1, 22)
]


EVALSCRIPT = """//VERSION=3
const expected = __EXPECTED__;
const bands = __BANDS__;

function setup() {
    return {
        input: [{
            bands: bands.concat([
                "dataMask",
                "QUALITY_FLAGS"
            ]),
            units: bands.map(b => "RADIANCE").concat([
                "DN", "DN"
            ])
        }],
        mosaicking: Mosaicking.TILE,
        output: {
            id: "spectral",
            bands: 25,
            sampleType: "FLOAT32"
        }
    };
}

function evaluatePixel(samples, scenes) {
    for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        const tile = scenes.tiles[i] || {};

        const id = String(
            tile.sentinel3ProductId || ""
        ).replace(/\\.SEN3$/i, "");

        if (s.dataMask === 1 && expected.includes(id)) {
            return bands.map(b => s[b]).concat([
                1,
                i + 1,
                s.QUALITY_FLAGS & 65535,
                s.QUALITY_FLAGS >>> 16
            ]);
        }
    }

    return Array(25).fill(0);
}

function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
    outputMetadata.userData = {tiles: scenes.tiles};
}
"""


def normalize_product(value):
    return str(value or "").removesuffix(".SEN3")


def build_s3_request(acquisition, bbox, resolution):
    acquisition = acquisition.copy()

    acquisition["request_from"] = (
        pd.to_datetime(
            acquisition["first_datetime"], utc=True
        ) - pd.Timedelta(minutes=1)
    ).isoformat()

    acquisition["request_to"] = (
        pd.to_datetime(
            acquisition["last_datetime"], utc=True
        ) + pd.Timedelta(minutes=5)
    ).isoformat()

    payload, expected, crs = build_request(
        acquisition,
        bbox,
        resolution
    )

    expected = sorted({
        normalize_product(value)
        for value in expected
    })

    if not expected:
        raise ValueError("No expected OLCI products")

    data = payload["input"]["data"][0]

    data["type"] = "sentinel-3-olci"

    data["processing"] = {
        "upsampling": "NEAREST",
        "downsampling": "NEAREST"
    }

    payload["evalscript"] = EVALSCRIPT.replace(
        "__EXPECTED__",
        json.dumps(expected)
    ).replace(
        "__BANDS__",
        json.dumps(BANDS)
    )

    return payload, expected, crs


def validate_s3_raster(folder, payload, expected, crs):
    metadata = json.loads(
        (folder / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    with rasterio.open(folder / "spectral.tif") as src:
        if (
            src.count != 25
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
            raise ValueError("Unexpected OLCI raster grid")

        mask, indices, low, high = src.read(
            [22, 23, 24, 25]
        )

    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Invalid OLCI data mask")

    valid = mask == 1

    if not valid.any():
        raise ValueError("No matching OLCI pixels")

    for flags in [low[valid], high[valid]]:
        if (
            not np.isfinite(flags).all()
            or (flags < 0).any()
            or (flags > 65535).any()
            or (flags != np.floor(flags)).any()
        ):
            raise ValueError("Invalid OLCI quality flags")

    tiles = metadata.get("tiles", [])
    used = set()

    for index in np.unique(indices[valid]):
        if (
            not np.isfinite(index)
            or index != int(index)
            or not 1 <= int(index) <= len(tiles)
        ):
            raise ValueError("Invalid OLCI scene index")

        tile = tiles[int(index) - 1]

        product = normalize_product(
            tile.get("sentinel3ProductId")
        )

        if product not in expected:
            raise ValueError(
                f"Unexpected OLCI product: {product}"
            )

        used.add(product)

    return sorted(used), int(valid.sum()), valid.size


def get_s3_cached_image(payload, expected, crs):
    return get_cached_image(
        payload,
        expected,
        crs,
        prefix="s3",
        validator=validate_s3_raster
    )


def render_s3_bbox(folder, layer):
    with rasterio.open(folder / "spectral.tif") as src:
        valid = src.read(22) == 1

        if layer == "OLCI RGB Radiance":
            bands = src.read([8, 6, 4])

            valid &= (bands >= 0).all(axis=0)

            image, valid = rgb_image(
                bands,
                valid,
                120,
                0.7
            )

            legend = "OLCI RGB | Oa08 / Oa06 / Oa04"

        else:
            index = int(layer[2:4])

            values = src.read(index)

            valid &= values >= 0

            image, valid = colorize(
                values,
                valid,
                0,
                120,
                "viridis"
            )

            legend = (
                f"Oa{index:02d} | "
                "Radiance: 0-120 mW/m²/sr/nm"
            )

        projected, bounds = project_image(
            image,
            src
        )

    return projected, bounds, legend, int(valid.sum())
