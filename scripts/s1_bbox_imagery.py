import json

import numpy as np
import rasterio

from dashboard_rasters import colorize

from scripts.s2_bbox_imagery import (
    build_request,
    get_cached_image,
    project_image
)


EVALSCRIPT = """//VERSION=3
function setup() {
    return {
        input: [
            "VV", "VH", "localIncidenceAngle",
            "shadowMask", "dataMask"
        ],
        mosaicking: Mosaicking.ORBIT,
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

        if (s.dataMask === 1) {
            return [
                s.VV,
                s.VH,
                s.localIncidenceAngle,
                s.shadowMask,
                1,
                i + 1
            ];
        }
    }

    return [0, 0, 0, 0, 0, 0];
}

function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {
    outputMetadata.userData = {orbits: scenes.orbits};
}
"""


def normalize_product(value):
    return str(value or "").upper().removesuffix(
        ".SAFE"
    ).removesuffix("_COG")


def build_s1_request(acquisition, bbox, resolution):
    payload, expected, crs = build_request(
        acquisition, bbox, resolution
    )

    expected = sorted({
        normalize_product(value)
        for value in expected
    })

    direction = str(acquisition["orbit_state"]).upper()

    if direction not in {"ASCENDING", "DESCENDING"}:
        raise ValueError("Invalid radar orbit direction")

    data = payload["input"]["data"][0]

    data["type"] = "sentinel-1-grd"

    data["dataFilter"].update({
        "acquisitionMode": "IW",
        "polarization": "DV",
        "orbitDirection": direction,
        "resolution": "HIGH"
    })

    data["processing"] = {
        "backCoeff": "GAMMA0_TERRAIN",
        "orthorectify": True,
        "demInstance": "COPERNICUS_30",
        "upsampling": "NEAREST"
    }

    payload["evalscript"] = EVALSCRIPT

    return payload, expected, crs


def validate_s1_raster(folder, payload, expected, crs):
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
            raise ValueError("Unexpected radar raster grid")

        mask, indices = src.read([5, 6])

    if not np.isin(mask, [0, 1]).all():
        raise ValueError("Invalid radar data mask")

    valid = mask == 1

    if not valid.any():
        raise ValueError("No matching radar data")

    orbits = metadata.get("orbits", [])
    used = set()

    for index in np.unique(indices[valid]):
        if (
            not np.isfinite(index)
            or index != int(index)
            or not 1 <= int(index) <= len(orbits)
        ):
            raise ValueError("Invalid orbit index")

        orbit = orbits[int(index) - 1]

        products = {
            normalize_product(
                tile.get("sentinel1ProductId")
            )
            for tile in orbit.get("tiles", [])
        }

        if not products or not products.issubset(expected):
            raise ValueError(
                f"Unverified radar orbit products: {products}"
            )

        used.update(products)

    return sorted(used), int(valid.sum()), valid.size


def get_s1_cached_image(payload, expected, crs):
    return get_cached_image(
        payload,
        expected,
        crs,
        prefix="s1",
        validator=validate_s1_raster
    )


def render_s1_bbox(folder, layer):
    with rasterio.open(folder / "spectral.tif") as src:
        vv, vh, angle, shadow, mask, indices = src.read()

        data = vv if layer.startswith("VV") else vh

        valid = (
            (mask == 1)
            & np.isfinite(data)
            & (data > 0)
        )

        with np.errstate(divide="ignore", invalid="ignore"):
            values = 10 * np.log10(data)

        image, valid = colorize(
            values,
            valid,
            -30,
            0,
            "gray"
        )

        projected, bounds = project_image(image, src)

    legend = "GAMMA0_TERRAIN | -30 to 0 dB"

    return projected, bounds, legend, int(valid.sum())
