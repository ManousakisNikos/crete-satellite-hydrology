import json
from pathlib import Path

import folium
import numpy as np
import rasterio
from matplotlib import colormaps
from rasterio.transform import array_bounds
from rasterio.warp import (
    Resampling,
    calculate_default_transform,
    reproject,
    transform_bounds
)


LAYERS = {
    "S1": ["VV Backscatter (dB)", "VH Backscatter (dB)"],
    "S2": ["True Color (RGB)", "NDVI"],
    "S3": ["OLCI RGB Radiance"] + [
        f"Oa{i:02d} Radiance" for i in range(1, 22)
    ]
}


def project_path(root, value):
    root = Path(root).resolve()
    path = (root / str(value)).resolve()

    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Invalid local file: {value}")

    return path


def colorize(data, valid, low, high, palette):
    valid = valid & np.isfinite(data)
    scaled = np.clip((data - low) / (high - low), 0, 1)
    scaled = np.where(valid, scaled, 0)

    rgba = colormaps[palette](scaled, bytes=True)
    rgba[..., 3] = np.where(valid, 255, 0)

    return rgba, valid


def rgb_image(bands, valid, maximum, gamma):
    valid = valid & np.isfinite(bands).all(axis=0)
    rgb = np.where(valid[None, :, :], bands, 0)
    rgb = np.clip(rgb / maximum, 0, 1) ** gamma
    rgb = np.moveaxis((rgb * 255).astype(np.uint8), 0, -1)
    alpha = np.where(valid, 255, 0).astype(np.uint8)

    return np.dstack([rgb, alpha]), valid


def render_raster(root, row, layer):
    sensor = row["sensor"]
    path = project_path(root, row["raster_path_project"])

    with rasterio.open(path) as src:
        data = src.read().astype(float)
        shape = (src.height, src.width)
        count = {"S1": 3, "S2": 14, "S3": 21}[sensor]

        if src.crs is None or src.count != count:
            raise ValueError("Invalid satellite raster")

        if sensor == "S1":
            index = 0 if layer.startswith("VV") else 1
            valid = (data[2] == 1) & (data[index] > 0)

            with np.errstate(divide="ignore", invalid="ignore"):
                values = 10 * np.log10(data[index])

            rgba, valid = colorize(values, valid, -30, 0, "gray")
            legend = "Display range: -30 to 0 dB (black to white)"

        elif sensor == "S2":
            valid = data[13] == 1

            if layer == "NDVI":
                red, nir = data[3], data[7]
                valid &= (red >= 0) & (nir >= 0) & (red + nir > 0)

                with np.errstate(divide="ignore", invalid="ignore"):
                    values = (nir - red) / (nir + red)

                rgba, valid = colorize(values, valid, -1, 1, "RdYlGn")
                legend = "NDVI: -1 (red), 0 (yellow), +1 (green)"
            else:
                rgba, valid = rgb_image(data[[3, 2, 1]], valid, 0.3, 0.55)
                legend = "B04 / B03 / B02 | TOA reflectance stretch: 0-0.3"

        else:
            quality = path.parent.parent / "quality" / path.name
            metadata = project_path(root, row["metadata_path_project"])

            with rasterio.open(quality) as q:
                if (
                    q.count != 12
                    or q.crs != src.crs
                    or q.transform != src.transform
                    or (q.height, q.width) != shape
                ):
                    raise ValueError("Invalid OLCI quality raster")

                mask, scene_index = q.read([1, 2])

            tiles = json.loads(metadata.read_text(encoding="utf-8"))["tiles"]
            product = str(row["product_id"]).removesuffix(".SEN3")

            indices = [
                i + 1 for i, tile in enumerate(tiles)
                if str(tile.get("sentinel3ProductId", ""))
                .removesuffix(".SEN3") == product
            ]

            valid = (mask == 1) & np.isin(scene_index, indices)

            if layer == "OLCI RGB Radiance":
                rgba, valid = rgb_image(data[[7, 5, 3]], valid, 120, 0.7)
                legend = "Oa08 / Oa06 / Oa04 | Radiance stretch: 0-120"
            else:
                index = int(layer[2:4]) - 1
                rgba, valid = colorize(data[index], valid, 0, 120, "viridis")
                legend = "Radiance: 0-120 mW/m²/sr/nm (purple to yellow)"

        transform, width, height = calculate_default_transform(
            src.crs, "EPSG:3857", src.width, src.height, *src.bounds
        )

        destination = np.zeros((height, width, 4), dtype=np.uint8)

        for i in range(4):
            reproject(
                source=rgba[..., i],
                destination=destination[..., i],
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs="EPSG:3857",
                resampling=Resampling.nearest
            )

        west, south, east, north = transform_bounds(
            "EPSG:3857", "EPSG:4326",
            *array_bounds(height, width, transform)
        )

    bounds = [[south, west], [north, east]]

    return destination, bounds, legend, int(valid.sum()), valid.size


def add_local_raster(st, m, root, daily, station_id):


    data = daily.loc[
        daily["station_id"].eq(station_id)
        & daily["valid_data"]
        & daily["stac_product_match"]
    ].sort_values("acquisition_datetime").reset_index(drop=True)

    if data.empty:
        st.info("No verified local imagery for the selected station and date.")
        return

    index = st.selectbox(
        "Satellite acquisition",
        list(data.index),
        format_func=lambda i: (
            f"{data.loc[i, 'platform']} | "
            f"{data.loc[i, 'acquisition_datetime']:%H:%M:%S} UTC"
        )
    )

    row = data.loc[index]

    c1, c2 = st.columns(2)

    layer = c1.selectbox("Imagery layer", LAYERS[row["sensor"]])
    opacity = c2.slider("Layer opacity (%)", 0, 100, 85) / 100

    zoom = st.checkbox("Zoom to local image", value=True)

    try:
        image, bounds, legend, valid, total = render_raster(root, row, layer)

        if valid == 0:
            st.warning("No displayable pixels in this image.")
            return

        folium.raster_layers.ImageOverlay(
            image=image,
            bounds=bounds,
            name=layer,
            opacity=opacity,
            pixelated=True,
            mercator_project=False,
            interactive=False
        ).add_to(m)

        folium.Rectangle(
            bounds=bounds,
            color="#38bdf8",
            weight=1,
            fill=False,
            tooltip="Local image display extent",
            interactive=False
        ).add_to(m)

        if zoom:
            m.fit_bounds(bounds, padding=(50, 50), max_zoom=19)

        st.caption(f"{legend} | Displayable source pixels: {valid}/{total}")
        st.caption(f"Selected station quality: {row['quality_status']}")
        st.caption(
            "Local raster preview, not a full satellite scene. "
            "S1/S2 product and QA checks refer to the station pixel; "
            "neighbouring pixels are not individually quality-screened."
        )

    except (OSError, ValueError, KeyError, rasterio.errors.RasterioError) as error:
        st.error(f"Unable to display local imagery: {error}")
