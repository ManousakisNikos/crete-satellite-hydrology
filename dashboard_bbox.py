import hashlib
import json

import folium
import numpy as np
import pandas as pd
import rasterio
import requests

from dashboard_rasters import colorize, rgb_image

from scripts.s2_bbox_imagery import (
    build_request,
    get_cached_image,
    validate_raster,
    project_image
)

from scripts.s1_bbox_imagery import (
    build_s1_request,
    get_s1_cached_image,
    validate_s1_raster,
    render_s1_bbox
)

from scripts.s3_bbox_imagery import (
    LAYERS as S3_LAYERS,
    build_s3_request,
    get_s3_cached_image,
    validate_s3_raster,
    render_s3_bbox
)


SENSORS = {
    "S1": "Sentinel-1",
    "S2": "Sentinel-2",
    "S3": "Sentinel-3"
}


def cache_folder(root, payload, sensor):
    key = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True
        ).encode("utf-8")
    ).hexdigest()[:20]

    return (
        root / "outputs/imagery_cache"
        / f"{sensor.lower()}_{key}"
    )


def render_bbox(folder, layer):
    with rasterio.open(folder / "spectral.tif") as src:
        blue, green, red, nir, mask, indices = src.read()

        valid = mask == 1

        if layer == "True Color (RGB)":
            image, valid = rgb_image(
                np.stack([red, green, blue]),
                valid,
                0.3,
                0.55
            )

            legend = "True Color | B04 / B03 / B02"

        else:
            denominator = nir + red

            valid &= (
                (red >= 0)
                & (nir >= 0)
                & (denominator > 0)
            )

            values = np.full(
                red.shape,
                np.nan,
                dtype=np.float32
            )

            np.divide(
                nir - red,
                denominator,
                out=values,
                where=valid
            )

            image, valid = colorize(
                values,
                valid,
                -1,
                1,
                "RdYlGn"
            )

            legend = "NDVI | Range: -1 to +1"

        projected, bounds = project_image(image, src)

    return projected, bounds, legend, int(valid.sum())


def available_acquisitions(root, daily, bbox_id, sensor):
    daily = daily.loc[daily["sensor"].eq(sensor)]

    if daily.empty:
        return pd.DataFrame()

    datasets = []

    for period in daily["history_period"].unique():
        path = (
            root / "outputs/reports/stac_periods"
            / str(period)
            / "satellite_acquisitions.csv"
        )

        data = pd.read_csv(path)

        selected = data.loc[
            data["sensor"].eq(sensor)
            & data["bbox_id"].eq(bbox_id)
            & data["date"].isin(
                daily["date"].astype(str)
            )
        ]

        datasets.append(selected)

    if not datasets:
        return pd.DataFrame()

    return pd.concat(
        datasets,
        ignore_index=True
    ).sort_values(
        "first_datetime"
    ).reset_index(drop=True)


def show_legend(st, layer):
    if layer == "NDVI":
        colors = "#a50026, #f46d43, #ffffbf, #66bd63, #006837"
        labels = ["-1", "-0.5", "0", "+0.5", "+1"]

    elif "Backscatter" in layer:
        colors = "#000000, #ffffff"
        labels = ["-30", "-20", "-10", "0 dB"]

    elif layer.startswith("Oa"):
        colors = "#440154, #3b528b, #21918c, #5ec962, #fde725"
        labels = ["0", "30", "60", "90", "120"]

    else:
        return

    ticks = "".join(
        f"<span>{label}</span>"
        for label in labels
    )

    st.markdown(
        f"""
        <div style="
            height:14px;
            border-radius:4px;
            background:linear-gradient(to right,{colors});
        "></div>
        <div style="
            display:flex;
            justify-content:space-between;
            font-size:12px;
        ">{ticks}</div>
        """,
        unsafe_allow_html=True
    )


def add_bbox_raster(
    st, m, root, daily, bboxes,
    selected_sensor="All"
):
    st.markdown("#### Bounding box imagery")



    options = (
        ["S1", "S2", "S3"]
        if selected_sensor == "All"
        else [selected_sensor]
    )

    sensor = st.selectbox(
        "Imagery sensor",
        options,
        format_func=lambda value: SENSORS[value],
        index=options.index("S2") if "S2" in options else 0
    )

    st.caption(
        "Images are retrieved only when requested "
        "and reused from the local cache."
    )

    bbox_id = st.selectbox(
        "Study area",
        bboxes["bbox_id"].tolist(),
        format_func=lambda value: (
            value + " | " +
            bboxes.loc[
                bboxes["bbox_id"].eq(value),
                "stations"
            ].iloc[0]
        )
    )

    bbox = bboxes.loc[
        bboxes["bbox_id"].eq(bbox_id)
    ].iloc[0]

    try:
        acquisitions = available_acquisitions(
            root, daily, bbox_id, sensor
        )
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Cannot read STAC report: {error}")
        return

    if acquisitions.empty:
        st.info(
            "No acquisitions for this sensor, "
            "study area and date."
        )
        return

    index = st.selectbox(
        "Satellite acquisition",
        list(acquisitions.index),
        format_func=lambda i: (
            f"{acquisitions.loc[i, 'platform']} | "
            f"{pd.Timestamp(acquisitions.loc[i, 'first_datetime']):%Y-%m-%d %H:%M:%S} UTC"
        )
    )

    acquisition = acquisitions.loc[index]

    if sensor == "S1":
        layers = [
            "VV Backscatter (dB)",
            "VH Backscatter (dB)"
        ]

        resolutions = [40, 60, 20]

        build = build_s1_request
        retrieve = get_s1_cached_image
        validate = validate_s1_raster
        render = render_s1_bbox

    elif sensor == "S3":
        layers = S3_LAYERS
        resolutions = [300, 600, 900]

        build = build_s3_request
        retrieve = get_s3_cached_image
        validate = validate_s3_raster
        render = render_s3_bbox

    else:
        layers = ["True Color (RGB)", "NDVI"]
        resolutions = [20, 40, 60]

        build = build_request
        retrieve = get_cached_image
        validate = validate_raster
        render = render_bbox

    c1, c2, c3 = st.columns(3)

    layer = c1.selectbox(
        "Imagery layer",
        layers,
        key=f"bbox_layer_{sensor}"
    )

    resolution = c2.selectbox(
        "Output resolution",
        resolutions,
        format_func=lambda value: f"{value} m",
        key=f"bbox_resolution_{sensor}"
    )

    opacity = c3.slider(
        "Layer opacity (%)",
        0, 100, 100
    ) / 100

    zoom = st.checkbox(
        "Zoom to study area",
        value=True
    )

    try:
        payload, expected, crs = build(
            acquisition,
            bbox,
            resolution
        )

        width = payload["output"]["width"]
        height = payload["output"]["height"]

        st.caption(
            f"Raster dimensions: {width} x {height} | "
            f"{width * height:,} pixels"
        )

        folder = cache_folder(
            root,
            payload,
            sensor
        )

        if folder.is_dir():
            stats = validate(
                folder,
                payload,
                expected,
                crs
            )

            st.success("Image available in local cache")

        else:
            st.info(
                "This image is not cached. Retrieval "
                "consumes Copernicus processing units."
            )

            if not st.button(
                "Retrieve satellite image",
                key="retrieve_bbox_image",
                disabled=st.session_state.get(
                    "timeline_playing", False
                )
            ):
                return

            with st.spinner("Retrieving satellite imagery..."):
                folder, stats = retrieve(
                    payload,
                    expected,
                    crs
                )

            st.success("Image retrieved and saved to cache")

        products, valid, total = stats

        image, bounds, legend, displayable = render(
            folder,
            layer
        )

        if displayable == 0:
            st.warning("No displayable pixels")
            return

        folium.raster_layers.ImageOverlay(
            image=image,
            bounds=bounds,
            name=f"{SENSORS[sensor]} | {layer} | {bbox_id}",
            opacity=opacity,
            pixelated=True,
            mercator_project=False,
            interactive=False
        ).add_to(m)

        if zoom:
            m.fit_bounds(
                bounds,
                padding=(20, 20)
            )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Data coverage",
            f"{100 * valid / total:.1f}%"
        )

        c2.metric(
            "Displayable pixels",
            f"{displayable:,}"
        )

        c3.metric(
            "Matched products",
            len(products)
        )

        st.caption(legend)
        show_legend(st, layer)

        with st.expander("Satellite image metadata"):
            st.write("Platform:", acquisition["platform"])
            st.write("Acquisition:", acquisition["first_datetime"])
            st.write("Bounding box:", bbox_id)
            st.write("Output resolution:", f"{resolution} m")

            if sensor == "S1":
                st.write("Orbit direction:", acquisition["orbit_state"])
                st.write("Relative orbit:", acquisition["relative_orbit"])
                st.write("Backscatter:", "GAMMA0_TERRAIN")
                st.write("Orbit product verification: Passed")
            else:
                st.write("STAC product verification: Passed")

            for product in products:
                st.code(product)

            st.caption(
                "Cache directory: " +
                folder.relative_to(root).as_posix()
            )

        if sensor == "S1":
            st.caption(
                "Source: Copernicus Sentinel-1 GRD. "
                "Terrain-corrected radar backscatter. "
                "Orbit products are verified, but individual "
                "pixel-to-product attribution is unavailable. "
                "Radar shadow screening has not been applied."
            )

        elif sensor == "S3":
            st.caption(
                "Source: Copernicus Sentinel-3 OLCI Level-1B. "
                "Spectral radiance before atmospheric correction. "
                "Product provenance is verified. "
                "Quality flags are stored but have not been "
                "applied as a pixel-level quality filter."
            )

        else:
            st.caption(
                "Source: Copernicus Sentinel-2 L1C. "
                "Product provenance is verified, but cloud "
                "screening has not been applied."
            )

    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        requests.RequestException,
        rasterio.errors.RasterioError
    ) as error:
        st.error(f"Unable to display bounding box imagery: {error}")
