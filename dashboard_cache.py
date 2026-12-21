import hashlib
import io
import json
import math
import re
import zipfile

import pandas as pd
import rasterio
import streamlit as st
from rasterio.warp import transform_bounds


SENSORS = {
    "s1": ("Sentinel-1", "sentinel-1-grd", 6),
    "s2": ("Sentinel-2", "sentinel-2-l1c", 6),
    "s3": ("Sentinel-3", "sentinel-3-olci", 25)
}

FILES = ["spectral.tif", "metadata.json", "request.json"]


def study_area(src, bboxes):
    xres, yres = src.res

    if not math.isclose(xres, yres, rel_tol=1e-6):
        return "Unknown"

    matches = []

    for box in bboxes.itertuples(index=False):
        w, s, e, n = transform_bounds(
            "EPSG:4326",
            src.crs,
            box.min_lon,
            box.min_lat,
            box.max_lon,
            box.max_lat
        )

        expected = (
            math.floor(w / xres) * xres,
            math.floor(s / yres) * yres,
            math.ceil(e / xres) * xres,
            math.ceil(n / yres) * yres
        )

        if all(
            abs(a - b) < 0.05
            for a, b in zip(src.bounds, expected)
        ):
            matches.append(box.bbox_id)

    return matches[0] if len(matches) == 1 else "Unknown"


def inspect_cache(folder, bboxes):
    prefix = folder.name.split("_")[0]

    sensor, collection, band_count = SENSORS[prefix]

    record = {
        "Cache ID": folder.name,
        "Satellite": sensor,
        "Study area": "Unknown",
        "Request from (UTC)": "",
        "Request to (UTC)": "",
        "Dimensions": "",
        "Grid (m)": None,
        "Size (MiB)": 0.0,
        "Status": "Check required",
        "Details": ""
    }

    try:
        record["Size (MiB)"] = sum(
            p.stat().st_size
            for p in folder.iterdir()
            if p.is_file() and not p.is_symlink()
        ) / (1024 ** 2)

        for name in FILES:
            path = folder / name

            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing or invalid file: {name}")

        payload = json.loads(
            (folder / "request.json").read_text(
                encoding="utf-8"
            )
        )

        metadata = json.loads(
            (folder / "metadata.json").read_text(
                encoding="utf-8"
            )
        )

        key = hashlib.sha256(
            json.dumps(
                payload,
                sort_keys=True
            ).encode("utf-8")
        ).hexdigest()[:20]

        if folder.name != f"{prefix}_{key}":
            raise ValueError("Request hash mismatch")

        data = payload["input"]["data"][0]

        if (
            data["type"] != collection
            or not isinstance(metadata, dict)
        ):
            raise ValueError("Invalid collection or metadata")

        time_range = data["dataFilter"]["timeRange"]

        record["Request from (UTC)"] = time_range["from"]
        record["Request to (UTC)"] = time_range["to"]

        bounds = payload["input"]["bounds"]

        epsg = int(
            bounds["properties"]["crs"]
            .rstrip("/").split("/")[-1]
        )

        with rasterio.open(folder / "spectral.tif") as src:
            if (
                src.crs is None
                or src.crs.to_epsg() != epsg
                or src.count != band_count
                or src.width != payload["output"]["width"]
                or src.height != payload["output"]["height"]
                or not all(
                    abs(a - b) < 0.05
                    for a, b in zip(
                        src.bounds,
                        bounds["bbox"]
                    )
                )
            ):
                raise ValueError(
                    "Raster header does not match request"
                )

            record["Dimensions"] = (
                f"{src.width} × {src.height}"
            )

            record["Grid (m)"] = round(src.res[0], 2)

            record["Study area"] = study_area(
                src, bboxes
            )

        record["Status"] = "Header OK"

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        IndexError,
        rasterio.errors.RasterioError
    ) as error:
        record["Details"] = str(error)

    return record


def scan_cache(root, bboxes):
    cache = root / "outputs/imagery_cache"

    if not cache.is_dir():
        return pd.DataFrame()

    records = [
        inspect_cache(folder, bboxes)
        for folder in sorted(cache.iterdir())
        if folder.is_dir()
        and not folder.is_symlink()
        and re.fullmatch(
            r"s[123]_[0-9a-f]{20}",
            folder.name
        )
    ]

    return pd.DataFrame(records)


def export_bundle(folder):
    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        compression=zipfile.ZIP_STORED
    ) as archive:
        for name in FILES:
            archive.write(
                folder / name,
                arcname=name
            )

    return buffer.getvalue()


def show_cache_manager(root, bboxes):
    st.subheader("Image Cache Manager")

    if st.session_state.get("timeline_playing", False):
        st.info("Pause playback to inspect cached images.")
        return

    data = scan_cache(root, bboxes)

    if data.empty:
        st.info("No bounding box images in the local cache.")
        return

    c1, c2, c3 = st.columns(3)

    c1.metric("Cached images", len(data))

    c2.metric(
        "Disk usage",
        f"{data['Size (MiB)'].sum():.1f} MiB"
    )

    c3.metric(
        "Check required",
        int(data["Status"].ne("Header OK").sum())
    )

    st.dataframe(
        data.groupby("Satellite")
        .size()
        .reset_index(name="Images"),
        hide_index=True
    )

    sensor = st.selectbox(
        "Cached imagery sensor",
        ["All"] + sorted(
            data["Satellite"].unique().tolist()
        )
    )

    if sensor != "All":
        data = data.loc[
            data["Satellite"].eq(sensor)
        ]

    st.dataframe(
        data,
        hide_index=True,
        use_container_width=True
    )

    labels = data.set_index("Cache ID").apply(
        lambda r: (
            f"{r['Satellite']} | "
            f"{r['Study area']} | "
            f"{r['Request from (UTC)']} | "
            f"{r['Grid (m)']} m"
        ),
        axis=1
    ).to_dict()

    selected = st.selectbox(
        "Cached image",
        list(labels),
        format_func=lambda value: labels[value]
    )

    row = data.loc[
        data["Cache ID"].eq(selected)
    ].iloc[0]

    folder = (
        root / "outputs/imagery_cache" / selected
    )

    if row["Status"] != "Header OK":
        st.warning(row["Details"])
        return

    with st.expander("Cached product metadata"):
        st.json(
            json.loads(
                (folder / "metadata.json").read_text(
                    encoding="utf-8"
                )
            )
        )

    if st.checkbox(
        "Prepare GeoTIFF and metadata export",
        key=f"export_{selected}"
    ):
        st.download_button(
            "Download image bundle (ZIP)",
            data=export_bundle(folder),
            file_name=f"{selected}.zip",
            mime="application/zip"
        )

    st.caption(
        "Header OK checks local files, request hash "
        "and raster geometry. It does not repeat pixel QA "
        "or product verification. "
        "No files are modified or deleted."
    )
