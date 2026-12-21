from pathlib import Path
from html import escape

import altair as alt
import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium
import os
from dotenv import load_dotenv
from urllib.parse import quote
from dashboard_rasters import add_local_raster
from dashboard_bbox import add_bbox_raster
from dashboard_comparison import show_comparison
from dashboard_timeline import show_timeline
from dashboard_cache import show_cache_manager


ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

CARTO_API_KEY = os.getenv("CARTO_API_KEY", "").strip()

BASEMAPS = ["OpenStreetMap"]

if CARTO_API_KEY:
    BASEMAPS.extend(["Light map", "Dark map"])
HISTORY = ROOT / "data/processed/historical"
SPATIAL = ROOT / "data/processed/spatial"

SENSORS = {
    "S1": "Sentinel-1",
    "S2": "Sentinel-2",
    "S3": "Sentinel-3"
}

GROUND_VARIABLES = {
    "water_level": "Water level",
    "water_temperature": "Water temperature",
    "conductivity": "Electrical conductivity",
    "water_depth": "Water depth",
    "dam_volume": "Dam volume",
    "precipitation_sum": "Precipitation",
    "absolute_level": "Absolute level"
}

GROUND_DESCRIPTIONS = {
    "water_level": "Recorded water level at the selected station.",
    "water_temperature": "Temperature of the monitored water.",
    "conductivity": "Electrical conductivity of water, related to dissolved ions.",
    "water_depth": "Recorded water depth.",
    "dam_volume": "Recorded volume of stored water.",
    "precipitation_sum": "Recorded precipitation accumulation.",
    "absolute_level": "Recorded absolute water elevation."
}

OLCI_WAVELENGTHS = [
    400, 412.5, 442.5, 490, 510, 560, 620,
    665, 673.75, 681.25, 708.75, 753.75,
    761.25, 764.375, 767.5, 778.75,
    865, 885, 900, 940, 1020
]

SATELLITE_VARIABLES = {
    "S1": {
        "vv_db": "VV Radar Backscatter (dB)",
        "vh_db": "VH Radar Backscatter (dB)"
    },
    "S2": {
        "ndvi": "Normalized Difference Vegetation Index",
        "B04": "Red TOA Reflectance",
        "B08": "Near Infrared TOA Reflectance"
    },
    "S3": {
        f"Oa{i:02d}_radiance":
        f"OLCI Oa{i:02d} - {wavelength} nm"
        for i, wavelength in enumerate(
            OLCI_WAVELENGTHS, start=1
        )
    }
}

SATELLITE_DESCRIPTIONS = {
    "vv_db": (
        "Co-polarized radar backscatter in decibels. "
        "Sensitive to surface roughness, moisture and viewing geometry."
    ),
    "vh_db": (
        "Cross-polarized radar backscatter in decibels. "
        "Sensitive to vegetation structure and volume scattering."
    ),
    "ndvi": (
        "Vegetation index calculated from red and near-infrared "
        "reflectance. Values range approximately from -1 to 1."
    ),
    "B04": (
        "Red spectral band, approximately 665 nm. "
        "Top-of-atmosphere reflectance."
    ),
    "B08": (
        "Near-infrared spectral band, approximately 842 nm. "
        "Top-of-atmosphere reflectance."
    )
}

STATUS_LABELS = {
    "valid_radar": "Radar QA accepted",
    "no_data": "No data",
    "invalid_radar": "Invalid radar values",
    "unverified_product": "Unverified product",
    "review_radar": "Radar review required",
    "preliminary_clear": "Preliminary clear",
    "review_high_probability": "High cloud probability",
    "review_cloud_or_unknown": "Cloudy or unknown",
    "preliminary_valid": "OLCI QA accepted",
    "review_olci": "OLCI review required",
    "invalid_radiance": "Invalid radiance"
}

STATUS_COLORS = {
    "Radar QA accepted": "#239b56",
    "Preliminary clear": "#239b56",
    "OLCI QA accepted": "#239b56",
    "Radar review required": "#e69c24",
    "High cloud probability": "#e69c24",
    "Cloudy or unknown": "#e69c24",
    "OLCI review required": "#e69c24",
    "Invalid radar values": "#c0392b",
    "Invalid radiance": "#c0392b",
    "Unverified product": "#c0392b",
    "No data": "#8c939a",
    "Unknown": "#8c939a"
}


@st.cache_data
def read_data(path, modified):
    return pd.read_csv(
        path,
        low_memory=False,
        dtype={"quality_flags": "UInt32"}
    )


def load_csv(path):
    return read_data(
        str(path),
        path.stat().st_mtime_ns
    )


def boolean_values(series):
    return series.astype(str).str.strip().str.lower().eq("true")


def load_master(path):
    data = load_csv(path)

    data["acquisition_datetime"] = pd.to_datetime(
        data["acquisition_datetime"],
        utc=True,
        format="mixed"
    )

    data["date"] = data["acquisition_datetime"].dt.date

    for column in [
        "valid_data",
        "stac_product_match",
        "has_ground_record",
        "has_ground_values",
        "qa_pair_valid"
    ]:
        data[column] = boolean_values(data[column])

    data["quality_status"] = "Unknown"

    status_columns = {
        "S1": "radar_status",
        "S2": "cloud_review_priority",
        "S3": "olci_status"
    }

    for sensor, column in status_columns.items():
        if column in data.columns:
            mask = data["sensor"].eq(sensor)

            data.loc[mask, "quality_status"] = (
                data.loc[mask, column]
                .map(STATUS_LABELS)
                .fillna("Unknown")
            )

    return data


def select_station_from_map(station_names):
    event = st.session_state.get("station_map") or {}

    clicked = event.get("last_object_clicked_tooltip")

    if clicked in station_names:
        st.session_state["selected_station"] = (
            station_names[clicked]
        )


def create_map(
    stations,
    observations,
    selected_station,
    bboxes,
    show_bboxes,
    basemap
):
    m = folium.Map(
        location=[35.23, 24.9],
        zoom_start=9,
        tiles=None,
        control_scale=True
    )

    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        show=basemap == "OpenStreetMap"
    ).add_to(m)

    if CARTO_API_KEY:
        key = quote(CARTO_API_KEY, safe="")

        folium.TileLayer(
            tiles="https://basemaps.cartocdn.com/rastertiles/light_all/{z}/{x}/{y}.png?key=" + key,
            attr="© OpenStreetMap contributors © CARTO",
            name="Light map",
            show=basemap == "Light map",
            max_zoom=20
        ).add_to(m)

        folium.TileLayer(
            tiles="https://basemaps.cartocdn.com/rastertiles/dark_all/{z}/{x}/{y}.png?key=" + key,
            attr="© OpenStreetMap contributors © CARTO",
            name="Dark map",
            show=basemap == "Dark map",
            max_zoom=20
        ).add_to(m)

    bbox_layer = folium.FeatureGroup(
        name="Bounding boxes",
        show=show_bboxes
    )

    for bbox in bboxes.itertuples(index=False):
        popup = (
            f"<b>{escape(str(bbox.bbox_id))}</b><br>"
            f"{escape(str(bbox.stations))}"
        )

        folium.Rectangle(
            bounds=[
                [bbox.min_lat, bbox.min_lon],
                [bbox.max_lat, bbox.max_lon]
            ],
            color="#38bdf8",
            weight=2,
            fill=True,
            fill_opacity=0.08,
            tooltip=bbox.bbox_id,
            popup=folium.Popup(popup, max_width=300)
        ).add_to(bbox_layer)

    bbox_layer.add_to(m)

    station_layer = folium.FeatureGroup(
        name="Hydrological stations"
    )

    for station in stations.itertuples(index=False):
        rows = observations.loc[
            observations["station_id"].eq(station.station_id)
        ]

        total = len(rows)
        valid = int(rows["valid_data"].sum())
        qa = int(rows["qa_pair_valid"].sum())

        if total == 0:
            color = "#8c939a"
            status = "No acquisition"
        elif qa > 0:
            color = "#239b56"
            status = "QA pair available"
        elif valid > 0:
            color = "#e69c24"
            status = "No accepted QA pair"
        else:
            color = "#c0392b"
            status = "No valid pixel"

        popup = f"""
        <div style="width:220px;font-size:13px">
            <h4>{escape(str(station.station_name))}</h4>
            <b>Status:</b> {status}<br>
            <b>Acquisitions:</b> {total}<br>
            <b>Valid pixels:</b> {valid}<br>
            <b>QA pairs:</b> {qa}<br>
            <hr>
            <b>Latitude:</b> {station.latitude:.6f}<br>
            <b>Longitude:</b> {station.longitude:.6f}
        </div>
        """

        selected = station.station_id == selected_station

        folium.CircleMarker(
            location=[
                station.latitude,
                station.longitude
            ],
            radius=11 if selected else 7,
            color="#38bdf8" if selected else color,
            weight=3 if selected else 2,
            fill=True,
            fill_color=color,
            fill_opacity=0.9,
            tooltip=escape(str(station.station_name)),
            popup=folium.Popup(popup, max_width=300)
        ).add_to(station_layer)

    station_layer.add_to(m)



    m.fit_bounds(
        [[34.85, 23.45], [35.75, 26.35]],
        padding=(15, 15)
    )

    return m


def show_daily_observations(data):
    st.markdown("#### Daily satellite observations")

    if data.empty:
        st.info("No observations for the selected station and date.")
        return

    columns = [
        "sensor",
        "platform",
        "acquisition_datetime",
        "valid_data",
        "stac_product_match",
        "has_ground_record",
        "qa_pair_valid",
        "quality_status"
    ]

    table = data[
        [c for c in columns if c in data.columns]
    ].copy()

    table["sensor"] = table["sensor"].map(SENSORS)

    table["acquisition_datetime"] = (
        table["acquisition_datetime"]
        .dt.strftime("%Y-%m-%d %H:%M:%S")
    )

    table = table.rename(columns={
        "sensor": "Satellite",
        "platform": "Platform",
        "acquisition_datetime": "Acquisition (UTC)",
        "valid_data": "Valid pixel",
        "stac_product_match": "STAC match",
        "has_ground_record": "Ground match",
        "qa_pair_valid": "QA pair",
        "quality_status": "Quality status"
    })

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True
    )


def show_satellite_analysis(master, station_id, selected_sensor):
    st.markdown("### Satellite time series")

    options = ["S1", "S2", "S3"]

    sensor = st.selectbox(
        "Time series sensor",
        options,
        index=options.index(selected_sensor)
        if selected_sensor in options else 0,
        format_func=lambda value: SENSORS[value]
    )

    variables = SATELLITE_VARIABLES[sensor]

    available = [
        column for column in variables
        if column in master.columns
    ]

    if not available:
        st.info("No satellite variables available.")
        return

    variable = st.selectbox(
        "Satellite variable",
        available,
        format_func=lambda value: variables[value]
    )

    description = SATELLITE_DESCRIPTIONS.get(
        variable,
        "OLCI spectral radiance in mW/m²/sr/nm. "
        "Level-1B data before atmospheric correction."
    )

    st.caption(description)

    qa_only = st.checkbox(
        "Only accepted satellite-ground QA pairs",
        value=True,
        help=(
            "Show observations that passed the preliminary "
            "sensor quality checks and ground matching."
        )
    )

    data = master.loc[
        master["station_id"].eq(station_id)
        & master["sensor"].eq(sensor)
        & master["valid_data"]
        & master["stac_product_match"]
    ].copy()

    if qa_only:
        data = data.loc[data["qa_pair_valid"]]

    data = data.dropna(subset=[variable])

    if data.empty:
        st.info("No observations satisfy the current filters.")
        return

    plot = data[
        ["acquisition_datetime", "platform", variable]
    ].copy()

    plot["acquisition_datetime"] = (
        plot["acquisition_datetime"].dt.tz_convert(None)
    )

    plot = plot.sort_values("acquisition_datetime")

    y_title = variables[variable]

    if sensor == "S3":
        y_title += " (mW/m²/sr/nm)"

    chart = alt.Chart(plot).mark_circle(
        size=65,
        opacity=0.85
    ).encode(
        x=alt.X(
            "acquisition_datetime:T",
            title="Acquisition date (UTC)",
            axis=alt.Axis(format="%d %b %Y", tickCount=7)
        ),
        y=alt.Y(
            f"{variable}:Q",
            title=y_title,
            scale=alt.Scale(zero=False)
        ),
        color=alt.Color(
            "platform:N",
            title="Platform"
        ),
        tooltip=[
            alt.Tooltip(
                "acquisition_datetime:T",
                title="Date (UTC)",
                format="%d %b %Y %H:%M"
            ),
            alt.Tooltip("platform:N", title="Satellite"),
            alt.Tooltip(
                f"{variable}:Q",
                title=y_title,
                format=".4f"
            )
        ]
    ).properties(height=340).interactive()

    st.altair_chart(
        chart,
        use_container_width=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Observations", len(data))
    c2.metric("Mean", f"{data[variable].mean():.3f}")
    c3.metric("Median", f"{data[variable].median():.3f}")

    st.caption(
        "Multiple satellite observations can correspond "
        "to the same daily ground measurement."
    )


def show_ground_analysis(
    ground,
    station_id,
    first_date,
    last_date
):
    st.markdown("### Ground measurement time series")

    data = ground.loc[
        ground["station_id"].eq(station_id)
    ].copy()

    full_history = st.checkbox(
        "Show full ground measurement history",
        value=False
    )

    if not full_history:
        data = data.loc[
            data["date"].between(
                first_date,
                last_date
            )
        ]

    available = [
        column for column in GROUND_VARIABLES
        if column in data.columns
        and data[column].notna().any()
    ]

    if not available:
        st.info("No ground measurements for this period.")
        return

    variable = st.selectbox(
        "Ground variable",
        available,
        format_func=lambda value: GROUND_VARIABLES[value]
    )

    st.caption(GROUND_DESCRIPTIONS[variable])

    data = data[
        ["datetime", variable]
    ].dropna().sort_values("datetime")

    data["segment"] = (
        data["datetime"].diff()
        .gt(pd.Timedelta(days=1))
        .cumsum()
        .astype(str)
    )

    chart = alt.Chart(data).mark_line(
        color="#38bdf8",
        strokeWidth=2
    ).encode(
        x=alt.X(
            "datetime:T",
            title="Recorded date",
            axis=alt.Axis(
                format="%b %Y" if full_history else "%d %b %Y",
                tickCount=8
            )
        ),
        y=alt.Y(
            f"{variable}:Q",
            title=GROUND_VARIABLES[variable],
            scale=alt.Scale(zero=False)
        ),
        detail="segment:N",
        tooltip=[
            alt.Tooltip(
                "datetime:T",
                title="Date",
                format="%d %b %Y"
            ),
            alt.Tooltip(
                f"{variable}:Q",
                title=GROUND_VARIABLES[variable],
                format=".3f"
            )
        ]
    ).properties(height=350).interactive()

    st.altair_chart(
        chart,
        use_container_width=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Measurements", f"{len(data):,}")
    c2.metric("Minimum", f"{data[variable].min():.2f}")
    c3.metric("Mean", f"{data[variable].mean():.2f}")
    c4.metric("Maximum", f"{data[variable].max():.2f}")

    st.caption(
        "Source: ground measurement dataset. "
        "Measurement units require source verification. "
        "Lines are separated where daily records are missing."
    )


def show_quality_analysis(data, station_id):
    st.subheader("Quality Analysis")

    station_only = st.checkbox(
        "Only selected station",
        value=False
    )

    if station_only:
        data = data.loc[
            data["station_id"].eq(station_id)
        ]

    if data.empty:
        st.info("No observations available.")
        return

    total = len(data)
    valid = int(data["valid_data"].sum())
    matches = int(data["stac_product_match"].sum())
    qa = int(data["qa_pair_valid"].sum())

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Observations", total)
    c2.metric("Valid pixels", valid)
    c3.metric("STAC matches", matches)
    c4.metric("QA acceptance", f"{100 * qa / total:.1f}%")

    summary = data.groupby("sensor").agg(
        observations=("station_id", "size"),
        valid_pixels=("valid_data", "sum"),
        stac_matches=("stac_product_match", "sum"),
        ground_matches=("has_ground_record", "sum"),
        qa_pairs=("qa_pair_valid", "sum")
    ).reset_index()

    summary["qa_rate"] = (
        100 * summary["qa_pairs"]
        / summary["observations"]
    ).round(1)

    summary["sensor"] = summary["sensor"].map(SENSORS)

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True
    )

    plot = data.groupby(
        ["sensor", "quality_status"]
    ).size().reset_index(name="observations")

    plot["sensor"] = plot["sensor"].map(SENSORS)

    chart = alt.Chart(plot).mark_bar().encode(
        x=alt.X("sensor:N", title="Satellite"),
        y=alt.Y("observations:Q", title="Observations"),
        color=alt.Color(
            "quality_status:N",
            title="Status",
            scale=alt.Scale(
                domain=sorted(plot["quality_status"].unique()),
                range=[
                    STATUS_COLORS.get(status, "#8c939a")
                    for status in sorted(plot["quality_status"].unique())
                ]
            )
        ),
        tooltip=[
            "sensor:N",
            "quality_status:N",
            "observations:Q"
        ]
    ).properties(height=350)

    st.altair_chart(
        chart,
        use_container_width=True
    )

    st.info(
        "A QA pair combines a satellite observation and "
        "ground values from the same station and date, "
        "subject to preliminary quality checks. "
        "It does not guarantee cloud-free or error-free data."
    )


def show_data_management(data, station_id, selected_date):
    st.subheader("Data Management")

    scope = st.radio(
        "Export scope",
        [
            "All filtered observations",
            "Selected station",
            "Selected date"
        ],
        horizontal=True
    )

    if scope == "Selected station":
        data = data.loc[
            data["station_id"].eq(station_id)
        ]

    elif scope == "Selected date":
        data = data.loc[
            data["date"].eq(selected_date)
        ]

    qa_only = st.checkbox(
        "Export only accepted QA pairs",
        value=False
    )

    if qa_only:
        data = data.loc[data["qa_pair_valid"]]

    c1, c2, c3 = st.columns(3)

    c1.metric("Records", len(data))
    c2.metric("Stations", data["station_id"].nunique())
    c3.metric("Sensors", data["sensor"].nunique())

    st.dataframe(
        data,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download selected dataset (CSV)",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name="crete_hydrology_export.csv",
        mime="text/csv",
        disabled=data.empty
    )


def main():
    st.set_page_config(
        page_title="Crete Satellite Hydrology",
        page_icon="🌍",
        layout="wide"
    )

    st.title("Crete Satellite Hydrology")

    st.caption(
        "Satellite Remote Sensing and Hydrological Data Analysis"
    )

    datasets = sorted(
        HISTORY.glob("*/satellite_ground_master.csv")
    )

    if not datasets:
        st.error("No historical datasets found.")
        st.stop()

    st.sidebar.header("Data Explorer")

    selected_dataset = st.sidebar.selectbox(
        "Historical dataset",
        datasets,
        format_func=lambda path: path.parent.name
    )

    master = load_master(selected_dataset)

    if master.empty:
        st.error("The selected dataset is empty.")
        st.stop()

    stations = load_csv(
        SPATIAL / "station_registry.csv"
    )

    stations = stations.loc[
        boolean_values(stations["active"])
    ].dropna(
        subset=["latitude", "longitude"]
    ).sort_values("station_name")

    if stations.empty:
        st.error("No active stations found.")
        st.stop()

    bboxes = load_csv(
        SPATIAL / "station_bboxes.csv"
    )

    ground = load_csv(
        SPATIAL / "hydrological_measurements_api_spatial.csv"
    )

    ground["datetime"] = pd.to_datetime(
        ground["datetime"],
        format="mixed"
    )

    ground["date"] = ground["datetime"].dt.date

    selected_sensor = st.sidebar.selectbox(
        "Satellite",
        ["All", "S1", "S2", "S3"],
        format_func=lambda value: SENSORS.get(value, value)
    )

    station_names = stations.set_index(
        "station_id"
    )["station_name"].to_dict()

    station_lookup = {
        name: identifier
        for identifier, name in station_names.items()
    }

    station_id = st.sidebar.selectbox(
        "Station",
        list(station_names),
        format_func=lambda value: station_names[value],
        key="selected_station"
    )

    st.sidebar.divider()
    st.sidebar.header("Map settings")

    basemap = st.sidebar.selectbox(
        "Base map",
        BASEMAPS
    )

    show_bboxes = st.sidebar.checkbox(
        "Show bounding boxes",
        value=False
    )

    st.sidebar.caption(
        "Bounding boxes represent our station study areas, "
        "not satellite acquisition footprints."
    )

    first_date = master["date"].min()
    last_date = master["date"].max()

    selected_date = show_timeline(
        master,
        selected_sensor,
        station_id,
        selected_dataset.parent.name
    )

    filtered = master.copy()

    if selected_sensor != "All":
        filtered = filtered.loc[
            filtered["sensor"].eq(selected_sensor)
        ]

    daily = filtered.loc[
        filtered["date"].eq(selected_date)
    ]

    station_name = station_names[station_id]

    map_tab, station_tab, comparison_tab, quality_tab, data_tab = st.tabs([
        "Map Explorer",
        "Station Analysis",
        "Hydrological Comparison",
        "Quality Analysis",
        "Data Management"
    ])

    with map_tab:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Active stations", len(stations))
        c2.metric("Daily observations", len(daily))
        c3.metric(
            "Valid pixels",
            int(daily["valid_data"].sum())
        )
        c4.metric(
            "QA pairs",
            int(daily["qa_pair_valid"].sum()),
            help=(
                "Satellite-ground pairs that passed "
                "the preliminary quality checks."
            )
        )

        st.subheader("Interactive map")

        m = create_map(
            stations,
            daily,
            station_id,
            bboxes,
            show_bboxes,
            basemap
        )

        imagery_mode = st.radio(
            "Map visualization",
            [
                "Standard map",
                "Local pixel inspection",
                "Bounding box imagery"
            ],
            horizontal=True
        )

        if imagery_mode == "Local pixel inspection":
            add_local_raster(
                st,
                m,
                ROOT,
                daily,
                station_id
            )

        elif imagery_mode == "Bounding box imagery":
            add_bbox_raster(
                st,
                m,
                ROOT,
                daily,
                bboxes,
                selected_sensor
            )

        folium.LayerControl(
            collapsed=True
        ).add_to(m)

        st_folium(
            m,
            height=500,
            use_container_width=True,
            key="station_map",
            returned_objects=[
                "last_object_clicked_tooltip"
            ],
            on_change=lambda: select_station_from_map(
                station_lookup
            )
        )

        st.caption(
            "Green: QA pair available | "
            "Orange: Valid pixel without accepted QA pair | "
            "Red: No valid pixel | "
            "Grey: No acquisition | "
            "Cyan outline: Selected station"
        )

        st.subheader(station_name)

        show_daily_observations(
            daily.loc[
                daily["station_id"].eq(station_id)
            ]
        )

    with station_tab:
        st.subheader(station_name)

        show_satellite_analysis(
            master,
            station_id,
            selected_sensor
        )

        st.divider()

        show_ground_analysis(
            ground,
            station_id,
            first_date,
            last_date
        )


    with comparison_tab:
        show_comparison(
            master,
            station_id,
            station_name,
            SATELLITE_VARIABLES,
            GROUND_VARIABLES
        )

    with quality_tab:
        show_quality_analysis(
            filtered,
            station_id
        )

    with data_tab:
        show_data_management(
            filtered,
            station_id,
            selected_date
        )

        st.divider()

        show_cache_manager(
            ROOT,
            bboxes
        )

    st.divider()

    st.caption(
        f"Historical dataset: {len(master):,} records | "
        f"{master['station_id'].nunique()} stations | "
        f"{first_date} to {last_date}"
    )


if __name__ == "__main__":
    main()
