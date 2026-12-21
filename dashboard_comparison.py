import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


def daily_pairs(data, satellite, ground):
    pairs = data[
        ["date", satellite, ground]
    ].rename(columns={
        satellite: "satellite_value",
        ground: "ground_value"
    }).copy()

    for column in ["satellite_value", "ground_value"]:
        pairs[column] = pd.to_numeric(
            pairs[column],
            errors="coerce"
        ).astype(float)

    pairs = pairs.loc[
        np.isfinite(pairs["satellite_value"])
        & np.isfinite(pairs["ground_value"])
    ].copy()

    pairs["date"] = pd.to_datetime(pairs["date"])

    groups = pairs.groupby("date", sort=True)

    conflicting = groups["ground_value"].nunique().gt(1)

    daily = groups.agg(
        satellite_value=("satellite_value", "median"),
        ground_value=("ground_value", "first"),
        acquisitions=("satellite_value", "size")
    ).reset_index()

    daily = daily.loc[
        ~daily["date"].isin(conflicting[conflicting].index)
    ].reset_index(drop=True)

    return daily, int(conflicting.sum())


def correlations(data):
    x = data["satellite_value"]
    y = data["ground_value"]

    if len(data) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None, None

    pearson = x.corr(y)
    spearman = x.rank().corr(y.rank())

    return pearson, spearman


def format_correlation(value):
    if value is None or not np.isfinite(value):
        return "N/A"

    return f"{value:.3f}"


def show_comparison(
    master,
    station_id,
    station_name,
    satellite_variables,
    ground_variables
):
    st.subheader("Hydrological Comparison")
    st.caption(f"Selected station: {station_name}")

    sensor = st.selectbox(
        "Satellite sensor",
        ["S1", "S2", "S3"],
        format_func=lambda value: f"Sentinel-{value[-1]}",
        index=1,
        key="comparison_sensor"
    )

    data = master.loc[
        master["station_id"].eq(station_id)
        & master["sensor"].eq(sensor)
        & master["valid_data"]
        & master["stac_product_match"]
        & master["has_ground_record"]
    ].copy()

    qa_only = st.checkbox(
        "Only accepted QA pairs",
        value=True,
        key="comparison_qa"
    )

    if qa_only:
        data = data.loc[data["qa_pair_valid"]]

    if data.empty:
        st.info("No matching observations for this station.")
        return

    if sensor == "S1":
        geometry = (
            data["orbit_state"].astype(str)
            + " | Orbit "
            + data["relative_orbit"].astype(str)
        )

        data["geometry"] = geometry

        selected_geometry = st.selectbox(
            "Radar acquisition geometry",
            data["geometry"].value_counts().index.tolist(),
            key="comparison_geometry"
        )

        data = data.loc[
            data["geometry"].eq(selected_geometry)
        ]

    platforms = sorted(
        data["platform"].dropna().unique()
    )

    platform = st.selectbox(
        "Satellite platform",
        ["All"] + platforms,
        key="comparison_platform"
    )

    if platform != "All":
        data = data.loc[
            data["platform"].eq(platform)
        ]

    satellite_options = [
        column
        for column in satellite_variables[sensor]
        if column in data.columns
        and data[column].notna().any()
    ]

    ground_options = [
        column
        for column in ground_variables
        if column in data.columns
        and data[column].notna().any()
    ]

    if not satellite_options or not ground_options:
        st.info("No comparable variables available.")
        return

    c1, c2 = st.columns(2)

    satellite = c1.selectbox(
        "Satellite variable",
        satellite_options,
        format_func=lambda value: satellite_variables[sensor][value],
        key=f"comparison_variable_{sensor}"
    )

    ground = c2.selectbox(
        "Hydrological variable",
        ground_options,
        format_func=lambda value: ground_variables[value],
        key="comparison_ground"
    )

    satellite_label = satellite_variables[sensor][satellite]
    ground_label = ground_variables[ground]

    if sensor == "S3":
        satellite_label += " (mW/m²/sr/nm)"

    daily, conflicts = daily_pairs(
        data,
        satellite,
        ground
    )

    if conflicts:
        st.warning(
            f"{conflicts} dates excluded due to "
            "conflicting ground measurements."
        )

    if daily.empty:
        st.info("No complete daily measurement pairs.")
        return

    pearson, spearman = correlations(daily)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Paired days",
        len(daily)
    )

    c2.metric(
        "Satellite acquisitions",
        int(daily["acquisitions"].sum())
    )

    c3.metric(
        "Pearson r",
        format_correlation(pearson),
        help="Linear correlation, ranging from -1 to +1."
    )

    c4.metric(
        "Spearman rho",
        format_correlation(spearman),
        help="Rank-based monotonic correlation."
    )

    if len(daily) < 10:
        st.warning(
            "Very small sample. Interpret correlations "
            "with caution."
        )

    st.markdown("### Paired time series")

    satellite_chart = alt.Chart(daily).mark_circle(
        color="#34d399",
        size=65
    ).encode(
        x=alt.X(
            "date:T",
            title=None,
            axis=alt.Axis(format="%d %b %Y")
        ),
        y=alt.Y(
            "satellite_value:Q",
            title=satellite_label,
            scale=alt.Scale(zero=False)
        ),
        tooltip=[
            alt.Tooltip(
                "date:T",
                title="Date",
                format="%d %b %Y"
            ),
            alt.Tooltip(
                "satellite_value:Q",
                title=satellite_label,
                format=".4f"
            ),
            alt.Tooltip(
                "acquisitions:Q",
                title="Acquisitions"
            )
        ]
    ).properties(height=240)

    ground_chart = alt.Chart(daily).mark_circle(
        color="#38bdf8",
        size=65
    ).encode(
        x=alt.X(
            "date:T",
            title="Paired measurement date",
            axis=alt.Axis(format="%d %b %Y")
        ),
        y=alt.Y(
            "ground_value:Q",
            title=ground_label,
            scale=alt.Scale(zero=False)
        ),
        tooltip=[
            alt.Tooltip(
                "date:T",
                title="Date",
                format="%d %b %Y"
            ),
            alt.Tooltip(
                "ground_value:Q",
                title=ground_label,
                format=".4f"
            )
        ]
    ).properties(height=240)

    combined = alt.vconcat(
        satellite_chart,
        ground_chart
    ).resolve_scale(
        x="shared",
        y="independent"
    )

    st.altair_chart(
        combined,
        use_container_width=True
    )

    st.markdown("### Correlation scatter plot")

    scatter = alt.Chart(daily).mark_circle(
        color="#38bdf8",
        size=80,
        opacity=0.8
    ).encode(
        x=alt.X(
            "satellite_value:Q",
            title=satellite_label,
            scale=alt.Scale(zero=False)
        ),
        y=alt.Y(
            "ground_value:Q",
            title=ground_label,
            scale=alt.Scale(zero=False)
        ),
        tooltip=[
            alt.Tooltip(
                "date:T",
                title="Date",
                format="%d %b %Y"
            ),
            alt.Tooltip(
                "satellite_value:Q",
                title=satellite_label,
                format=".4f"
            ),
            alt.Tooltip(
                "ground_value:Q",
                title=ground_label,
                format=".4f"
            )
        ]
    )

    chart = scatter

    if pearson is not None and np.isfinite(pearson):
        trend = scatter.transform_regression(
            "satellite_value",
            "ground_value"
        ).mark_line(
            color="#f59e0b",
            strokeDash=[6, 4]
        ).encode(
            x="satellite_value:Q",
            y="ground_value:Q"
        )

        chart = scatter + trend

    st.altair_chart(
        chart.properties(height=400).interactive(),
        use_container_width=True
    )

    st.markdown("### Paired dataset")

    table = daily.copy()

    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    table["station_id"] = station_id
    table["station_name"] = station_name
    table["sensor"] = sensor
    table["platform_filter"] = platform
    table["qa_only"] = qa_only

    if sensor == "S1":
        table["radar_geometry"] = selected_geometry

    table = table.rename(columns={
        "satellite_value": satellite,
        "ground_value": ground
    })

    st.dataframe(
        table,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download paired dataset (CSV)",
        data=table.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"{sensor}_{satellite}_{ground}_comparison.csv",
        mime="text/csv"
    )

    st.info(
        "Satellite observations are aggregated using the "
        "daily median. Each date contributes one pair. "
        "Correlations are exploratory and do not establish "
        "causality or predictive accuracy."
    )
