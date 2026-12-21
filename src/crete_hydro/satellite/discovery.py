import pandas as pd


COLLECTIONS = {
    "S1": "sentinel-1-grd",
    "S2": "sentinel-2-l1c",
    "S3": "sentinel-3-olci-1-efr-ntc"
}


def items_to_table(items):
    rows = []

    for item in items:
        properties = item.get("properties", {})

        rows.append({
            "item_id": item.get("id"),
            "datetime": properties.get("datetime"),
            "platform": properties.get("platform"),
            "orbit_state": properties.get("sat:orbit_state"),
            "absolute_orbit": properties.get("sat:absolute_orbit"),
            "relative_orbit": properties.get("sat:relative_orbit")
        })

    return pd.DataFrame(rows, columns=[
        "item_id",
        "datetime",
        "platform",
        "orbit_state",
        "absolute_orbit",
        "relative_orbit"
    ])


def build_unique_acquisitions(items, sensor):
    if sensor not in COLLECTIONS:
        raise ValueError(f"Unsupported sensor: {sensor}")

    if items.empty:
        return pd.DataFrame()

    df = items.copy()

    if df["item_id"].isna().any():
        raise ValueError("STAC item without ID")

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce"
    )

    if df["datetime"].isna().any():
        raise ValueError("STAC item without valid datetime")

    df = df.drop_duplicates(subset=["item_id"])

    df["date"] = df["datetime"].dt.date

    group_columns = [
        "date",
        "platform",
        "orbit_state",
        "absolute_orbit",
        "relative_orbit"
    ]

    if sensor == "S2":
        group_columns.append("datetime")

    acquisitions = (
        df.sort_values(["datetime", "item_id"])
        .groupby(group_columns, dropna=False)
        .agg(
            first_datetime=("datetime", "min"),
            last_datetime=("datetime", "max"),
            item_count=("item_id", "count"),
            item_ids=("item_id", list)
        )
        .reset_index()
        .sort_values("first_datetime")
        .reset_index(drop=True)
    )

    acquisitions.insert(0, "sensor", sensor)

    if sensor == "S1":
        acquisitions["request_from"] = (
            acquisitions["first_datetime"]
            - pd.Timedelta(minutes=1)
        )

        acquisitions["request_to"] = (
            acquisitions["last_datetime"]
            + pd.Timedelta(minutes=1)
        )

    elif sensor == "S2":
        acquisitions["request_from"] = (
            acquisitions["first_datetime"]
            - pd.Timedelta(minutes=1)
        )

        acquisitions["request_to"] = (
            acquisitions["last_datetime"]
            + pd.Timedelta(minutes=30)
        )

    else:
        acquisitions["request_from"] = pd.NaT
        acquisitions["request_to"] = pd.NaT

    return acquisitions


def discover_bbox(bbox, start_date, end_date, search_items):
    results = {}

    for sensor, collection in COLLECTIONS.items():
        items = search_items(
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
            collections=[collection],
            limit=100
        )

        table = items_to_table(items)

        results[sensor] = build_unique_acquisitions(
            table,
            sensor
        )

    return results
