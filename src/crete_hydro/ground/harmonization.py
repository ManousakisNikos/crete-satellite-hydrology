import pandas as pd


MEASUREMENT_ALIASES = {
    "conductivity": ["conductivity"],
    "water_temperature": [
        "water_temperature",
        "temperature",
        "mpramiana_water_temperature"
    ],
    "water_depth": [
        "water_depth",
        "mpramiana_water_depth"
    ],
    "water_level": [
        "water_level",
        "mpramiana_water_level"
    ],
    "dam_volume": [
        "dam_volume",
        "dum_volume",
        "mpramiana_dum_volume"
    ],
    "precipitation_sum": ["precipitation_sum"],
    "absolute_level": ["absolute_level"]
}


FINAL_COLUMNS = [
    "station_name",
    "source_repository",
    "source_file",
    "datetime",
    *MEASUREMENT_ALIASES.keys()
]


def clean_station_data(raw_data, station_name, resource_id):
    raw_rows = len(raw_data)

    if raw_data.empty:
        return pd.DataFrame(columns=FINAL_COLUMNS), raw_rows, 0, 0

    df = raw_data.copy()
    df.columns = df.columns.str.strip().str.lower()

    required = {"date", "time"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing API columns for {station_name}: {sorted(missing)}"
        )

    df["datetime"] = pd.to_datetime(
        df["date"].astype(str).str.strip()
        + " "
        + df["time"].astype(str).str.strip(),
        format="mixed",
        dayfirst=True,
        errors="coerce"
    )

    invalid_dates = int(df["datetime"].isna().sum())

    df = df[df["datetime"].notna()].copy()

    if "entry_id" in df.columns:
        df["entry_id"] = pd.to_numeric(
            df["entry_id"],
            errors="coerce"
        )
    else:
        df["entry_id"] = range(len(df))

    before_duplicates = len(df)

    df = (
        df.sort_values("entry_id", kind="stable")
        .drop_duplicates(
            subset=["datetime"],
            keep="last"
        )
        .copy()
    )

    duplicates_removed = before_duplicates - len(df)

    for target, aliases in MEASUREMENT_ALIASES.items():
        result = pd.Series(
            float("nan"),
            index=df.index,
            dtype="float64"
        )

        for alias in aliases:
            if alias not in df.columns:
                continue

            values = pd.to_numeric(
                df[alias]
                .astype(str)
                .str.strip()
                .str.replace(",", ".", regex=False),
                errors="coerce"
            )

            result = result.combine_first(values)

        df[target] = result

    df["station_name"] = station_name
    df["source_repository"] = "Open Data Crete API"
    df["source_file"] = resource_id

    df = (
        df[FINAL_COLUMNS]
        .sort_values("datetime")
        .reset_index(drop=True)
    )

    return df, raw_rows, invalid_dates, duplicates_removed
