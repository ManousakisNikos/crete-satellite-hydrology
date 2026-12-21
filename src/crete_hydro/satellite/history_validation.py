from crete_hydro.satellite.sentinel2_api import sample_filename


KEYS = ["bbox_id", "sensor", "image_file", "station_id"]


def expected_s2_keys(acquisitions, stations):
    keys = [
        (
            str(acquisition["bbox_id"]),
            "S2",
            sample_filename(acquisition, station),
            str(station["station_id"])
        )
        for _, acquisition in acquisitions.iterrows()
        for _, station in stations.iterrows()
    ]

    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate expected acquisition keys")

    return set(keys)


def saved_keys(data):
    if data.empty:
        return set()

    if data[KEYS].isna().any().any():
        raise ValueError("Missing record key")

    return set(data[KEYS].astype(str).itertuples(index=False, name=None))


def coverage_status(expected, satellite, master):
    satellite_keys = saved_keys(satellite)
    master_keys = saved_keys(master)

    result = {
        "missing_satellite": len(expected - satellite_keys),
        "missing_master": len(expected - master_keys),
        "unexpected_satellite": len(satellite_keys - expected),
        "unexpected_master": len(master_keys - expected),
        "duplicate_satellite": len(satellite) - len(satellite_keys),
        "duplicate_master": len(master) - len(master_keys)
    }

    result["complete"] = not any(result.values())
    return result
