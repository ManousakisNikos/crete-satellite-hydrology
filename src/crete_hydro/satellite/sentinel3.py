from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from pyproj import Transformer
from rasterio.windows import Window


BANDS = [
    f"Oa{i:02d}_radiance"
    for i in range(1, 22)
]


def acquisition_id(first_datetime, platform, absolute_orbit):
    date = pd.Timestamp(first_datetime).strftime("%Y%m%d")
    satellite = str(platform).replace("sentinel-", "S").upper()
    orbit = int(absolute_orbit)

    return f"S3_{date}_{satellite}_ORB{orbit}"


def extract_station_pixels(image_file, stations, bbox_id, acquisition_datetime):
    image_file = Path(image_file)
    records = []

    with rasterio.open(image_file) as src:
        if src.count != 21 or src.crs is None:
            raise ValueError(f"Invalid Sentinel-3 raster: {image_file}")

        transformer = Transformer.from_crs(
            "EPSG:4326",
            src.crs,
            always_xy=True
        )

        for station in stations.itertuples(index=False):
            x, y = transformer.transform(
                station.longitude,
                station.latitude
            )

            row, col = src.index(x, y)

            inside = (
                0 <= row < src.height
                and 0 <= col < src.width
            )

            valid = False
            values = None

            if inside:
                values = src.read(
                    window=Window(col, row, 1, 1)
                )[:, 0, 0]

                valid = bool(np.isfinite(values).all())

                if src.nodata is not None:
                    valid = (
                        valid
                        and bool(np.all(values != src.nodata))
                    )

            record = {
                "bbox_id": bbox_id,
                "sensor": "S3",
                "image_file": image_file.name,
                "acquisition_datetime": acquisition_datetime,
                "station_id": station.station_id,
                "station_name": station.station_name,
                "longitude": station.longitude,
                "latitude": station.latitude,
                "inside_image": inside,
                "valid_data": valid,
                "pixel_row": row if inside else None,
                "pixel_column": col if inside else None
            }

            for index, band in enumerate(BANDS):
                value = np.nan

                if valid:
                    value = float(values[index])

                record[band] = value

            records.append(record)

    return records
