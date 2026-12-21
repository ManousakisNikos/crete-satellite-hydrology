from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from pyproj import Transformer
from rasterio.windows import Window


BANDS = [
    "B01", "B02", "B03", "B04",
    "B05", "B06", "B07", "B08",
    "B8A", "B09", "B10", "B11",
    "B12"
]


def acquisition_id(first_datetime, platform, absolute_orbit):
    date = pd.Timestamp(first_datetime).strftime("%Y%m%d")
    satellite = str(platform).replace("sentinel-", "S").upper()
    orbit = int(absolute_orbit)

    return f"S2_{date}_{satellite}_ORB{orbit}"


def extract_station_pixels(image_file, stations, bbox_id, acquisition_datetime):
    image_file = Path(image_file)
    records = []

    with rasterio.open(image_file) as src:
        if src.count != 14 or src.crs is None:
            raise ValueError(f"Invalid Sentinel-2 raster: {image_file}")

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

            values = None
            mask_value = np.nan
            valid = False
            spectral_valid = False

            if inside:
                values = src.read(
                    window=Window(col, row, 1, 1)
                )[:, 0, 0]

                mask_value = float(values[13])

                valid = bool(
                    np.isfinite(mask_value)
                    and mask_value > 0
                )

                spectral_valid = bool(
                    valid and np.isfinite(values[:13]).all()
                )

            record = {
                "bbox_id": bbox_id,
                "sensor": "S2",
                "image_file": image_file.name,
                "acquisition_datetime": acquisition_datetime,
                "station_id": station.station_id,
                "station_name": station.station_name,
                "longitude": station.longitude,
                "latitude": station.latitude,
                "inside_image": inside,
                "valid_data": valid,
                "spectral_valid": spectral_valid,
                "pixel_row": row if inside else None,
                "pixel_column": col if inside else None,
                "data_mask": mask_value
            }

            for index, band in enumerate(BANDS):
                value = np.nan

                if valid and np.isfinite(values[index]):
                    value = float(values[index])

                record[band] = value

            records.append(record)

    return records
