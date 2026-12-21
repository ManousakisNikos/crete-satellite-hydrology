import numpy as np
import pandas as pd
import rasterio

from pyproj import Transformer
from rasterio.windows import Window


def acquisition_id(first_datetime, platform, absolute_orbit):
    date = pd.Timestamp(first_datetime).strftime("%Y%m%d")
    satellite = str(platform).replace("sentinel-", "S").upper()
    orbit = int(absolute_orbit)

    return f"S1_{date}_{satellite}_ORB{orbit}"


def extract_station_pixels(image_file, stations, bbox_id, acquisition_datetime):
    records = []

    with rasterio.open(image_file) as src:
        if src.count != 3 or src.crs is None:
            raise ValueError(f"Invalid Sentinel-1 raster: {image_file}")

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
            vv = np.nan
            vh = np.nan
            mask_value = np.nan

            if inside:
                values = src.read(
                    [1, 2, 3],
                    window=Window(col, row, 1, 1)
                )[:, 0, 0]

                mask_value = float(values[2])

                valid = bool(
                    np.isfinite(values).all()
                    and mask_value > 0
                )

                if valid:
                    vv = float(values[0])
                    vh = float(values[1])

            records.append({
                "bbox_id": bbox_id,
                "sensor": "S1",
                "image_file": image_file.name,
                "acquisition_datetime": acquisition_datetime,
                "station_id": station.station_id,
                "station_name": station.station_name,
                "longitude": station.longitude,
                "latitude": station.latitude,
                "inside_image": inside,
                "valid_data": valid,
                "pixel_row": row if inside else None,
                "pixel_column": col if inside else None,
                "vv": vv,
                "vh": vh,
                "data_mask": mask_value
            })

    return records
