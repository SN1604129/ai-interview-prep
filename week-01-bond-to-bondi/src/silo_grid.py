"""Extract one Terrey Hills grid cell from SILO's anonymous public archive."""

import csv
import tempfile
from datetime import date
from pathlib import Path

from netCDF4 import Dataset, num2date
import numpy as np
import requests

ARCHIVE = (
    "https://silo-open-data.s3.ap-southeast-2.amazonaws.com/Official/annual/daily_rain"
)
GRID = (-33.70, 151.25)


def annual(year):
    # SILO stores one entire Australian grid per daily chunk. Only keep
    # one annual NetCDF on disk at a time and cache the extracted series.
    with tempfile.TemporaryDirectory() as temp:
        filename = Path(temp) / f"{year}.daily_rain.nc"
        with requests.get(
            f"{ARCHIVE}/{filename.name}", stream=True, timeout=120
        ) as response:
            response.raise_for_status()
            with filename.open("wb") as out:
                for block in response.iter_content(1024**2):
                    out.write(block)
        with Dataset(filename) as f:
            rain = f["daily_rain"]
            if rain.units != "mm" or rain.dimensions != ("time", "lat", "lon"):
                raise ValueError("Unexpected SILO rainfall grid")
            i, j = [
                np.flatnonzero(np.isclose(f[k][:], x, rtol=0, atol=0.0001)).item()
                for k, x in zip(("lat", "lon"), GRID)
            ]
            days = num2date(f["time"][:], f["time"].units)
            for day, value in zip(days, rain[:, i, j]):
                d = date(day.year, day.month, day.day)
                if date(2021, 11, 1) <= d <= date(2026, 11, 30):
                    if np.ma.is_masked(value) or not np.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid SILO grid value on {d}")
                    yield (d.isoformat(), round(float(value), 3))


def grid_csv(path):
    rows = []
    for year in range(2021, 2027):
        print("SILO grid", year, flush=True)
        rows.extend(annual(year))
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["YYYY-MM-DD", "daily_rain"])
        writer.writerows(rows)
