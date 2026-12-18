"""Convert local calendar dates and SILO daily rainfall into tidy tables."""

import pandas as pd
import numpy as np
from .download import RAW, LOCATIONS, sites
from .clean_bonds import OUT


def read_rain(path, location):
    # Patched series include estimates. Both SILO products already use mm.
    frame = pd.read_csv(path)
    if location == "66037" and (
        not frame.station.eq(66037).all() or frame.daily_rain_source.isna().any()
    ):
        raise ValueError("Unexpected SILO station or missing source flag")
    dates = pd.DatetimeIndex(pd.to_datetime(frame["YYYY-MM-DD"], format="%Y-%m-%d"))
    values = pd.to_numeric(frame.daily_rain)
    if (
        not dates.equals(pd.date_range("2021-11-01", "2026-11-30"))
        or not np.isfinite(values).all()
        or (values < 0).any()
    ):
        raise ValueError(f"Incomplete or invalid SILO series for {location}")
    return zip([location] * len(frame), dates, values)


def rainfall():
    for location in LOCATIONS:
        yield from read_rain(RAW / f"rainfall/silo-{location}.csv", location)


def nearest(lat, lon):
    # Haversine's central angle increases monotonically with this quantity.
    def distance(station):
        y, x = LOCATIONS[station]
        a, b, c, d = np.radians([lat, lon, y, x])
        return (
            np.sin((a - c) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((b - d) / 2) ** 2
        )

    return min(LOCATIONS, key=distance)


def clean():
    df = pd.read_csv(RAW / "beachwatch/lab.csv").rename(
        columns={
            "Swim site": "beach",
            "Date": "date",
            "Latitude": "lat",
            "Longitude": "lon",
            "Enterococci (cfu/100mL)": "enterococci",
        }
    )
    # Truncate before parsing so midnight Sydney never slips back a UTC day.
    df["date"] = pd.to_datetime(df.date.str[:10], format="%Y-%m-%d")
    df["enterococci"] = pd.to_numeric(df.enterococci, errors="coerce")
    df["type"] = df.beach.map(
        {
            s["site_name"]: "ocean" if s["site_type"] == "Ocean beach" else "harbour"
            for s in sites()
        }
    )
    df = df[["beach", "type", "lat", "lon", "date", "enterococci"]].dropna()
    df = (
        df[df.date.between("2021-12-01", "2026-11-30") & (df.enterococci >= 0)]
        .sort_values("date")
        .reset_index(drop=True)
    )
    df["station"] = [nearest(a, b) for a, b in zip(df.lat, df.lon)]
    df["unsafe"] = (df.enterococci > 100).astype(int)
    rain = pd.DataFrame(rainfall(), columns=["station", "date", "mm"])
    print(
        "Samples",
        len(df),
        "sites",
        df.beach.nunique(),
        "rain records",
        rain.groupby("station").size().to_dict(),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "beach_samples.parquet", index=False)
    rain.to_parquet(OUT / "rainfall.parquet", index=False)
    return df, rain
