"""Convert local calendar dates and GHCN-Daily precipitation into tidy tables."""

from calendar import monthrange
import pandas as pd
import numpy as np
from .download import RAW, STATIONS, sites
from .clean_bonds import OUT


def rainfall():
    # https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt
    # Each day has five characters for tenths of a mm and three flags.
    # 'a' identifies Bureau observations. Skip missing, flagged or accumulated
    # readings instead of turning missing days into evidence of dry weather.
    for station in STATIONS:
        for line in (RAW / f"rainfall/{station}.dly").read_text().splitlines():
            if line[17:21] != "PRCP" or not "202111" <= line[11:17] <= "202611":
                continue
            year, month = int(line[11:15]), int(line[15:17])
            for i in range(monthrange(year, month)[1]):
                day = line[21 + i * 8 : 29 + i * 8]
                if (
                    int(day[:5]) >= 0
                    and day[6] == " "
                    and day[7] == "a"
                    and day[5] != "P"
                ):
                    yield (station, pd.Timestamp(year, month, i + 1), int(day[:5]) / 10)


def nearest(lat, lon):
    # Haversine's central angle increases monotonically with this quantity.
    def distance(station):
        y, x = STATIONS[station]
        a, b, c, d = np.radians([lat, lon, y, x])
        return (
            np.sin((a - c) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((b - d) / 2) ** 2
        )

    return min(STATIONS, key=distance)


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
