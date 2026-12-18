"""Freeze the study window so a future run won't silently move the test set."""

import json
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

RAW = Path("data/raw")
API = "https://api.beachwatch.nsw.gov.au"
ARCHIVE = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all"
# Station coordinates from NOAA's ghcnd-stations.txt. Observatory Hill 066062
# stopped reporting here in 2020, so use two active Bureau rain gauges.
STATIONS = {"66037": (-33.9465, 151.1731), "66059": (-33.6908, 151.2253)}


def sites():
    features = json.loads((RAW / "locations.json").read_text())["features"]
    return [
        f["properties"]
        for f in features
        if f["properties"]["parent_region"] == "Sydney"
        and (
            f["properties"]["site_type"] == "Ocean beach"
            or f["properties"]["sub_region"] == "Sydney Harbour"
        )
    ]


def download():
    session = requests.Session()
    session.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504]
            )
        ),
    )

    def save(name, url, signature, body=None):
        path = RAW / name
        if path.is_file() and signature in path.read_bytes()[:200]:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading", name, flush=True)
        r = session.request("POST" if body else "GET", url, json=body, timeout=90)
        r.raise_for_status()
        if signature not in r.content[:200]:
            raise ValueError(f"Unexpected file at {url}")
        path.write_bytes(r.content)

    # Exact NSW monthly lodgement links, excluding the refund/holding tables.
    for month, path in json.loads(Path("src/bonds.json").read_text()).items():
        save(f"bonds/{month}.xlsx", "https://www.nsw.gov.au" + path, b"PK")
    save(
        "postcodes.csv",
        "https://raw.githubusercontent.com/matthewproctor/australianpostcodes/master/australian_postcodes.csv",
        b"locality",
    )
    save("locations.json", API + "/sites", b"FeatureCollection")
    # Same query as the Beachwatch public water quality download form.
    # The dates are midnight Sydney time on 1 Dec 2021 and 30 Nov 2026.
    save(
        "beachwatch/lab.csv",
        API + "/explore/lab_results",
        b"Enterococci",
        dict(
            sites=[s["identifier"] for s in sites()],
            include_enterococci=True,
            include_water_temp=False,
            include_conductivity=False,
            start_date="2021-11-30T13:00:00.000Z",
            end_date="2026-11-29T13:00:00.000Z",
        ),
    )
    for station in STATIONS:
        save(f"rainfall/{station}.dly", f"{ARCHIVE}/ASN000{station}.dly", b"ASN000")


if __name__ == "__main__":
    download()
