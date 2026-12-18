"""Portable, strict JSON. No raw addresses, rows with dates, or executable pickle."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from .download import RAW

WEB = Path("web/models")
FIG = Path("reports/figures")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    def plain(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x.item()

    path.write_text(
        json.dumps(
            data,
            default=plain,
            allow_nan=False,
            ensure_ascii=False,
            indent=2 if path.name == "metrics.json" else None,
            separators=(",", ":"),
        )
        + "\n"
    )


def locations(train, codes):
    # A postcode can represent many localities. Use one name as a short label
    # and keep the other names as search aliases. Regions are SA4 groups.
    labels = pd.read_csv(
        RAW / "postcodes.csv",
        usecols=["postcode", "state", "type", "locality", "sa4name"],
        dtype=str,
    )
    labels = labels[
        (labels.state == "NSW")
        & ((labels.type == "Delivery Area") | (labels.postcode == "2174"))
    ].copy()
    labels["postcode"] = pd.to_numeric(labels.postcode, errors="coerce")
    preferred = {
        2000: "Sydney",
        2207: "Bexley",
        2026: "Bondi",
        2095: "Manly",
        2150: "Parramatta",
        2060: "North Sydney",
        2030: "Vaucluse",
        2770: "Mount Druitt",
    }
    medians = train.groupby("postcode").rent.median()
    rows = []
    for code in codes:
        local = labels[labels.postcode == code]
        names = sorted(set(local.locality.str.title()))
        region = local.sa4name.dropna().mode()
        rows.append(
            dict(
                postcode=code,
                suburb=preferred.get(code, names[0] if names else f"Postcode {code}"),
                aliases=names,
                region=(
                    region.iat[0].removeprefix("Sydney - ")
                    if len(region)
                    else "Unassigned"
                ),
                median_rent=medians[code],
            )
        )
    return rows


def records(df):
    return df.round(4).to_dict("records")
