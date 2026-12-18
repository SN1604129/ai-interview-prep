"""Read the legend-bearing NSW workbooks and audit each exclusion once."""

from pathlib import Path
import pandas as pd
from .download import RAW

OUT = Path("data/processed")
SYDNEY = ((2000, 2249), (2555, 2574), (2740, 2786))
TYPES = {
    "F": "Flat / unit",
    "H": "House",
    "T": "Townhouse / terrace",
    "O": "Other",
    "U": "Unknown",
}


def read_month(path):
    sheet = pd.read_excel(path, header=None, engine="calamine")
    start = next(
        i
        for i, row in sheet.head(25).iterrows()
        if any("postcode" in str(c).lower() for c in row)
    )
    names = sheet.iloc[start].astype(str).str.lower().str.replace(" ", "")
    keys = dict(
        date="lodg",
        postcode="postcode",
        dwelling="dwelling",
        bedrooms="bedroom",
        rent="rent",
    )
    cols = {
        name: sheet.loc[start + 1 :, names.str.contains(key)].squeeze("columns")
        for name, key in keys.items()
    }
    return pd.DataFrame(cols).dropna(how="all")


def clean():
    df = pd.concat(
        [read_month(f) for f in sorted((RAW / "bonds").glob("*.xlsx"))],
        ignore_index=True,
    )
    df["date"] = pd.to_datetime(df.date, errors="coerce", format="mixed", dayfirst=True)
    for col in ("postcode", "bedrooms", "rent"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["dwelling"] = df.dwelling.astype(str).str.strip().str.upper()
    keep = pd.Series(True, index=df.index)
    for reason, valid in [
        ("outside window or missing date", df.date.between("2024-12-01", "2026-11-30")),
        ("unknown or invalid bedrooms", df.bedrooms.isin(range(7))),
        ("invalid weekly rent", df.rent.between(100, 5000)),
        ("invalid dwelling type", df.dwelling.isin(TYPES)),
        (
            "outside postcode ranges",
            pd.concat([df.postcode.between(a, b) for a, b in SYDNEY], axis=1).any(
                axis=1
            ),
        ),
    ]:
        print(reason, int((keep & ~valid).sum()))
        keep &= valid
    print("Bonds kept", int(keep.sum()), "dropped", int((~keep).sum()))
    df = (
        df[keep]
        .astype({"postcode": int, "bedrooms": int})
        .sort_values("date")
        .reset_index(drop=True)
    )
    df["month"] = df.date.dt.strftime("%Y-%m")
    assert df.month.nunique() == 24
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "bonds.parquet", index=False)
    return df
