"""Fit every vocabulary and scale on the earlier time block only."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler
from .clean_bonds import TYPES

RAIN = ["rain_24h", "rain_48h", "rain_72h"]


def add_rain(samples, rain):
    # Calendar joins matter. A row shift would skip over missing reports.
    df = samples.copy()
    previous = []
    for k, name in enumerate(RAIN, 1):
        lag = f"lag_{k}"
        previous.append(lag)
        shifted = rain.assign(date=rain.date + pd.Timedelta(days=k)).rename(
            columns={"mm": lag}
        )
        df = df.merge(
            shifted, on=["date", "station"], how="left", validate="many_to_one"
        )
        df[name] = df[previous].sum(axis=1, min_count=k)
    return (
        df.dropna(subset=RAIN)
        .drop(columns=previous)
        .sort_values("date")
        .reset_index(drop=True)
    )


class RentFeatures:
    def __init__(self, train):
        counts = train.postcode.value_counts()
        self.codes = sorted(counts[counts >= 30].index)
        self.start = pd.Period(train.month.min(), freq="M")
        self.types = sorted(set(train.dwelling) & set(TYPES))
        self.names = (
            ["bedrooms", "months_since_start"]
            + ["dwelling_" + c for c in self.types if c != "F"]
            + [f"pc_{c}" for c in self.codes]
            + ["pc_other"]
        )
        # Dividing by column RMS keeps rare postcodes learnable. Exporting
        # raw-space weights later removes this scaling from the web model.
        self.scale = np.ones(len(self.names))
        X = self.transform(train)
        self.scale = np.sqrt(np.asarray(X.power(2).mean(axis=0)).ravel())
        self.scale[self.scale < 1e-8] = 1.0

    def transform(self, df):
        n = len(df)
        months = (
            (df.date.dt.year - self.start.year) * 12
            + df.date.dt.month
            - self.start.month
        )
        idx = {s: i for i, s in enumerate(self.names)}
        # At most four active features per row, so a sparse matrix avoids
        # allocating hundreds of megabytes of almost entirely zero entries.
        pc = (
            df.postcode.map({c: idx[f"pc_{c}"] for c in self.codes})
            .fillna(idx["pc_other"])
            .to_numpy(int)
        )
        typ = (
            df.dwelling.map({c: idx["dwelling_" + c] for c in self.types if c != "F"})
            .fillna(-1)
            .to_numpy(int)
        )
        col = np.concatenate([np.zeros(n, int), np.ones(n, int), typ, pc])
        row = np.tile(np.arange(n), 4)
        values = np.concatenate([df.bedrooms, months, np.ones(2 * n)])
        use = col >= 0
        return csr_matrix(
            (values[use] / self.scale[col[use]], (row[use], col[use])),
            shape=(n, len(idx)),
        )


class SwimFeatures:
    def __init__(self, train):
        self.beaches = sorted(train.beach.unique())
        self.names = (
            RAIN + ["type_harbour", "summer"] + ["site_" + b for b in self.beaches]
        )
        self.scaler = StandardScaler().fit(self.design(train))

    def design(self, df):
        return np.column_stack(
            [df[RAIN], (df.type == "harbour"), df.date.dt.month.isin([12, 1, 2])]
            + [df.beach == b for b in self.beaches]
        ).astype(float)

    def transform(self, df):
        return self.scaler.transform(self.design(df))
