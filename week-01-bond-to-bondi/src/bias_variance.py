"""Compare future prediction errors with training errors at 15 degrees."""

import numpy as np
from numpy.polynomial import Polynomial
from .export import WEB, write


def fit_curves(df, places):
    lookup = {s["postcode"]: s["suburb"] for s in places}
    medians = df.groupby(["postcode", "month"]).rent.median().unstack().dropna()
    codes = df[df.postcode.isin(medians.index)].postcode.value_counts().index[:3]
    histories = []
    for code in codes:
        y = medians.loc[code].to_numpy()
        x = np.arange(len(y))
        mask = x < len(y) - 4
        degrees = []
        for degree in range(1, 16):
            # Polynomial.fit rescales time internally to avoid ill-conditioning.
            # Extrapolations may still explode. Do not clip the exported errors.
            curve = Polynomial.fit(x[mask], y[mask], degree)(x)
            diff = np.abs(curve - y)
            degrees.append(
                dict(
                    degree=degree,
                    curve=curve,
                    train_error=diff[mask].mean(),
                    val_error=diff[~mask].mean(),
                )
            )
        histories.append(
            dict(
                postcode=code,
                suburb=lookup[code],
                x=x,
                y=y,
                train_mask=mask,
                degrees=degrees,
            )
        )
    write(WEB / "bias_variance.json", dict(postcodes=histories))
    return histories
