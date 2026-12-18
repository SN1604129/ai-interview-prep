"""Synthetic arrays are confined to unit tests. Export checks use real rows."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from src.models import LinearRegressionGD, LogisticRegressionGD
from src.features import add_rain
from src.train_fairrent import compact, regularized
from src.train_swimcast import cutoff


def test_regression():
    rng = np.random.default_rng(21)
    X = rng.normal(size=(320, 4))
    y = X @ np.array([0.3, -0.5, 0.2, 1.2]) + rng.normal(size=len(X))
    fit = LinearRegressionGD().fit(X, y)
    expected = LinearRegression().fit(X, y)
    np.testing.assert_allclose(fit.coef_, expected.coef_, atol=1e-6)
    assert fit.loss_history[-1] < fit.loss_history[0]
    for kind in [Ridge, Lasso]:
        exact = kind(alpha=0.01, tol=1e-6).fit(X, y)
        compressed = regularized(kind, 0.01, compact(X, y))
        np.testing.assert_allclose(exact.predict(X), compressed.predict(X), atol=1e-5)


def test_logistic():
    rng = np.random.default_rng(22)
    X = rng.normal(size=(700, 3))
    y = (X[:, 0] + rng.logistic(size=len(X)) > 0).astype(int)
    fit = LogisticRegressionGD(epochs=1800).fit(X, y)
    ref = LogisticRegression(C=np.inf, tol=1e-10).fit(X, y)
    np.testing.assert_allclose(fit.coef_, ref.coef_[0], atol=1e-5)
    np.testing.assert_allclose(
        fit.predict_proba(X), ref.predict_proba(X)[:, 1], atol=1e-5
    )
    assert cutoff([1, 1, 1, 1, 1, 0], np.array([0.1, 0.3, 0.5, 0.8, 0.9, 0.95])) == 0.3


def test_lags():
    dates = pd.date_range("2025-01-01", periods=5)
    rows = pd.DataFrame(dict(date=dates, station="A", mm=[1.0, 2.0, 3.0, 99.0, 100.0]))
    samples = rows[["date", "station"]]
    out = add_rain(samples, rows)
    assert out[["rain_24h", "rain_48h", "rain_72h"]].values.tolist() == [
        [3, 5, 6],
        [99, 102, 104],
    ]
    assert add_rain(samples, rows.drop(index=2)).empty


def test_all_lags_on_observed_data():
    rows = pd.read_parquet("data/processed/rainfall.parquet")
    water = add_rain(pd.read_parquet("data/processed/beach_samples.parquet"), rows)
    byday = rows.set_index(["station", "date"]).mm
    for k in [1, 2, 3]:
        observed = sum(
            byday.reindex(
                pd.MultiIndex.from_arrays(
                    [water.station, water.date - pd.Timedelta(days=i)]
                )
            ).to_numpy()
            for i in range(1, k + 1)
        )
        np.testing.assert_allclose(water[f"rain_{24*k}h"], observed)


def read(name):
    return json.loads(Path(name).read_text())


def test_export_parity():
    checks = read("data/processed/checks.json")
    rent = read("web/models/fairrent.json")
    swim = read("web/models/swimcast.json")
    assert len(checks["rent"]) == len(checks["swim"]) == 20
    for row in checks["rent"]:
        code = "pc_" + str(row["postcode"])
        values = {
            "bedrooms": row["bedrooms"],
            "months_since_start": pd.Period(row["month"], "M").ordinal
            - pd.Period("2024-12", "M").ordinal,
            "dwelling_" + row["dwelling"]: 1,
            code if code in rent["features"] else "pc_other": 1,
        }
        pred = np.exp(
            rent["intercept"]
            + np.dot(rent["coefficients"], [values.get(k, 0) for k in rent["features"]])
        )
        assert abs(row["predicted"] - pred) < 0.0001
    for row in checks["swim"]:
        values = {
            **row,
            "type_harbour": row["type"] == "harbour",
            "site_" + row["beach"]: 1,
        }
        x = np.array([values.get(k, 0) for k in swim["features"]])
        z = (x - swim["scaler"]["mean"]) / swim["scaler"]["std"]
        p = 1 / (1 + np.exp(-(swim["intercept"] + np.dot(z, swim["coefficients"]))))
        assert abs(row["p"] - p) < 1e-10
