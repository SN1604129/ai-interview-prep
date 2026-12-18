"""Estimate a historical sample exceeding 100 cfu/100 mL, never illness."""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    average_precision_score,
    auc,
)
from sklearn.linear_model import LogisticRegression
from .models import LogisticRegressionGD
from .features import SwimFeatures, RAIN
from .export import write, WEB, records


def cutoff(y, p):
    # Sort actual validation scores. The last positive needed to attain
    # 80% recall defines the greatest admissible cutoff, ties included.
    positives = np.sort(p[np.asarray(y) == 1])[::-1]
    if len(positives) == 0:
        raise ValueError("No exceedances in validation season")
    return positives[int(np.ceil(0.8 * len(positives))) - 1]


def at(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel()
    return dict(
        t=t,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        accuracy=(tp + tn) / len(y),
    )


def evaluate(y, p, t):
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(
        **at(y, p, t),
        pr_auc=auc(recall, precision),
        average_precision=average_precision_score(y, p),
    )


def train_swim(df):
    # Use the latest complete Australian meteorological season for testing.
    train = df[df.date < "2026-06-01"]
    val = df[df.date.between("2026-06-01", "2026-08-31")]
    test = df[df.date >= "2026-09-01"].copy()
    enc = SwimFeatures(train)
    X, V, Z = map(enc.transform, [train, val, test])
    y = train.unsafe.to_numpy()
    model = LogisticRegressionGD(0.35, 700, l2=0.001).fit(X, y)
    balanced = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X, y)
    threshold = cutoff(val.unsafe, model.predict_proba(V))
    t2 = cutoff(val.unsafe, balanced.predict_proba(V)[:, 1])
    p = model.predict_proba(Z)
    scores = {
        "Rain rule": evaluate(
            test.unsafe, (test.rain_48h.to_numpy() > 10).astype(float), 0.5
        ),
        "Logistic GD": evaluate(test.unsafe, p, threshold),
        "Balanced logistic": evaluate(test.unsafe, balanced.predict_proba(Z)[:, 1], t2),
    }
    print("SwimCast", scores, flush=True)
    print(
        f"Always predicting below the cut would be {1-test.unsafe.mean():.1%} accurate but miss every exceedance."
    )
    grid = sorted([i / 100 for i in range(5, 96)] + [threshold])
    precision, recall, _ = precision_recall_curve(test.unsafe, p)
    pr = [dict(precision=a, recall=b) for a, b in zip(precision, recall)]
    sites = (
        train.groupby("beach", as_index=False)
        .agg(type=("type", "first"), lat=("lat", "median"), lon=("lon", "median"))
        .rename(columns={"beach": "name"})
    )
    # Curves average the actual site models within each type. Keep summer
    # fixed and the same 24/72-hour assumptions as in the page controls.
    curve = {}
    for typ, group in sites.groupby("type"):
        scenarios = pd.DataFrame(
            [
                dict(
                    beach=b,
                    type=typ,
                    date=pd.Timestamp("2026-12-01"),
                    rain_24h=0.6 * r,
                    rain_48h=r,
                    rain_72h=1.2 * r,
                )
                for r in range(101)
                for b in group.name
            ]
        )
        scenarios["p"] = model.predict_proba(enc.transform(scenarios))
        curve[typ] = [
            dict(rain=r, p=x) for r, x in scenarios.groupby("rain_48h").p.mean().items()
        ]
    data = dict(
        intercept=model.intercept_,
        features=enc.names,
        coefficients=model.coef_,
        scaler=dict(mean=enc.scaler.mean_, std=enc.scaler.scale_),
        beaches=records(sites.round({"lat": 5, "lon": 5})),
        threshold=threshold,
        threshold_grid=[at(test.unsafe, p, t) for t in grid],
        curve=curve,
        metrics=scores["Logistic GD"],
        results=scores,
        validation=at(val.unsafe, model.predict_proba(V), threshold),
        train_n=len(train),
        val_n=len(val),
        test_n=len(test),
    )
    write(WEB / "swimcast.json", data)
    test["p"] = p
    checks = test.sample(20, random_state=20)[
        RAIN + ["beach", "type", "date", "p"]
    ].copy()
    checks["summer"] = checks.pop("date").dt.month.isin([12, 1, 2])
    return data, pr, checks.to_dict("records")
