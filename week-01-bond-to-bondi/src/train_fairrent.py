"""Evaluate log-rent models on a future quarter, reporting dollars per week."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from .models import LinearRegressionGD
from .features import RentFeatures, TYPES
from .export import locations, write, WEB, records


def scores(y, p):
    return dict(
        mae=mean_absolute_error(y, p),
        rmse=root_mean_squared_error(y, p),
        r2=r2_score(y, p),
    )


def scratch():
    # Small steps keep full-batch gradient descent stable across correlated columns.
    return LinearRegressionGD(lr=0.18, epochs=980, l2=0.0001)


def compact(X, y):
    """Preserve every training row's contribution without dense one-hot data.

    For centred columns A = [X, y], the squared loss depends only on A.T A.
    Its square root has just p+1 rows and the same Gram matrix. Lasso divides
    by sample count, so we correct the penalty for this compression below.
    """
    y = np.asarray(y)
    gram, xy, y2 = LinearRegressionGD.moments(X, y)
    mu = gram[0, 1:]
    cov = gram[1:, 1:] - np.outer(mu, mu)
    cross = xy[1:] - mu * y.mean()
    joined = np.block(
        [[cov, cross[:, None]], [cross[None, :], np.array([[y2 - y.mean() ** 2]])]]
    )
    eigenvalues, vectors = np.linalg.eigh(joined)
    root = np.sqrt(np.maximum(0, eigenvalues) * len(y))[:, None] * vectors.T
    return root, mu, y.mean(), len(y)


def regularized(estimator, alpha, summary):
    root, mu, avg, n = summary
    penalty = alpha * n / len(root) if estimator is Lasso else alpha
    model = estimator(alpha=penalty, fit_intercept=False, max_iter=50000, tol=1e-6)
    model.fit(root[:, :-1], root[:, -1])
    model.intercept_ = avg - mu @ model.coef_
    return model


def tune(train):
    months = np.sort(train.month.unique())
    options = {
        "Ridge": (Ridge, [10, 100, 1000, 10000]),
        "Lasso": (Lasso, [0.00001, 0.0001, 0.001, 0.01]),
    }
    errors = {name: {a: [] for a in alphas} for name, (_, alphas) in options.items()}
    # Split distinct months, so rows on the same date cannot straddle a fold.
    for tr, va in TimeSeriesSplit(n_splits=3, test_size=3).split(months):
        a = train[train.month.isin(months[tr])]
        b = train[train.month.isin(months[va])]
        enc = RentFeatures(a)
        X, Z = enc.transform(a), enc.transform(b)
        summary = compact(X, np.log(a.rent))
        for name, (estimator, alphas) in options.items():
            for alpha in alphas:
                model = regularized(estimator, alpha, summary)
                errors[name][alpha].append(
                    mean_absolute_error(b.rent, np.exp(model.predict(Z)))
                )
    return {
        name: min(values, key=lambda x: np.mean(values[x]))
        for name, values in errors.items()
    }


def dollar_basis(enc, w):
    # Exactly one postcode is active per row. Shift the common postcode
    # offset to the intercept so each shown effect is relative to the
    # training mix, without changing any fitted values.
    beta = w[1:] / enc.scale
    pc = np.array([key.startswith("pc_") for key in enc.names])
    offset = np.average(beta[pc], weights=enc.scale[pc] ** 2)
    beta[pc] -= offset
    return w[0] + offset, beta


def replay(train):
    # Replay the validation experiment separately. The final estimator can
    # then learn from those extra three months without touching the test.
    split = sorted(train.month.unique())[-3]
    earlier, later = train[train.month < split], train[train.month >= split]
    enc = RentFeatures(earlier)
    X = enc.transform(earlier)
    model = scratch().fit(X, np.log(earlier.rent))
    val = model.moments(enc.transform(later), np.log(later.rent).to_numpy())
    fit = model.moments(X, np.log(earlier.rent).to_numpy())
    top = np.argsort(-np.abs(dollar_basis(enc, model.path[-1])[1]))[:6]

    def loss(m, w):
        gram, rhs, c = m
        return (w @ gram @ w - 2 * w @ rhs + c) / 2

    return [
        dict(
            epoch=i,
            intercept=dollar_basis(enc, w)[0],
            top_coefficients={enc.names[j]: dollar_basis(enc, w)[1][j] for j in top},
            train_loss=loss(fit, w),
            val_loss=loss(val, w),
        )
        for i, w in enumerate(model.path)
        if i % 20 == 0
    ]


def train_rent(df):
    split = sorted(df.month.unique())[-3]
    train, test = df[df.month < split], df[df.month >= split].copy()
    labels = ["postcode", "bedrooms"]
    median = train.groupby(labels).rent.median()
    baseline = (
        median.reindex(pd.MultiIndex.from_frame(test[labels]))
        .fillna(train.rent.median())
        .to_numpy()
    )
    enc = RentFeatures(train)
    X, Z = enc.transform(train), enc.transform(test)
    y = np.log(train.rent.to_numpy())
    scratch_model = scratch().fit(X, y)
    prediction = np.exp(scratch_model.predict(Z))
    metrics = {
        "Median": scores(test.rent, baseline),
        "Linear GD": scores(test.rent, prediction),
    }
    chosen = tune(train)
    for name, estimator in [("Ridge", Ridge), ("Lasso", Lasso)]:
        m = regularized(estimator, chosen[name], compact(X, y))
        metrics[name] = dict(
            scores(test.rent, np.exp(m.predict(Z))), alpha=chosen[name]
        )
    print("FairRent", metrics, flush=True)
    # The requested empirical interval uses test residuals. It is descriptive,
    # so we cannot claim an independent estimate of its future coverage.
    low, high = np.quantile(test.rent / prediction, [0.1, 0.9])
    places = locations(train, enc.codes)
    names = {
        "bedrooms": "Each bedroom",
        "months_since_start": "Time trend",
        "pc_other": "Other postcode",
    }
    names.update({f"dwelling_{k}": v for k, v in TYPES.items() if k != "F"})
    names.update(
        {f"pc_{r['postcode']}": f"{r['suburb']} ({r['postcode']})" for r in places}
    )
    base, weights = dollar_basis(enc, scratch_model.path[-1])
    data = dict(
        target="log_weekly_rent",
        intercept=base,
        features=enc.names,
        coefficients=weights,
        labels=names,
        postcodes=places,
        dwelling_types=[
            dict(code=k, label=TYPES[k]) for k in enc.types if k in ("F", "H", "T")
        ],
        months_since_start_now=df.month.nunique() - 1,
        month=df.month.max(),
        fair_band=dict(low_ratio=low, high_ratio=high),
        baseline=dict(
            sydney_median=train.rent.median(), intercept_dollars=np.exp(base)
        ),
        training_history=replay(train),
        metrics=dict(**metrics["Linear GD"], baseline_mae=metrics["Median"]["mae"]),
        results=metrics,
        train_n=len(train),
        test_n=len(test),
        test_from=split,
    )
    write(WEB / "fairrent.json", data)
    test["predicted"] = prediction
    checks = records(
        test.sample(20, random_state=42)[
            ["postcode", "bedrooms", "dwelling", "month", "predicted"]
        ].round({"predicted": 4})
    )
    return data, test, dict(zip(enc.names, m.coef_ / enc.scale)), checks
