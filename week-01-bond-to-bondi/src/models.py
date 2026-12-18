"""Two full-batch estimators. The optimisation itself uses only NumPy."""

import numpy as np


class LinearRegressionGD:
    """Minimise mean squared error / 2 + l2 * ||w||² / 2.

    With a leading column of ones, gradient = X.T @ (Xw-y) / n.
    Cache X.T @ X / n and X.T @ y / n once. Each step is then independent
    of the number of records. The intercept is never penalised.
    """

    def __init__(self, lr=0.1, epochs=500, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    @staticmethod
    def moments(X, y):
        # Matrix products also accept a sparse design without densifying it.
        n = len(y)
        gram = X.T @ X
        if hasattr(gram, "toarray"):
            gram = gram.toarray()
        mu = np.asarray(X.mean(axis=0)).reshape(-1)
        gram = np.block([[np.ones((1, 1)), mu[None, :]], [mu[:, None], gram / n]])
        return gram, np.r_[y.mean(), X.T @ y / n], y @ y / n

    def fit(self, X, y):
        gram, rhs, const = self.moments(X, np.asarray(y, dtype=float))
        w = np.zeros(len(rhs))
        w[0] = rhs[0]  # Start at the best constant prediction.
        self.loss_history = []
        self.path = []
        penalty = np.r_[0.0, np.full(len(rhs) - 1, self.l2)]
        for epoch in range(self.epochs + 1):
            gw = gram @ w + penalty * w
            self.loss_history.append((w @ gw - 2 * w @ rhs + const) / 2)
            self.path.append(w.copy())
            w -= self.lr * (gw - rhs)
        self.intercept_, self.coef_ = self.path[-1][0], self.path[-1][1:]
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class LogisticRegressionGD:
    """Mean binary cross entropy + l2 * ||w||² / 2.

    Differentiating log(1+exp(z))-yz gives sigmoid(z)-y, so the gradient
    is the average feature vector weighted by probability error.
    """

    def __init__(self, lr=0.1, epochs=500, l2=0.0, balanced=False):
        self.lr, self.epochs, self.l2, self.balanced = lr, epochs, l2, balanced

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        weights = np.ones_like(y)
        if self.balanced:
            # Equal total weight for both classes reduces the incentive to
            # ignore rare exceedances. Scores then need prior correction.
            weights = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        self.intercept_ = 0.0
        self.coef_ = np.zeros(X.shape[1])
        self.loss_history = []
        for _ in range(self.epochs):
            z = X @ self.coef_ + self.intercept_
            self.loss_history.append(
                np.mean(weights * (np.logaddexp(0, z) - y * z))
                + 0.5 * self.l2 * (self.coef_ @ self.coef_)
            )
            residual = weights * (np.exp(-np.logaddexp(0, -z)) - y)
            self.coef_ -= self.lr * (X.T @ residual / len(y) + self.l2 * self.coef_)
            self.intercept_ -= self.lr * residual.mean()
        return self

    def predict_proba(self, X):
        return np.exp(-np.logaddexp(0, -(X @ self.coef_ + self.intercept_)))

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
