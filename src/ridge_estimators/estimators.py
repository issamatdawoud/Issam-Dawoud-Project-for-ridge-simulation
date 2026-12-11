
import numpy as np


def ols_estimator(X, y):
    """Calculate the Ordinary Least Squares estimator."""
    n, p = X.shape

    beta_ols = np.linalg.solve(X.T @ X, X.T @ y)

    residuals = y - X @ beta_ols
    sigma2_hat = (residuals.T @ residuals) / (n - p)

    return beta_ols, sigma2_hat


def ridge_hkb(X, y):
    """Calculate the Hoerl-Kennard-Baldwin ridge estimator."""
    beta_ols, sigma2_hat = ols_estimator(X, y)

    p = X.shape[1]

    k_hkb = (
        p * sigma2_hat
        / (beta_ols.T @ beta_ols)
    )

    beta_hkb = np.linalg.solve(
        X.T @ X + k_hkb * np.eye(p),
        X.T @ y,
    )

    return beta_hkb, k_hkb


def ridge_lw(X, y):
    """Calculate the Lawless-Wang ridge estimator."""
    beta_ols, sigma2_hat = ols_estimator(X, y)

    p = X.shape[1]

    k_lw = (
        p * sigma2_hat
        / (beta_ols.T @ X.T @ X @ beta_ols)
    )

    beta_lw = np.linalg.solve(
        X.T @ X + k_lw * np.eye(p),
        X.T @ y,
    )

    return beta_lw, k_lw
