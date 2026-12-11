
import numpy as np

from ridge_estimators.estimators import (
    ols_estimator,
    ridge_hkb,
    ridge_lw,
)


def test_ols_estimator():
    """Test OLS estimation on a dataset with known coefficients."""
    X = np.array([
        [1, 0],
        [0, 1],
        [1, 1],
        [2, 1],
        [1, 2],
    ], dtype=float)

    beta_true = np.array([2.0, 3.0])
    y = X @ beta_true

    beta_ols, sigma2_hat = ols_estimator(X, y)

    np.testing.assert_allclose(beta_ols, beta_true, atol=1e-10)
    assert sigma2_hat >= 0


def test_ridge_hkb():
    """Test the HKB ridge estimator."""
    rng = np.random.default_rng(123)

    X = rng.normal(size=(50, 4))
    y = X @ np.array([1.0, 0.5, 0.5, 0.5])
    y += rng.normal(0, 1, size=50)

    beta, k = ridge_hkb(X, y)

    assert beta.shape == (4,)
    assert np.all(np.isfinite(beta))
    assert np.isfinite(k)
    assert k > 0


def test_ridge_lw():
    """Test the LW ridge estimator."""
    rng = np.random.default_rng(123)

    X = rng.normal(size=(50, 4))
    y = X @ np.array([1.0, 0.5, 0.5, 0.5])
    y += rng.normal(0, 1, size=50)

    beta, k = ridge_lw(X, y)

    assert beta.shape == (4,)
    assert np.all(np.isfinite(beta))
    assert np.isfinite(k)
    assert k > 0
