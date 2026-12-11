
import numpy as np
import pandas as pd
from pathlib import Path

from ridge_estimators.estimators import (
    ols_estimator,
    ridge_hkb,
    ridge_lw,
)


def run_simulation(
    n_values=(50, 100),
    p_values=(4, 6),
    rho_values=(0.95, 0.99),
    sigma_values=(1, 5),
    n_sim=1,
    seed=123,
):
    rng = np.random.default_rng(seed)
    results = []

    total_scenarios = (
        len(n_values)
        * len(p_values)
        * len(rho_values)
        * len(sigma_values)
    )

    scenario = 0

    for n in n_values:
        for p in p_values:
            for rho in rho_values:
                for sigma in sigma_values:

                    scenario += 1

                    beta_true = np.repeat(1 / np.sqrt(p), p)

                    Sigma = np.fromfunction(
                        lambda i, j: rho ** np.abs(i - j),
                        (p, p),
                    )

                    # Cholesky decomposition
                    L = np.linalg.cholesky(Sigma).T

                    ols_mse = []
                    hkb_mse = []
                    lw_mse = []

                    for sim in range(n_sim):

                        Z = rng.normal(0, 1, size=(n, p))
                        X = Z @ L

                        epsilon = rng.normal(0, sigma, size=n)
                        y = X @ beta_true + epsilon

                        beta_ols, _ = ols_estimator(X, y)
                        beta_hkb, _ = ridge_hkb(X, y)
                        beta_lw, _ = ridge_lw(X, y)

                        ols_mse.append(
                            np.mean((beta_ols - beta_true) ** 2)
                        )

                        hkb_mse.append(
                            np.mean((beta_hkb - beta_true) ** 2)
                        )

                        lw_mse.append(
                            np.mean((beta_lw - beta_true) ** 2)
                        )

                    results.append({
                        "n": n,
                        "p": p,
                        "rho": rho,
                        "sigma": sigma,
                        "Beta_Beta": np.sum(beta_true ** 2),
                        "MSE_OLS": np.mean(ols_mse),
                        "MSE_HKB": np.mean(hkb_mse),
                        "MSE_LW": np.mean(lw_mse),
                    })

                    print(
                        f"Scenario {scenario}/{total_scenarios} completed"
                    )

    return pd.DataFrame(results)


if __name__ == "__main__":

    df = run_simulation()

    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "python_test_results.csv"

    df.to_csv(output_file, index=False)

    print("\nAll scenarios completed successfully!")
    print(f"Results saved to: {output_file}")
    print(df.to_string(index=False))
