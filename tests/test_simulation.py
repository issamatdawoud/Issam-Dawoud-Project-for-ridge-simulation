
from ridge_estimators.simulation import run_simulation


def test_run_simulation():
    """Test that the simulation returns the expected scenarios."""
    results = run_simulation(
        n_values=(50, 100),
        p_values=(4, 6),
        rho_values=(0.95, 0.99),
        sigma_values=(1, 5),
        n_sim=1,
        seed=123,
    )

    assert len(results) == 16

    expected_columns = [
        "n",
        "p",
        "rho",
        "sigma",
        "Beta_Beta",
        "MSE_OLS",
        "MSE_HKB",
        "MSE_LW",
    ]

    assert list(results.columns) == expected_columns

    assert results.notna().all().all()

    assert (results["MSE_OLS"] >= 0).all()
    assert (results["MSE_HKB"] >= 0).all()
    assert (results["MSE_LW"] >= 0).all()
