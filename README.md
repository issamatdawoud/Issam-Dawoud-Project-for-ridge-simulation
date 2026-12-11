# Issam-Dawoud-Project-for-ridge-simulation
Ridge regression simulation
# Ridge Regression Simulation: From R to Python

## Project Overview

This project implements and compares three regression estimators:

- Ordinary Least Squares (OLS)
- Hoerl–Kennard–Baldwin (HKB) ridge estimator
- Lawless–Wang (LW) ridge estimator

The project provides an R implementation and a Python package for conducting simulation experiments and evaluating estimator performance using Mean Squared Error (MSE).

## Project Structure

```text
.
├── R/
│   └── test_simulation.R
├── results/
│   ├── ridge_test_results.csv
│   └── python_test_results.csv
├── src/
│   └── ridge_estimators/
│       ├── __init__.py
│       ├── estimators.py
│       └── simulation.py
├── tests/
│   ├── test_estimators.py
│   └── test_simulation.py
├── notebooks/
│   └── analysis.ipynb
├── pyproject.toml
├── uv.lock
├── CITATION.cff
├── LICENSE
└── README.md
```

## Requirements

- Python 3.14 or later
- uv
- NumPy
- Pandas
- pytest

## Installation

Clone the repository and navigate to the project directory.

Install the project and its dependencies:

```bash
uv sync
```

## Running the Python Simulation

Run the simulation using:

```bash
uv run python -m ridge_estimators.simulation
```

The simulation uses 16 scenarios with one replication per scenario.

The output is saved in:

`results/python_test_results.csv`

## Running the R Simulation

Run the R test simulation using:

```bash
Rscript R/test_simulation.R
```

The R results are saved in:

`results/ridge_test_results.csv`

## Running Tests

Run all tests using:

```bash
uv run pytest -v
```

The test suite checks the OLS, HKB, and LW estimators and the simulation function.

## Simulation Parameters

| Parameter | Values |
|---|---|
| Sample size (n) | 50, 100 |
| Number of predictors (p) | 4, 6 |
| Correlation (rho) | 0.95, 0.99 |
| Error standard deviation (sigma) | 1, 5 |
| Number of replications | 1 |

Total number of scenarios: 16.

## Performance Measure

Estimator performance is evaluated using Mean Squared Error:

\[
MSE = \frac{1}{p}\sum_{j=1}^{p}(\hat{\beta}_j-\beta_j)^2
\]

## Reproducibility

The simulation uses a fixed random seed (123) for reproducibility within each implementation.

R and Python may produce different numerical results because they use different random number generators.

## License

See the `LICENSE` file.

## Citation

See `CITATION.cff` for citation information.
