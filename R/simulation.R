
# ==================================================
# 1. Simulation settings
# ==================================================

set.seed(123)

n_values <- c(50, 100)
p_values <- c(4, 6)
rho_values <- c(0.95, 0.99)
sigma_values <- c(1, 5)

N_sim <- 1

# Total number of scenarios
total_scenarios <- length(n_values) *
                   length(p_values) *
                   length(rho_values) *
                   length(sigma_values)

# Store final results
all_results <- list()

# ==================================================
# 2. Monte Carlo simulation
# ==================================================

scenario <- 0

for (n in n_values) {
  for (p in p_values) {
    for (rho in rho_values) {
      for (sigma in sigma_values) {

        scenario <- scenario + 1

        # ----------------------------------------------
        # True regression coefficients
        # Condition: beta' beta = 1
        # ----------------------------------------------

        beta_true <- rep(1 / sqrt(p), p)

        # ----------------------------------------------
        # Covariance matrix
        # ----------------------------------------------

        Sigma <- outer(
          1:p, 1:p,
          function(i, j) rho ^ abs(i - j)
        )

        # Cholesky decomposition
        L <- t(chol(Sigma))

        # ----------------------------------------------
        # Store MSE for each replication
        # ----------------------------------------------

        ols_mse <- numeric(N_sim)
        hkb_mse <- numeric(N_sim)
        lw_mse <- numeric(N_sim)

        # ----------------------------------------------
        # Monte Carlo iterations
        # ----------------------------------------------

        for (sim in 1:N_sim) {

          # Generate correlated explanatory variables
          Z <- matrix(
            rnorm(n * p, 0, 1),
            nrow = n,
            ncol = p
          )

          X <- Z %*% t(L)

          # Generate random error
          epsilon <- rnorm(n, 0, sigma)

          # Generate dependent variable
          y <- as.vector(X %*% beta_true + epsilon)

          # ------------------------------------------
          # OLS estimation
          # ------------------------------------------

          XtX <- t(X) %*% X
          Xty <- t(X) %*% y

          beta_ols <- solve(XtX, Xty)

          # Estimate error variance
          residuals <- y - X %*% beta_ols

          sigma2_hat <- as.numeric(
            t(residuals) %*% residuals
          ) / (n - p)

          # ------------------------------------------
          # Ridge-HKB estimator
          # ------------------------------------------

          k_hkb <- (
            p * sigma2_hat /
            as.numeric(t(beta_ols) %*% beta_ols)
          )

          beta_hkb <- solve(
            XtX + k_hkb * diag(p),
            Xty
          )

          # ------------------------------------------
          # Ridge-LW estimator
          # ------------------------------------------

          k_lw <- (
            p * sigma2_hat /
            as.numeric(t(beta_ols) %*% XtX %*% beta_ols)
          )

          beta_lw <- solve(
            XtX + k_lw * diag(p),
            Xty
          )

          # ------------------------------------------
          # Calculate MSE in each replication
          # ------------------------------------------

          ols_mse[sim] <- mean(
            (beta_ols - beta_true)^2
          )

          hkb_mse[sim] <- mean(
            (beta_hkb - beta_true)^2
          )

          lw_mse[sim] <- mean(
            (beta_lw - beta_true)^2
          )
        }

        # ==================================================
        # 3. Calculate average MSE for each scenario
        # ==================================================

        MSE_OLS <- mean(ols_mse)
        MSE_HKB <- mean(hkb_mse)
        MSE_LW <- mean(lw_mse)

        # ----------------------------------------------
        # Save scenario results
        # ----------------------------------------------

        all_results[[scenario]] <- data.frame(
          n = n,
          p = p,
          rho = rho,
          sigma = sigma,
          Beta_Beta = as.numeric(
            t(beta_true) %*% beta_true
          ),
          MSE_OLS = MSE_OLS,
          MSE_HKB = MSE_HKB,
          MSE_LW = MSE_LW
        )

        cat(
          sprintf(
            "Scenario %d/%d completed: n=%d, p=%d, rho=%s, sigma=%s\n",
            scenario,
            total_scenarios,
            n,
            p,
            rho,
            sigma
          )
        )
      }
    }
  }
}

# ==================================================
# 4. Final results
# ==================================================

results <- do.call(rbind, all_results)

rownames(results) <- NULL

cat("\n==========================================\n")
cat("MONTE CARLO SIMULATION RESULTS\n")
cat("==========================================\n")

print(results, row.names = FALSE)

# ==================================================
# 5. Save results to CSV
# ==================================================

if (!dir.exists("results")) {
  dir.create("results")
}

output_file <- "results/ridge_test_results.csv"

write.csv(
  results,
  output_file,
  row.names = FALSE
)

cat("\n==========================================\n")
cat(
  sprintf(
    "All %d scenarios completed successfully!\n",
    total_scenarios
  )
)

cat("Results saved in:\n")
cat(output_file, "\n")
cat("==========================================\n")
