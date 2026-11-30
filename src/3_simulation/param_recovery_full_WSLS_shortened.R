# ============================================================================
# GROUP & INDIV PARAMETER RECOVERY - HIERARCHICAL WSLS (win-stay / lose-switch)
#
# This script performs parameter recovery for a hierarchical WSLS model using simulated group data stored in JSON format.
# It fits the model using JAGS, extracts inferred parameters, and compares them to the true parameters used in the simulations.
# ============================================================================
# this is a slightly cleaned up version of the original (!!)

library(pacman)
pacman::p_load(R2jags, parallel, jsonlite)

# setup
set.seed(1234)
root_path <- "~/IGT_LLM_DecisionMaking"
# root_path <- "C:/Users/Igiba/Documents/decision_making_proj/IGT_GPT_DecisionMaking2026" # laptop
data_file   <- file.path(root_path, "src/3_simulation/recovery/simulated_data", "simulated_group_winlose.json")
model_file  <- file.path(root_path, "models", "simpler_models", "2nd_try", "WSLS_hier_no_epsilon.txt")
results_dir <- file.path(root_path, "src/3_simulation/recovery/results")

data <- jsonlite::fromJSON(data_file) # Load JSON simulated group data

#using median not mode or mean!!

# ---------------------------
# SETUP & PARAMETER NAMES
# ---------------------------
par_names     <- c("prob_stay_win", "prob_switch_lose")  # base names (= individual-level names in JAGS output)
mu_params     <- paste0("mu_", par_names, "_raw")        # raw = probit (odd naming, but whatever)
lambda_params <- paste0("lambda_", par_names)
group_params  <- c(mu_params, lambda_params)
n_par         <- length(par_names)

n_groups  <- length(data$x)
#n_groups <- 10 # for testing
max_nsubs <- max(sapply(data$x, nrow))

# storage: group-level, individual-level, convergence
true_mu <- infer_mu <- true_lambda <- infer_lambda <- matrix(NA, n_groups, n_par)
true_indiv <- infer_indiv <- array(NA, dim = c(n_groups, max_nsubs, n_par))
rhat_vals <- matrix(NA, n_groups, length(group_params),
                    dimnames = list(NULL, paste0("Rhat_", group_params)))
max_rhat <- min_ess <- n_subjects <- rep(NA, n_groups)

# output paths
csv_file         <- file.path(results_dir, "param_recovery_group_WSLS_incremental.csv")
csv_indiv_file   <- file.path(results_dir, "param_recovery_indiv_WSLS_incremental.csv")
plot_mu_file     <- file.path(results_dir, "recovery_mu_WSLS_incremental.png")
plot_lambda_file <- file.path(results_dir, "recovery_lambda_WSLS_incremental.png")
plot_indiv_file  <- file.path(results_dir, "recovery_indiv_WSLS_incremental.png")

# ---------------------------
# HELPERS
# ---------------------------
# true individual params from JSON (_sub suffix); handles matrix / data frame / list structures
get_true_indiv <- function(i, p, nsubs) {
  p_json <- paste0(p, "_sub")
  v <- data[[p_json]][[i]]
  if (is.null(v)) {
    warning(sprintf("Group %d: Parameter %s is NULL", i, p_json)); return(NULL)
  }
  v <- if (is.matrix(v)) as.vector(t(v)) else unlist(v)  # matrix: transpose then vectorize
  if (length(v) < nsubs) {
    warning(sprintf("Group %d: Parameter %s has length %d but nsubs=%d", i, p_json, length(v), nsubs))
    return(NULL)
  }
  v[1:nsubs]
}

# matrix -> data frame with prefixed column names (e.g. "true_" + mu_params)
named_df <- function(m, prefix, names) setNames(as.data.frame(m), paste0(prefix, names))

# recovery metrics: r, slope, bias, RMSE
recovery_metrics <- function(true_v, infer_v) c(
  r     = cor(true_v, infer_v, use = "complete.obs"),
  slope = unname(coef(lm(infer_v ~ true_v))[2]),
  bias  = mean(infer_v - true_v, na.rm = TRUE),
  rmse  = sqrt(mean((infer_v - true_v)^2, na.rm = TRUE))
)

# true vs inferred scatter with identity line (perfect recovery)
scatter_true_infer <- function(true_v, infer_v, title, ...) {
  plot(true_v, infer_v, main = title, xlab = "True", ylab = "Inferred", ...)
  abline(a = 0, b = 1, col = "red")
}

# incremental group-level plot (mu or lambda); r is only shown once 3+ groups are done
plot_group_params <- function(file, stems, completed) {
  n <- sum(completed)
  png(file, width = 1800, height = 600, res = 150)
  par(mfrow = c(1, 3), mar = c(3, 3, 2, 1))
  for (stem in stems) {
    true_v  <- df_group[[paste0("true_", stem)]][completed]
    infer_v <- df_group[[paste0("infer_", stem)]][completed]
    scatter_true_infer(true_v, infer_v, sub("^(mu|lambda)_", "", stem))
    lab <- if (n >= 3) sprintf("r=%.3f\nn=%d", cor(true_v, infer_v, use = "complete.obs"), n) else sprintf("n=%d", n)
    legend("topleft", legend = lab, bty = "n", cex = 0.8)
  }
  dev.off()
}

# ---------------------------
# LOOP OVER GROUPS
# ---------------------------
start_time <- Sys.time()
print(paste0("Simulation started: ", start_time))

for (i in 1:n_groups) {
  cat(sprintf("\n=== Processing group %d/%d ===\n", i, n_groups))
  
  # extract choices (from simulated data) and true parameters
  x <- data$x[[i]] + 1
  nsubs <- nrow(x)
  n_subjects[i] <- nsubs
  
  true_mu[i, ]     <- sapply(mu_params,     function(p) as.numeric(data[[p]][i]))
  true_lambda[i, ] <- sapply(lambda_params, function(p) as.numeric(data[[p]][i]))
  for (k in 1:n_par) {
    v <- get_true_indiv(i, par_names[k], nsubs)
    if (!is.null(v)) true_indiv[i, 1:nsubs, k] <- v
  }
  
  # run JAGS
  jags_data <- list(x = x, X = data$X[[i]], ntrials = rep(ncol(x), nsubs), nsubs = nsubs)
  cat("Running JAGS ...\n")
  group_start <- Sys.time()
  
  samples <- jags.parallel(
    data = jags_data,
    inits = NULL,
    parameters.to.save = c(group_params, par_names),
    model.file = model_file,
    n.chains = 3,
    n.iter = 10000, #i upped all this to have slightly better convergence overall (will also be reflected in all plots after this)
    n.burnin = 2000,
    n.thin = 1,
    n.cluster = 4,
    jags.seed = 1234
  )
  
  # ---------------------------
  # CONVERGENCE DIAGNOSTICS (DETAILED)
  # ---------------------------
  # note: only exact row names match, so this covers the group-level parameters
  # (individual ones are stored as e.g. "prob_stay_win[1]")
  summary_mat <- samples$BUGSoutput$summary
  conv_params <- intersect(c(group_params, par_names), rownames(summary_mat))
  max_rhat[i] <- max(summary_mat[conv_params, "Rhat"],  na.rm = TRUE)
  min_ess[i]  <- min(summary_mat[conv_params, "n.eff"], na.rm = TRUE)
  rhat_vals[i, ] <- summary_mat[match(group_params, rownames(summary_mat)), "Rhat"] # NA if missing
  
  cat("\nConvergence diagnostics:\n")
  print(summary_mat[conv_params, c("Rhat", "n.eff")], digits = 3) #prints the summary table
  cat(sprintf("Group %d completed in %.2f minutes\n", i,
              as.numeric(difftime(Sys.time(), group_start, units = "mins"))))
  
  if (max_rhat[i] > 1.1) {
    warning(sprintf("Group %d: Poor convergence (Rhat = %.3f)\n", i, max_rhat[i])) #this is fine, recovers ok, also its usually lambda (precision) that is bad
  }
  
  # store inferred medians (group mu & lambda, individual; median instead of MPD)
  sims <- samples$BUGSoutput$sims.list
  infer_mu[i, ]     <- sapply(mu_params,     function(p) median(sims[[p]]))
  infer_lambda[i, ] <- sapply(lambda_params, function(p) median(sims[[p]]))
  for (k in 1:n_par) infer_indiv[i, 1:nsubs, k] <- apply(sims[[par_names[k]]], 2, median)
  
  # ---------------------------
  # SAVE INCREMENTAL RESULTS (group & individual level)
  # ---------------------------
  df_group <- data.frame(
    group_id = 1:n_groups, nsubs = n_subjects, max_rhat = max_rhat, min_ess = min_ess,
    named_df(true_mu,      "true_",  mu_params),
    named_df(infer_mu,     "infer_", mu_params),
    named_df(true_lambda,  "true_",  lambda_params),
    named_df(infer_lambda, "infer_", lambda_params),
    rhat_vals
  )
  write.csv(df_group, csv_file, row.names = FALSE)
  cat(sprintf("Saved group-level results to %s\n", basename(csv_file)))
  
  done <- which(!is.na(n_subjects) & n_subjects > 0)
  df_indiv <- do.call(rbind, lapply(done, function(g) {
    s <- seq_len(n_subjects[g])
    data.frame(group_id = g, subject_id = s,
               named_df(matrix(true_indiv[g, s, ],  ncol = n_par), "true_",  par_names),
               named_df(matrix(infer_indiv[g, s, ], ncol = n_par), "infer_", par_names))
  }))
  write.csv(df_indiv, csv_indiv_file, row.names = FALSE)
  cat(sprintf("Saved individual-level results to %s\n", basename(csv_indiv_file)))
  
  # ---------------------------
  # UPDATE PLOTS (done per run!) - can only make plots if 2 or more groups are done
  # ---------------------------
  completed <- !is.na(infer_mu[, 1])
  if (sum(completed) >= 2) {
    plot_group_params(plot_mu_file,     mu_params,     completed)
    plot_group_params(plot_lambda_file, lambda_params, completed)
    
    df_indiv_complete <- df_indiv[complete.cases(df_indiv), ]
    if (nrow(df_indiv_complete) >= 10) {
      png(plot_indiv_file, width = 1800, height = 600, res = 150)
      par(mfrow = c(1, 3), mar = c(3, 3, 2, 1))
      for (p in par_names) {
        true_v  <- df_indiv_complete[[paste0("true_", p)]]
        infer_v <- df_indiv_complete[[paste0("infer_", p)]]
        scatter_true_infer(true_v, infer_v, paste("Individual", p), pch = 20, cex = 0.5)
        mtext(sprintf("r=%.3f, n=%d", cor(true_v, infer_v, use = "complete.obs"), nrow(df_indiv_complete)),
              side = 3, line = 0.5, adj = 0, cex = 0.7)
      }
      dev.off()
    }
  }
  
  # print progress
  elapsed <- as.numeric(difftime(Sys.time(), start_time, units = "mins"))
  cat(sprintf("Elapsed: %.1f min | Avg: %.1f min/group | Est. remaining: %.1f min\n",
              elapsed, elapsed / i, elapsed / i * (n_groups - i)))
}

# ---------------------------
# FINAL SUMMARY
# ---------------------------
total_time <- difftime(Sys.time(), start_time, units = "mins")
cat("\n=== FINAL RESULTS ===\n")
cat(sprintf("Total runtime: %.2f minutes (%.2f hours)\n", total_time, total_time / 60))
cat(sprintf("Group-level results: %s\n", csv_file))
cat(sprintf("Individual-level results: %s\n", csv_indiv_file))

completed   <- !is.na(infer_mu[, 1])
df_complete <- df_group[completed, ]

# ---------------------------
# GROUP-LEVEL RECOVERY METRICS (r, slope, bias, RMSE) for mu & lambda
# (same value repeated on every completed row, NA otherwise)
# ---------------------------
for (stem in group_params) {
  m <- recovery_metrics(df_complete[[paste0("true_", stem)]], df_complete[[paste0("infer_", stem)]])
  for (k in c("r", "bias", "rmse", "slope")) {
    col <- paste0(stem, "_", k)
    df_group[[col]] <- NA
    df_group[completed, col] <- m[[k]]
  }
}
write.csv(df_group, csv_file, row.names = FALSE) # overwrite group CSV with metrics
cat(sprintf("Updated group CSV with recovery metrics: %s\n", basename(csv_file)))

# ---------------------------
# INDIVIDUAL-LEVEL RECOVERY METRICS
# ---------------------------
if (exists("df_indiv") && nrow(df_indiv) > 0) {
  df_indiv_complete <- df_indiv[complete.cases(df_indiv), ]
  df_indiv_summary <- do.call(rbind, lapply(par_names, function(p) {
    m <- recovery_metrics(df_indiv_complete[[paste0("true_", p)]], df_indiv_complete[[paste0("infer_", p)]])
    data.frame(parameter = p, t(m[c("r", "slope", "bias", "rmse")]))
  }))
  write.csv(df_indiv_summary, file.path(results_dir, "param_recovery_indiv_summary_WSLS.csv"), row.names = FALSE)
  cat("Saved individual-level summary metrics: param_recovery_indiv_summary_WSLS.csv\n")
}

# ---------------------------
# CONVERGENCE DIAGNOSTICS SUMMARY (EXTRA)
# ---------------------------
cat("\n=== CONVERGENCE DIAGNOSTICS ===\n")
cat(sprintf("Groups with Rhat > 1.1: %d/%d\n",
            sum(max_rhat > 1.1, na.rm = TRUE), sum(!is.na(max_rhat)))) #THIS IS JUST ONE BAD RHAT PER ALL THE PARAMS for x out y groups
cat(sprintf("Mean max Rhat: %.3f (SD=%.3f)\n", mean(max_rhat, na.rm = TRUE), sd(max_rhat, na.rm = TRUE)))
cat(sprintf("Mean min ESS: %.0f (SD=%.0f)\n", mean(min_ess, na.rm = TRUE), sd(min_ess, na.rm = TRUE))) #low n for some of the vars
cat("\nDone!\n")

# ---------------------------
# CONVERGENCE DIAGNOSTICS SUMMARY (EXTRA) (RHAT & PARAMETER EXTREMENESS)
# ---------------------------
df_diag <- df_group
prob_cols <- paste0("true_", par_names)
for (k in 1:n_par) df_diag[[prob_cols[k]]] <- pnorm(df_diag[[paste0("true_", mu_params[k])]]) # raw mus -> probability scale
df_diag$bad_rhat <- df_diag$max_rhat > 1.1 # flag problematic convergence
print(table(df_diag$bad_rhat, useNA = "ifany"))

cat("\nMean transformed parameters by Rhat group:\n")
print(aggregate(df_diag[, c(prob_cols, paste0("Rhat_", group_params))],
                by = list(bad_rhat = df_diag$bad_rhat), FUN = mean, na.rm = TRUE))

cat("\nProportion of extreme values (p < .05 or > .95):\n")
extreme_percent <- function(x) mean(x < 0.05 | x > 0.95, na.rm = TRUE) * 100 # fairly high, but it seems recovery is still ok?
#amount of extreme variables, in percent (around 8-13%)
print(aggregate(df_diag[, prob_cols], by = list(bad_rhat = df_diag$bad_rhat), FUN = extreme_percent))

# ---------------------------
# FINAL FIGURE (paper version!! so the figures are the same for group-diff & param recovery): A = subject level, B = group means
# ---------------------------
labels <- c(prob_stay_win = "P(Stay | Win)", prob_switch_lose = "P(Switch | Lose)")

recovery_panel <- function(true_v, infer_v, title, scale, ...) {
  ok <- complete.cases(true_v, infer_v)
  true_v <- true_v[ok]; infer_v <- infer_v[ok]
  m <- recovery_metrics(true_v, infer_v)
  plot(true_v, infer_v, main = title,
       xlab = paste0("True (", scale, ")"), ylab = paste0("Recovered (", scale, ")"), ...)
  abline(a = 0, b = 1, col = "red")
  legend("topleft", bty = "n", cex = 0.85,
         legend = sprintf("r = %.2f\nRMSE = %.2f\nBias = %.3f\nn = %d",
                          m[["r"]], m[["rmse"]], m[["bias"]], length(true_v)))
}

png(file.path(results_dir, "figure_parameter_recovery.png"), width = 2000, height = 2000, res = 200)
par(mfrow = c(2, 2), mar = c(4.5, 4.5, 2.5, 1), oma = c(0, 2, 0, 0))

for (p in names(labels)) {  # A) subject level (probability scale)
  recovery_panel(df_indiv_complete[[paste0("true_", p)]], df_indiv_complete[[paste0("infer_", p)]],
                 paste("Individual", labels[p]), "probability", pch = 20, cex = 0.4)
}
for (p in names(labels)) {  # B) group means (probit scale)
  recovery_panel(df_complete[[paste0("true_mu_", p, "_raw")]], df_complete[[paste0("infer_mu_", p, "_raw")]],
                 paste("Group mean", labels[p]), "probit")
}
  
mtext("A)", side = 2, outer = TRUE, at = 0.97, las = 1, line = 0.5, font = 2, cex = 1.3)
mtext("B)", side = 2, outer = TRUE, at = 0.47, las = 1, line = 0.5, font = 2, cex = 1.3)
dev.off()