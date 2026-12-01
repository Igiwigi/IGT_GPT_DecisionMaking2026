# ============================================================================
# POSTERIOR PREDICTIVE CHECK TABLE (for paper report)
# for making the table in the paper 
# ============================================================================

# ---- Settings ----
#root_path <- "~/IGT_LLM_DecisionMaking"
root_path <- "C:/Users/Igiba/Documents/IGT_LLM_DecisionMaking" #on laptop
ppc_dir <- file.path(root_path, "src", "2_estimation", "posterior_predictive_checks", "posterior_predictive_plots")

groups <- c(ahn_hc = "Human", gpt_OLD_2023 = "GPT-2023", gpt_NEW_2025 = "GPT-2025") # file name = label

# ---- 1. Read the summary files ----
num <- "(-?[0-9.]+)"

# pulls the numbers out of one line of the summary text (stops if the line isn't found)
grab <- function(text, pattern, file) {
  m <- regmatches(text, regexec(pattern, text))[[1]]
  if (length(m) == 0) stop("Could not find '", pattern, "' in ", basename(file))
  as.numeric(m[-1])
}

read_summary <- function(file, label) {
  text <- paste(readLines(file, warn = FALSE), collapse = "\n")
  obs  <- grab(text, paste0("Observed total:\\s*", num), file)
  pred <- grab(text, paste0("Predicted mean:\\s*", num, "\\s*\\[", num, ",\\s*", num, "\\]"), file)
  p    <- grab(text, paste0("Bayesian p-value:\\s*", num), file)
  ws   <- grab(text, paste0("Win-Stay:\\s*Obs=", num, ",\\s*Pred=", num, "\\s*\\[", num, ",\\s*", num, "\\],\\s*p=", num), file)
  ls   <- grab(text, paste0("Lose-Switch:\\s*Obs=", num, ",\\s*Pred=", num, "\\s*\\[", num, ",\\s*", num, "\\],\\s*p=", num), file)
  
  data.frame(
    group     = label,
    statistic = c("Total switches", "P(stay|win)", "P(switch|lose)"),
    observed  = c(obs, ws[1], ls[1]),
    predicted = c(pred[1], ws[2], ls[2]),
    lower     = c(pred[2], ws[3], ls[3]),
    upper     = c(pred[3], ws[4], ls[4]),
    p         = c(p, ws[5], ls[5])
  )
}

ppc <- do.call(rbind, lapply(names(groups), function(g) {
  read_summary(file.path(ppc_dir, paste0("PPC_summary_WSLS_", g, ".txt")), groups[[g]])
}))

# ---- 2. Format the numbers for display ----
# switches as whole numbers, everything else with 2 decimals
fmt <- function(x, counts) {
  counts <- rep_len(counts, length(x)) # ifelse() only returns as many values as 'counts' has!
  ifelse(counts, sprintf("%.0f", x), sprintf("%.2f", x))
}

is_count <- ppc$statistic == "Total switches"
display <- data.frame(
  Group            = ppc$group,
  Statistic        = ppc$statistic,
  Observed         = fmt(ppc$observed, is_count),
  Predicted        = fmt(ppc$predicted, is_count),
  `95% interval`   = paste0("[", fmt(ppc$lower, is_count), ", ", fmt(ppc$upper, is_count), "]"),
  p                = fmt(ppc$p, FALSE),
  check.names      = FALSE
)

# ---- 3. Save ----
fmt_file <- file.path(ppc_dir, "PPC_table_WSLS.csv")  # rounded, ready for the paper
write.csv(display, fmt_file, row.names = FALSE, fileEncoding = "UTF-8")

print(display)
cat("\nSaved:", fmt_file, "\n")