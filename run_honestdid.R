#!/usr/bin/env Rscript

# Rambachan & Roth (2023) HonestDiD Parallel-Trends Sensitivity Analysis.
# Computes Relative Magnitudes (Delta^RM(Mbar)) and Smoothness (Delta^SD(M))
# robust 95% confidence sets and breakdown values for:
#   1. DiD-BCF (combining pre-trend lead posterior draws with main event-study draws)
#   2. Callaway-Sant'Anna DR (universal base period event study)

suppressPackageStartupMessages({
  library(did)
  library(HonestDiD)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  pos <- match(flag, args)
  if (is.na(pos) || pos == length(args)) default else args[[pos + 1L]]
}

in_dir <- get_arg("--in-dir", "sensitivity_analyses/confounding")
out_dir <- get_arg("--out-dir", "sensitivity_analyses/confounding")
rds_path <- get_arg("--rds", "dfp2.rds")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Helper: compute breakdown Mbar / M where 95% robust CI first includes 0
find_breakdown <- function(df_res, grid_col) {
  if (is.null(df_res) || nrow(df_res) == 0) return(NA_real_)
  excludes_zero <- (df_res$lb > 0) | (df_res$ub < 0)
  if (!any(excludes_zero)) return(0.0)
  if (all(excludes_zero)) return(max(df_res[[grid_col]], na.rm = TRUE))
  # Largest value before crossing zero (linear interpolation between last excluding and first including)
  idx_in <- which(!excludes_zero)[1L]
  if (idx_in == 1L) return(0.0)
  x0 <- df_res[[grid_col]][idx_in - 1L]
  x1 <- df_res[[grid_col]][idx_in]
  # Check which bound crosses 0
  if (df_res$ub[idx_in - 1L] < 0) {
    y0 <- df_res$ub[idx_in - 1L]
    y1 <- df_res$ub[idx_in]
  } else {
    y0 <- df_res$lb[idx_in - 1L]
    y1 <- df_res$lb[idx_in]
  }
  if (abs(y1 - y0) < 1e-12) return(x0)
  x0 + (0 - y0) * (x1 - x0) / (y1 - y0)
}

run_honest_on_input <- function(spec_name, betahat, sigma, n_pre, n_post, l_vec,
                                mbar_grid = c(0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
                                m_grid = NULL) {
  # Keep the immediate pre-rollout window (up to 6 pre-periods) so the C-LF LP
  # union over pre-period pairs remains numerically stable and fast.
  if (n_pre > 6L) {
    keep_idx <- c((n_pre - 5L):n_pre, (n_pre + 1L):(n_pre + n_post))
    betahat <- betahat[keep_idx]
    sigma <- sigma[keep_idx, keep_idx, drop = FALSE]
    n_pre <- 6L
  }

  # Ensure sigma is symmetric positive-definite (tiny ridge if needed)
  sigma <- 0.5 * (sigma + t(sigma))
  eig <- eigen(sigma, symmetric = TRUE)$values
  if (min(eig) <= 1e-12) {
    sigma <- sigma + diag(abs(min(eig)) + 1e-8, nrow(sigma))
  }

  # Original CI for immediate post-rollout impact (k = 0) and full post average
  idx_k0 <- c(seq_len(n_pre), n_pre + 1L)
  orig_k0 <- constructOriginalCS(
    betahat = betahat[idx_k0], sigma = sigma[idx_k0, idx_k0, drop = FALSE],
    numPrePeriods = n_pre, numPostPeriods = 1L,
    l_vec = matrix(1, nrow = 1, ncol = 1)
  )
  orig_avg <- constructOriginalCS(
    betahat = betahat, sigma = sigma,
    numPrePeriods = n_pre, numPostPeriods = n_post,
    l_vec = l_vec
  )

  # Delta^RM(Mbar) on immediate post-rollout effect (k = 0, standard HonestDiD target)
  rm_res <- tryCatch({
    createSensitivityResults_relativeMagnitudes(
      betahat = betahat[idx_k0], sigma = sigma[idx_k0, idx_k0, drop = FALSE],
      numPrePeriods = n_pre, numPostPeriods = 1L,
      Mbarvec = mbar_grid, l_vec = matrix(1, nrow = 1, ncol = 1),
      bound = "deviation from parallel trends",
      method = "C-LF", gridPoints = 200
    )
  }, error = function(e) {
    message("Delta^RM error for ", spec_name, ": ", conditionMessage(e))
    NULL
  })

  if (is.null(m_grid)) {
    pre_sd <- max(sqrt(diag(sigma)[seq_len(n_pre)]), na.rm = TRUE)
    m_max <- max(0.05, round(2.5 * pre_sd, 3))
    m_grid <- seq(0, m_max, length.out = 7)
  }

  # Delta^SD(M) FLCI on the full post-rollout average effect
  sd_res <- tryCatch({
    createSensitivityResults(
      betahat = betahat, sigma = sigma,
      numPrePeriods = n_pre, numPostPeriods = n_post,
      Mvec = m_grid, l_vec = l_vec,
      method = "FLCI"
    )
  }, error = function(e) {
    message("Delta^SD error for ", spec_name, ": ", conditionMessage(e))
    NULL
  })

  list(
    orig = orig_avg,
    orig_k0 = orig_k0,
    rm = rm_res,
    sd = sd_res,
    mbar_breakdown = find_breakdown(rm_res, "Mbar"),
    m_breakdown = find_breakdown(sd_res, "M")
  )
}

# -----------------------------------------------------------------------------
# 1. Run HonestDiD on exported DiD-BCF joint pre+post event-study inputs
# -----------------------------------------------------------------------------
summary_rows <- list()
detail_rm <- list()
detail_sd <- list()

didbcf_inputs <- list.files(in_dir, pattern = "^honestdid_input_.*\\.csv$", full.names = TRUE)
for (f in didbcf_inputs) {
  spec_name <- sub("^honestdid_input_", "", sub("\\.csv$", "", basename(f)))
  cov_file <- file.path(in_dir, paste0("honestdid_cov_", spec_name, ".csv"))
  if (!file.exists(cov_file)) next

  tab <- read.csv(f)
  sigma <- as.matrix(read.csv(cov_file, check.names = FALSE))
  betahat <- as.numeric(tab$estimate)
  is_pre <- tab$period_type == "pre"
  n_pre <- sum(is_pre)
  n_post <- sum(!is_pre)
  l_vec <- as.numeric(tab$l_weight[!is_pre])
  l_vec <- l_vec / sum(l_vec)

  if (n_pre < 2 || n_post < 1) next

  outcome_is_enroll <- grepl("enrollment", spec_name)
  m_grid <- if (outcome_is_enroll) {
    c(0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05)
  } else {
    c(0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
  }

  res <- run_honest_on_input(
    spec_name, betahat, sigma, n_pre, n_post, l_vec,
    mbar_grid = c(0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
    m_grid = m_grid
  )

  post_est <- sum(l_vec * betahat[(n_pre + 1):(n_pre + n_post)])
  summary_rows[[length(summary_rows) + 1L]] <- data.frame(
    spec = spec_name,
    estimator = "DiD-BCF",
    n_pre = n_pre,
    n_post = n_post,
    post_avg_est = post_est,
    orig_lb = res$orig$lb,
    orig_ub = res$orig$ub,
    mbar_breakdown = res$mbar_breakdown,
    m_breakdown = res$m_breakdown,
    stringsAsFactors = FALSE
  )
  if (!is.null(res$rm)) {
    d <- as.data.frame(res$rm)
    d$spec <- spec_name
    d$estimator <- "DiD-BCF"
    detail_rm[[length(detail_rm) + 1L]] <- d
  }
  if (!is.null(res$sd)) {
    d <- as.data.frame(res$sd)
    d$spec <- spec_name
    d$estimator <- "DiD-BCF"
    detail_sd[[length(detail_sd) + 1L]] <- d
  }
}

# -----------------------------------------------------------------------------
# 2. Run HonestDiD on Callaway-Sant'Anna DR (universal base period, e = -1 ref)
# -----------------------------------------------------------------------------
raw <- readRDS(rds_path)
first_observed <- function(x) {
  x <- x[is.finite(x)]
  if (length(x)) x[[1L]] else NA_real_
}
ym_to_qindex <- function(ym) {
  yr <- floor(ym / 100)
  mo <- ym %% 100
  as.integer((yr - 2010L) * 4L + ceiling(mo / 3))
}

prep_cs <- function(raw, outcome, freq, exclude_la) {
  d <- if (exclude_la) raw[raw$county_code != 19, , drop = FALSE] else raw
  if (freq == "monthly") {
    d <- d[order(d$county_code, d$time_seq), , drop = FALSE]
    d$unit_id <- as.integer(factor(d$county_code))
    d$cohort <- ifelse(d$rollout_seq == 0, 0, d$rollout_seq)
    d$time <- as.integer(d$time_seq)
    d$medicaid_baseline <- ave(d$medicaid_eligible, d$unit_id, FUN = first_observed)
    d$Y <- if (outcome == "enrollment") log(d$enrollment) else d$redemption_per_family
  } else {
    d$q_seq <- ym_to_qindex(d$year_month)
    d$rollout_q <- ifelse(d$rollout == 0, 0L, ym_to_qindex(d$rollout))
    keys <- paste(d$county_code, d$q_seq, sep = "_")
    sp <- split(seq_len(nrow(d)), keys)
    qdf <- do.call(rbind, lapply(sp, function(idx) {
      sub <- d[idx, , drop = FALSE]
      data.frame(
        county_code = sub$county_code[1L],
        q_seq = sub$q_seq[1L],
        rollout_q = sub$rollout_q[1L],
        enrollment = mean(sub$enrollment, na.rm = TRUE),
        redemption_per_family = if (all(is.na(sub$redemption_per_family))) NA_real_ else mean(sub$redemption_per_family, na.rm = TRUE),
        medicaid_eligible = mean(sub$medicaid_eligible, na.rm = TRUE),
        sum_vendors = sub$sum_vendors[1L],
        terrain = sub$terrain[1L]
      )
    }))
    qdf <- qdf[order(qdf$county_code, qdf$q_seq), , drop = FALSE]
    qdf$unit_id <- as.integer(factor(qdf$county_code))
    qdf$time <- as.integer(qdf$q_seq)
    qdf$cohort <- as.numeric(qdf$rollout_q)
    qdf$medicaid_baseline <- ave(qdf$medicaid_eligible, qdf$unit_id, FUN = first_observed)
    qdf$Y <- if (outcome == "enrollment") log(qdf$enrollment) else qdf$redemption_per_family
    d <- qdf
  }
  d <- d[is.finite(d$Y), , drop = FALSE]
  d[complete.cases(d[, c("unit_id", "time", "cohort", "Y", "medicaid_baseline", "sum_vendors", "terrain")]), ]
}

cs_specs <- list(
  list(name = "enrollment_monthly_with_la", outcome = "enrollment", freq = "monthly", exclude_la = FALSE),
  list(name = "redemption_monthly_with_la", outcome = "redemption", freq = "monthly", exclude_la = FALSE),
  list(name = "enrollment_monthly_without_la", outcome = "enrollment", freq = "monthly", exclude_la = TRUE),
  list(name = "redemption_monthly_without_la", outcome = "redemption", freq = "monthly", exclude_la = TRUE),
  list(name = "enrollment_quarterly_with_la", outcome = "enrollment", freq = "quarterly", exclude_la = FALSE),
  list(name = "redemption_quarterly_with_la", outcome = "redemption", freq = "quarterly", exclude_la = FALSE)
)

for (sp in cs_specs) {
  d <- prep_cs(raw, sp$outcome, sp$freq, sp$exclude_la)
  min_e <- if (sp$freq == "monthly") -12L else -8L
  max_e <- if (sp$freq == "monthly") 7L else 2L
  set.seed(42)
  fit <- tryCatch({
    att_gt(
      yname = "Y", tname = "time", idname = "unit_id", gname = "cohort",
      xformla = ~ medicaid_baseline + sum_vendors + terrain,
      data = d, est_method = "dr", control_group = "nevertreated",
      base_period = "universal", bstrap = TRUE, cband = FALSE, biters = 500,
      clustervars = "unit_id", allow_unbalanced_panel = TRUE,
      print_details = FALSE, pl = FALSE
    )
  }, error = function(e) NULL)
  if (is.null(fit)) next
  dyn <- tryCatch(aggte(fit, type = "dynamic", min_e = min_e, max_e = max_e, na.rm = TRUE), error = function(e) NULL)
  if (is.null(dyn)) next

  inf <- as.matrix(dyn$inf.function$dynamic.inf.func.e)
  egt <- dyn$egt
  att <- dyn$att.egt
  # Drop reference period e = -1 (universal base period = 0) and any non-finite
  keep <- (egt != -1) & is.finite(att) & apply(inf, 2, function(z) all(is.finite(z)))
  egt <- egt[keep]
  att <- att[keep]
  inf <- inf[, keep, drop = FALSE]
  n_units <- nrow(inf)
  V <- crossprod(inf) / (n_units^2)
  n_pre <- sum(egt < 0)
  n_post <- sum(egt >= 0)
  if (n_pre < 2 || n_post < 1) next
  l_vec <- rep(1 / n_post, n_post)

  m_grid <- if (sp$outcome == "enrollment") {
    c(0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05)
  } else {
    c(0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
  }
  res <- run_honest_on_input(
    paste0("csdr_", sp$name), att, V, n_pre, n_post, l_vec,
    mbar_grid = c(0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0),
    m_grid = m_grid
  )
  post_est <- sum(l_vec * att[(n_pre + 1):(n_pre + n_post)])
  summary_rows[[length(summary_rows) + 1L]] <- data.frame(
    spec = sp$name,
    estimator = "CS-DR",
    n_pre = n_pre,
    n_post = n_post,
    post_avg_est = post_est,
    orig_lb = res$orig$lb,
    orig_ub = res$orig$ub,
    mbar_breakdown = res$mbar_breakdown,
    m_breakdown = res$m_breakdown,
    stringsAsFactors = FALSE
  )
  if (!is.null(res$rm)) {
    dd <- as.data.frame(res$rm)
    dd$spec <- sp$name
    dd$estimator <- "CS-DR"
    detail_rm[[length(detail_rm) + 1L]] <- dd
  }
  if (!is.null(res$sd)) {
    dd <- as.data.frame(res$sd)
    dd$spec <- sp$name
    dd$estimator <- "CS-DR"
    detail_sd[[length(detail_sd) + 1L]] <- dd
  }
}

if (length(summary_rows)) {
  write.csv(do.call(rbind, summary_rows), file.path(out_dir, "honestdid_summary.csv"), row.names = FALSE)
}
if (length(detail_rm)) {
  write.csv(do.call(rbind, detail_rm), file.path(out_dir, "honestdid_delta_rm.csv"), row.names = FALSE)
}
if (length(detail_sd)) {
  write.csv(do.call(rbind, detail_sd), file.path(out_dir, "honestdid_delta_sd.csv"), row.names = FALSE)
}
cat("Wrote HonestDiD outputs to", out_dir, "\n")
