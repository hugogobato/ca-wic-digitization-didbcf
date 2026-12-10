#!/usr/bin/env Rscript

# Applied staggered-rollout refit for dfp2 (Callaway-Sant'Anna DR & SynthDiD).
# Supports monthly, quarterly (2010Q1-2020Q1), and quarterly_complete
# (2010Q1-2019Q4, excluding mid-quarter partial-treatment cohorts) panels,
# plus optional exclusion of Los Angeles County (county_code == 19).

suppressPackageStartupMessages({
  library(did)
  library(synthdid)
})

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  pos <- match(flag, args)
  if (is.na(pos) || pos == length(args)) default else args[[pos + 1L]]
}
has_flag <- function(flag) {
  flag %in% args
}

rds_path <- get_arg("--rds", "dfp2.rds")
out_dir <- get_arg("--out-dir", "dfp2_benchmarks")
outcome <- get_arg("--outcome", "enrollment")
freq <- get_arg("--freq", "monthly")
exclude_la <- has_flag("--exclude-la")

if (!outcome %in% c("enrollment", "redemption")) {
  stop("--outcome must be enrollment or redemption")
}
if (!freq %in% c("monthly", "quarterly", "quarterly_complete")) {
  stop("--freq must be monthly, quarterly, or quarterly_complete")
}
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

raw <- readRDS(rds_path)
if (exclude_la) {
  raw <- raw[raw$county_code != 19, , drop = FALSE]
}

first_observed <- function(x) {
  x <- x[is.finite(x)]
  if (length(x)) x[[1L]] else NA_real_
}

ym_to_qindex <- function(ym) {
  yr <- floor(ym / 100)
  mo <- ym %% 100
  q <- ceiling(mo / 3)
  as.integer((yr - 2010L) * 4L + q)
}

prepare_monthly <- function(raw, outcome) {
  d <- raw[order(raw$county_code, raw$time_seq), , drop = FALSE]
  d$unit_id <- as.integer(factor(d$county_code))
  d$cohort <- ifelse(d$rollout_seq == 0, 0, d$rollout_seq)
  d$medicaid_baseline <- ave(
    d$medicaid_eligible, d$unit_id, FUN = first_observed
  )

  base_enrollment <- d[d$year_month == 201901,
                       c("unit_id", "enrollment"), drop = FALSE]
  base_enrollment <- base_enrollment[!duplicated(base_enrollment$unit_id), ]
  d$baseline_enrollment <- base_enrollment$enrollment[
    match(d$unit_id, base_enrollment$unit_id)
  ]

  if (outcome == "enrollment") {
    d$Y <- log(d$enrollment)
    d$baseline_weight <- d$baseline_enrollment
  } else {
    d$Y <- d$redemption_per_family
    d$baseline_weight <- d$baseline_redemption
  }

  d <- d[is.finite(d$Y), , drop = FALSE]
  d <- d[complete.cases(d[, c("unit_id", "time_seq", "cohort", "Y",
                              "medicaid_baseline", "sum_vendors", "terrain")]), ]
  d$time <- as.integer(d$time_seq)
  d
}

prepare_quarterly <- function(raw, outcome, complete_only = FALSE) {
  d <- raw[order(raw$county_code, raw$time_seq), , drop = FALSE]
  d$q_seq <- ym_to_qindex(d$year_month)
  d$rollout_q <- ifelse(d$rollout == 0, 0L, ym_to_qindex(d$rollout))

  if (complete_only) {
    # Restrict to 40 complete 3-month quarters (2010Q1-2019Q4, q_seq <= 40).
    # Drop counties whose rollout began mid-2019Q4 (201911, 201912) so every
    # treated county is fully treated across all 3 months of its rollout quarter
    # and every control county is untreated across all 3 months through 2019Q4.
    d <- d[d$q_seq <= 40L, , drop = FALSE]
    d <- d[!d$rollout %in% c(201911, 201912), , drop = FALSE]
    # 202002 wave has not yet rolled out by 2019Q4 -> never-treated in window
    d$rollout_q <- ifelse(d$rollout >= 202001, 0L, d$rollout_q)
  }

  # Aggregate county-quarter panel
  keys <- paste(d$county_code, d$q_seq, sep = "_")
  sp <- split(seq_len(nrow(d)), keys)
  rows <- lapply(sp, function(idx) {
    sub <- d[idx, , drop = FALSE]
    enr_val <- mean(sub$enrollment, na.rm = TRUE)
    red_val <- if (all(is.na(sub$redemption_per_family))) NA_real_ else mean(sub$redemption_per_family, na.rm = TRUE)
    med_val <- mean(sub$medicaid_eligible, na.rm = TRUE)
    data.frame(
      county_code = sub$county_code[1L],
      county = as.character(sub$county[1L]),
      q_seq = sub$q_seq[1L],
      rollout_q = sub$rollout_q[1L],
      enrollment = enr_val,
      redemption_per_family = red_val,
      medicaid_eligible = med_val,
      sum_vendors = sub$sum_vendors[1L],
      terrain = sub$terrain[1L],
      baseline_redemption_jan2019 = sub$baseline_redemption[1L],
      stringsAsFactors = FALSE
    )
  })
  qdf <- do.call(rbind, rows)
  qdf <- qdf[order(qdf$county_code, qdf$q_seq), , drop = FALSE]
  rownames(qdf) <- NULL

  qdf$unit_id <- as.integer(factor(qdf$county_code))
  qdf$time <- as.integer(qdf$q_seq)
  qdf$cohort <- as.numeric(qdf$rollout_q)
  qdf$medicaid_baseline <- ave(
    qdf$medicaid_eligible, qdf$unit_id, FUN = first_observed
  )

  # 2019Q1 is q_seq == 37
  base_q <- qdf[qdf$q_seq == 37L, c("unit_id", "enrollment", "redemption_per_family"), drop = FALSE]
  base_q <- base_q[!duplicated(base_q$unit_id), ]
  qdf$baseline_enrollment <- base_q$enrollment[match(qdf$unit_id, base_q$unit_id)]
  qdf$baseline_redemption <- base_q$redemption_per_family[match(qdf$unit_id, base_q$unit_id)]

  if (outcome == "enrollment") {
    qdf$Y <- log(qdf$enrollment)
    qdf$baseline_weight <- qdf$baseline_enrollment
  } else {
    qdf$Y <- qdf$redemption_per_family
    qdf$baseline_weight <- qdf$baseline_redemption
  }

  qdf <- qdf[is.finite(qdf$Y), , drop = FALSE]
  qdf <- qdf[complete.cases(qdf[, c("unit_id", "time", "cohort", "Y",
                                    "medicaid_baseline", "sum_vendors", "terrain")]), ]
  qdf
}

if (freq == "monthly") {
  panel <- prepare_monthly(raw, outcome)
  min_e <- -12L
  max_e <- 7L
} else if (freq == "quarterly") {
  panel <- prepare_quarterly(raw, outcome, complete_only = FALSE)
  min_e <- -8L
  max_e <- 2L
} else {
  panel <- prepare_quarterly(raw, outcome, complete_only = TRUE)
  min_e <- -8L
  max_e <- 1L
}

synth_panel <- as.data.frame(panel)
cat("Outcome:", outcome, "Freq:", freq, "Exclude LA:", exclude_la, "\n")
cat("Rows:", nrow(panel), "Units:", length(unique(panel$unit_id)),
    "Periods:", length(unique(panel$time)), "\n")

formula_x <- ~ medicaid_baseline + sum_vendors + terrain

new_summary_row <- function(method, estimand, estimate, se, event = NA_real_,
                            cohort = NA_real_) {
  data.frame(
    method = method,
    estimand = estimand,
    cohort = cohort,
    event_time = event,
    estimate = as.numeric(estimate),
    se = as.numeric(se),
    lower = as.numeric(estimate - 1.959964 * se),
    upper = as.numeric(estimate + 1.959964 * se),
    stringsAsFactors = FALSE
  )
}

# -----------------------------------------------------------------------------
# Callaway-Sant'Anna doubly robust estimator
# -----------------------------------------------------------------------------

set.seed(42)
did_data <- panel
did_fit <- att_gt(
  yname = "Y", tname = "time", idname = "unit_id", gname = "cohort",
  xformla = formula_x, data = did_data, est_method = "dr",
  control_group = "nevertreated", bstrap = TRUE, cband = TRUE,
  biters = 500, clustervars = "unit_id", allow_unbalanced_panel = TRUE,
  print_details = FALSE, pl = FALSE
)

did_simple <- aggte(did_fit, type = "simple", na.rm = TRUE)
did_dynamic <- aggte(
  did_fit, type = "dynamic", min_e = min_e, max_e = max_e, na.rm = TRUE
)
did_group <- aggte(did_fit, type = "group", na.rm = TRUE)

did_rows <- list(
  new_summary_row("did_dr", "ATT", did_simple$overall.att,
                  did_simple$overall.se),
  new_summary_row("did_dr", "dynamic", did_dynamic$att.egt,
                  did_dynamic$se.egt, did_dynamic$egt),
  new_summary_row("did_dr", "group", did_group$att.egt,
                  did_group$se.egt, cohort = did_group$egt)
)
did_summary <- do.call(rbind, did_rows)
write.csv(did_summary,
          file.path(out_dir, paste0("did_dr_", outcome, "_summary.csv")),
          row.names = FALSE)

did_cells <- data.frame(
  cohort = did_fit$group,
  time = did_fit$t,
  event_time = did_fit$t - did_fit$group,
  estimate = did_fit$att,
  se = did_fit$se
)
did_cells <- did_cells[did_cells$cohort > 0, , drop = FALSE]
write.csv(did_cells,
          file.path(out_dir, paste0("did_dr_", outcome, "_cells.csv")),
          row.names = FALSE)
saveRDS(did_fit, file.path(out_dir, paste0("did_dr_", outcome, "_fit.rds")))
saveRDS(did_dynamic, file.path(out_dir, paste0("did_dr_", outcome, "_dynamic.rds")))

png(file.path(out_dir, paste0("did_dr_", outcome, "_event_study.png")),
    width = 1100, height = 700, res = 130)
z <- did_summary[did_summary$estimand == "dynamic" &
                 is.finite(did_summary$event_time) &
                 is.finite(did_summary$estimate), ]
ylim <- range(c(z$lower, z$upper, 0), finite = TRUE)
ylab <- if (outcome == "enrollment") "Effect on log enrollment" else "Effect on redemption per family ($)"
xlab <- if (freq == "monthly") "Event time (months)" else "Event time (quarters)"
plot(z$event_time, z$estimate, type = "b", pch = 19, ylim = ylim,
     xlab = xlab, ylab = ylab,
     main = paste0("Callaway-Sant'Anna DR event study (", freq,
                   if (exclude_la) ", excl. LA" else "", ")"))
ok_ci <- is.finite(z$lower) & is.finite(z$upper)
if (any(ok_ci)) {
  arrows(z$event_time[ok_ci], z$lower[ok_ci], z$event_time[ok_ci], z$upper[ok_ci],
         angle = 90, code = 3, length = 0.04)
}
abline(h = 0, lty = 2)
dev.off()

# -----------------------------------------------------------------------------
# Synthetic DiD (cohort-specific against never-treated counties)
# -----------------------------------------------------------------------------

never_units <- unique(synth_panel$unit_id[synth_panel$cohort == 0])
cohorts <- sort(unique(synth_panel$cohort[synth_panel$cohort > 0]))
all_times <- sort(unique(synth_panel$time))
synth_rows <- list()

for (g in cohorts) {
  target_units <- unique(synth_panel$unit_id[synth_panel$cohort == g])
  ids <- c(never_units, target_units)
  d <- synth_panel[synth_panel$unit_id %in% ids, , drop = FALSE]
  complete_block <- nrow(d) == length(ids) * length(all_times) &&
    all(table(d$unit_id) == length(all_times)) && all(is.finite(d$Y))
  if (!complete_block) {
    synth_rows[[length(synth_rows) + 1L]] <- data.frame(
      method = "synthdid", cohort = g, n_treated = length(target_units),
      estimate = NA_real_, se = NA_real_, lower = NA_real_, upper = NA_real_,
      status = "skipped_unbalanced_panel"
    )
    next
  }

  nuisance <- lm(Y ~ medicaid_baseline + sum_vendors + terrain, data = d)
  d$res_Y <- residuals(nuisance)
  d$W <- as.integer(d$cohort == g & d$time >= g)
  d <- d[order(d$unit_id, d$time), ]
  block <- d[, c("unit_id", "time", "res_Y", "W")]

  fit <- tryCatch({
    setup <- panel.matrices(block, unit = "unit_id", time = "time",
                            outcome = "res_Y", treatment = "W")
    tau <- synthdid_estimate(setup$Y, setup$N0, setup$T0)
    se <- tryCatch(
      sqrt(vcov(tau, method = "jackknife")[1, 1]),
      error = function(e) NA_real_
    )
    est <- as.numeric(tau)
    data.frame(
      method = "synthdid", cohort = g, n_treated = length(target_units),
      estimate = est, se = se,
      lower = est - 1.959964 * se, upper = est + 1.959964 * se,
      status = "ok"
    )
  }, error = function(e) {
    data.frame(
      method = "synthdid", cohort = g, n_treated = length(target_units),
      estimate = NA_real_, se = NA_real_, lower = NA_real_, upper = NA_real_,
      status = paste0("error: ", conditionMessage(e))
    )
  })
  synth_rows[[length(synth_rows) + 1L]] <- fit
}

synth_by_cohort <- do.call(rbind, synth_rows)
synth_by_cohort$weight <- NA_real_
ok <- synth_by_cohort$status == "ok" &
  is.finite(synth_by_cohort$estimate) & is.finite(synth_by_cohort$se)
for (i in which(ok)) {
  g <- synth_by_cohort$cohort[i]
  units <- unique(synth_panel$unit_id[synth_panel$cohort == g])
  base <- synth_panel$baseline_weight[match(units, synth_panel$unit_id)]
  synth_by_cohort$weight[i] <- sum(base, na.rm = TRUE) * sum(all_times >= g)
}

write.csv(synth_by_cohort,
          file.path(out_dir, paste0("synthdid_", outcome, "_by_cohort.csv")),
          row.names = FALSE)

if (sum(ok) > 0) {
  w <- synth_by_cohort$weight[ok]
  est <- synth_by_cohort$estimate[ok]
  se <- synth_by_cohort$se[ok]
  w <- w / sum(w)
  aggregate_row <- data.frame(
    method = "synthdid_weighted_cohort_average",
    cohort = NA_real_, n_treated = NA_integer_,
    estimate = sum(w * est),
    se = sqrt(sum((w * se)^2)),
    lower = sum(w * est) - 1.959964 * sqrt(sum((w * se)^2)),
    upper = sum(w * est) + 1.959964 * sqrt(sum((w * se)^2)),
    status = "descriptive; cohort SEs treated as independent"
  )
  write.csv(aggregate_row,
            file.path(out_dir, paste0("synthdid_", outcome, "_aggregate.csv")),
            row.names = FALSE)
}

png(file.path(out_dir, paste0("synthdid_", outcome, "_by_cohort.png")),
    width = 1100, height = 700, res = 130)
z <- synth_by_cohort[ok, ]
if (nrow(z)) {
  plot(z$cohort, z$estimate, pch = 19,
       ylim = range(c(z$lower, z$upper, 0)),
       xlab = "Rollout cohort", ylab = "Cohort-specific synthdid estimate",
       main = paste0("Synthetic DiD by rollout cohort (", freq,
                     if (exclude_la) ", excl. LA" else "", ")"))
  arrows(z$cohort, z$lower, z$cohort, z$upper,
         angle = 90, code = 3, length = 0.05)
  abline(h = 0, lty = 2)
} else {
  plot.new(); text(0.5, 0.5, "No cohort-specific synthdid fit succeeded")
}
dev.off()

cat("Wrote benchmark outputs to", out_dir, "\n")
