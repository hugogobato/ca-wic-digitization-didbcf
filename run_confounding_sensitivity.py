#!/usr/bin/env python3
"""Sensitivity Study 3 (Confounding Sensitivity Analysis) + Cross-Study Synthesis.

Computes:
  1. VanderWeele & Ding (2017) E-values:
     - Exact rate/ratio scale (IRR = exp(tau) for log enrollment; relative ratio
       1 + tau / baseline_mean for redemption per family)
     - Continuous-outcome SMD scale (d = tau / s_Y, RR_approx = exp(0.91*|d|))
       under within-county pre-treatment SD, TWFE residual SD, and pooled SD
     - Full posterior E-value distribution across DiD-BCF MCMC draws
     - Non-null policy-threshold E-values (-2% enrollment; -$1/family redemption)
     - Computed for all ATT specs, event-study horizons, and vendor CATEs
  2. Cinelli & Hazlett (2020) Omitted Variable Bias (OVB) Sensitivity Analysis:
     - Partial R^2, Robustness Values RV_{q=1} and RV_{q=1, alpha=0.05}
     - Formal benchmarking against observed time-varying county economic
       confounders (log Medicaid eligibles 2010-2020; unemployment & log SNAP
       households 2014-2020)
  3. Exports joint DiD-BCF (pre-trend lead + post-treatment event study) inputs
     for Rambachan & Roth (2023) HonestDiD (`run_honestdid.R`).
  4. Generates publication-ready comparison figures for all 3 sensitivity studies.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
SENS = HERE / "sensitivity_analyses"
CONF = SENS / "confounding"


# --------------------------------------------------------------------------- #
# Mathematical helpers
# --------------------------------------------------------------------------- #
def evalue_from_rr(rr: float | np.ndarray) -> float | np.ndarray:
    """VanderWeele & Ding (2017) E-value for a risk/rate ratio RR."""
    arr = np.asarray(rr, dtype=float)
    rr_star = np.where(arr >= 1.0, arr, np.where(arr > 0.0, 1.0 / arr, np.nan))
    out = np.where(rr_star <= 1.0, 1.0, rr_star + np.sqrt(np.maximum(0.0, rr_star * (rr_star - 1.0))))
    return float(out) if np.ndim(rr) == 0 else out


def evalue_ci_from_log_effect(est: float, lo: float, hi: float, null_val: float = 0.0) -> tuple[float, float]:
    """Point and CI-bound E-values on the exact IRR = exp(effect - null_val) scale."""
    d_pt = abs(est - null_val)
    ev_pt = evalue_from_rr(np.exp(d_pt))
    # Does CI cross null_val?
    if lo <= null_val <= hi:
        return ev_pt, 1.0
    d_ci = min(abs(lo - null_val), abs(hi - null_val))
    return ev_pt, evalue_from_rr(np.exp(d_ci))


def evalue_smd(est: float, lo: float, hi: float, sd_y: float, null_val: float = 0.0) -> tuple[float, float, float]:
    """VanderWeele & Ding (2017) continuous-outcome SMD E-value (Chinn 2000 approx)."""
    d_pt = abs(est - null_val) / sd_y
    ev_pt = evalue_from_rr(np.exp(0.91 * d_pt))
    if lo <= null_val <= hi:
        return d_pt, ev_pt, 1.0
    d_ci = min(abs(lo - null_val), abs(hi - null_val)) / sd_y
    return d_pt, ev_pt, evalue_from_rr(np.exp(0.91 * d_ci))


def evalue_ratio_linear(est: float, lo: float, hi: float, base_mean: float, null_val: float = 0.0) -> tuple[float, float, float]:
    """Relative-ratio E-value for a level-scale outcome using baseline mean."""
    rr_pt = (base_mean + est) / (base_mean + null_val)
    ev_pt = evalue_from_rr(rr_pt)
    if lo <= null_val <= hi:
        return rr_pt, ev_pt, 1.0
    if est < null_val:
        rr_ci = (base_mean + hi) / (base_mean + null_val)
    else:
        rr_ci = (base_mean + lo) / (base_mean + null_val)
    return rr_pt, ev_pt, evalue_from_rr(rr_ci)


def cinelli_hazlett_rv(t_stat: float, df: float, q: float = 1.0, alpha: float = 0.05) -> dict:
    """Exact Cinelli & Hazlett (2020, JRSS-B) partial R^2 and Robustness Values."""
    t_abs = abs(float(t_stat))
    df = float(df)
    r2_yd = (t_abs ** 2) / (t_abs ** 2 + df)
    f = t_abs / np.sqrt(df)
    f_q = q * f
    rv_q = 0.5 * (np.sqrt(f_q ** 4 + 4.0 * f_q ** 2) - f_q ** 2)

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=max(df - 1.0, 1.0)))
    f_crit = t_crit / np.sqrt(max(df - 1.0, 1.0))
    f_qa = max(0.0, f_q - f_crit)
    rv_qa = 0.5 * (np.sqrt(f_qa ** 4 + 4.0 * f_qa ** 2) - f_qa ** 2) if f_qa > 0 else 0.0
    return {
        "t_stat": float(t_stat),
        "df": df,
        "partial_r2_yd": float(r2_yd),
        "rv_q1": float(rv_q),
        "rv_q1_alpha05": float(rv_qa),
    }


def read_rds(path: Path) -> pd.DataFrame:
    with tempfile.TemporaryDirectory(prefix="conf_dfp2_") as tmp:
        out_csv = Path(tmp) / "dfp2.csv"
        expr = (
            "a <- commandArgs(trailingOnly=TRUE); "
            "a <- a[a != '--args']; "
            "write.csv(readRDS(a[1]), a[2], row.names=FALSE)"
        )
        subprocess.run(
            ["Rscript", "-e", expr, "--args", str(path), str(out_csv)],
            check=True,
        )
        return pd.read_csv(out_csv)


def compute_outcome_scales(raw: pd.DataFrame) -> dict:
    """Compute pre-treatment SDs (total, within-county, TWFE residual) & baseline means."""
    scales = {}
    for exclude_la in (False, True):
        df = raw.loc[raw["county_code"] != 19].copy() if exclude_la else raw.copy()
        la_tag = "without_la" if exclude_la else "with_la"
        pre = df[(df["rollout_seq"] == 0) | (df["time_seq"] < df["rollout_seq"])].copy()

        # Enrollment (log)
        pre_e = pre[pre["enrollment"].notna() & (pre["enrollment"] > 0)].copy()
        pre_e["Y"] = np.log(pre_e["enrollment"].astype(float))
        sd_tot_e = float(pre_e["Y"].std(ddof=1))
        within_e = pre_e["Y"] - pre_e.groupby("county_code")["Y"].transform("mean")
        sd_within_e = float(within_e.std(ddof=1))
        # TWFE residual SD via demeaning (balanced/unbalanced OLS with unit + time FE)
        X_fe = pd.get_dummies(pre_e[["county_code", "time_seq"]].astype(str), drop_first=True, dtype=float)
        X_fe["const"] = 1.0
        beta_e, *_ = np.linalg.lstsq(X_fe.to_numpy(), pre_e["Y"].to_numpy(), rcond=None)
        resid_e = pre_e["Y"].to_numpy() - X_fe.to_numpy() @ beta_e
        dof_e = max(len(pre_e) - X_fe.shape[1], 1)
        sd_resid_e = float(np.sqrt(np.sum(resid_e ** 2) / dof_e))

        base_e_treated = float(
            df.loc[(df["year_month"] == 201901) & (df["rollout_seq"] != 0), "enrollment"].mean()
        )
        scales[("enrollment", la_tag)] = {
            "sd_total": sd_tot_e,
            "sd_within": sd_within_e,
            "sd_twfe_resid": sd_resid_e,
            "treated_baseline_mean": base_e_treated,
            "n_counties": int(df["county_code"].nunique()),
        }

        # Redemption per family ($)
        pre_r = pre[pre["redemption_per_family"].notna() & (pre["redemption_per_family"] > 0)].copy()
        pre_r["Y"] = pre_r["redemption_per_family"].astype(float)
        sd_tot_r = float(pre_r["Y"].std(ddof=1))
        within_r = pre_r["Y"] - pre_r.groupby("county_code")["Y"].transform("mean")
        sd_within_r = float(within_r.std(ddof=1))
        X_fr = pd.get_dummies(pre_r[["county_code", "time_seq"]].astype(str), drop_first=True, dtype=float)
        X_fr["const"] = 1.0
        beta_r, *_ = np.linalg.lstsq(X_fr.to_numpy(), pre_r["Y"].to_numpy(), rcond=None)
        resid_r = pre_r["Y"].to_numpy() - X_fr.to_numpy() @ beta_r
        dof_r = max(len(pre_r) - X_fr.shape[1], 1)
        sd_resid_r = float(np.sqrt(np.sum(resid_r ** 2) / dof_r))

        base_r_treated = float(
            df.loc[
                (df["year_month"] == 201901) & (df["rollout_seq"] != 0),
                "redemption_per_family",
            ].mean()
        )
        scales[("redemption", la_tag)] = {
            "sd_total": sd_tot_r,
            "sd_within": sd_within_r,
            "sd_twfe_resid": sd_resid_r,
            "treated_baseline_mean": base_r_treated,
            "n_counties": int(pre_r["county_code"].nunique()),
        }
    return scales


# --------------------------------------------------------------------------- #
# 1. E-values across specs, estimators, event-study horizons, and CATEs
# --------------------------------------------------------------------------- #
def collect_evalues(scales: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    att_rows = []
    es_rows = []
    cate_rows = []

    didbcf_specs = [
        ("Monthly (with LA)", "monthly", "with_la", "enrollment", "DiD-BCF (rfx=unit)", HERE / "route3_dfp2_enrollment_rfx"),
        ("Monthly (with LA)", "monthly", "with_la", "enrollment", "DiD-BCF (rfx=none)", HERE / "route3_dfp2_enrollment_full"),
        ("Monthly (with LA)", "monthly", "with_la", "redemption", "DiD-BCF (rfx=unit)", HERE / "route3_dfp2_redemption_rfx"),
        ("Monthly (with LA)", "monthly", "with_la", "redemption", "DiD-BCF (rfx=none)", HERE / "route3_dfp2_redemption_full"),
        ("Monthly (without LA)", "monthly", "without_la", "enrollment", "DiD-BCF (rfx=unit)", SENS / "without_la/didbcf_enrollment_rfx"),
        ("Monthly (without LA)", "monthly", "without_la", "enrollment", "DiD-BCF (rfx=none)", SENS / "without_la/didbcf_enrollment_full"),
        ("Monthly (without LA)", "monthly", "without_la", "redemption", "DiD-BCF (rfx=unit)", SENS / "without_la/didbcf_redemption_rfx"),
        ("Monthly (without LA)", "monthly", "without_la", "redemption", "DiD-BCF (rfx=none)", SENS / "without_la/didbcf_redemption_full"),
        ("Quarterly (2010Q1-2020Q1)", "quarterly", "with_la", "enrollment", "DiD-BCF (rfx=unit)", SENS / "quarterly/didbcf_enrollment_rfx"),
        ("Quarterly (2010Q1-2020Q1)", "quarterly", "with_la", "enrollment", "DiD-BCF (rfx=none)", SENS / "quarterly/didbcf_enrollment_full"),
        ("Quarterly (2010Q1-2020Q1)", "quarterly", "with_la", "redemption", "DiD-BCF (rfx=unit)", SENS / "quarterly/didbcf_redemption_rfx"),
        ("Quarterly (2010Q1-2020Q1)", "quarterly", "with_la", "redemption", "DiD-BCF (rfx=none)", SENS / "quarterly/didbcf_redemption_full"),
        ("Quarterly Complete (2010Q1-2019Q4)", "quarterly_complete", "with_la", "enrollment", "DiD-BCF (rfx=unit)", SENS / "quarterly/didbcf_complete_enrollment_rfx"),
        ("Quarterly Complete (2010Q1-2019Q4)", "quarterly_complete", "with_la", "redemption", "DiD-BCF (rfx=unit)", SENS / "quarterly/didbcf_complete_redemption_rfx"),
        ("Quarterly (without LA)", "quarterly", "without_la", "enrollment", "DiD-BCF (rfx=unit)", SENS / "quarterly/didbcf_nola_enrollment_rfx"),
        ("Quarterly (without LA)", "quarterly", "without_la", "redemption", "DiD-BCF (rfx=unit)", SENS / "quarterly/didbcf_nola_redemption_rfx"),
    ]

    def add_att_row(spec_label, freq, la_tag, outcome, estimator, weighting, est, se, lo, hi, draws=None):
        sc = scales[(outcome, la_tag)]
        row = {
            "spec": spec_label,
            "freq": freq,
            "la_sample": la_tag,
            "outcome": outcome,
            "estimator": estimator,
            "weighting": weighting,
            "estimate": float(est),
            "se_or_sd": float(se),
            "ci_low": float(lo),
            "ci_high": float(hi),
        }
        if outcome == "enrollment":
            ev_pt, ev_ci = evalue_ci_from_log_effect(est, lo, hi, null_val=0.0)
            ev_pt_2pct, ev_ci_2pct = evalue_ci_from_log_effect(est, lo, hi, null_val=np.log(0.98))
            row.update({
                "rr_point": float(np.exp(est)),
                "evalue_ratio_point": ev_pt,
                "evalue_ratio_ci": ev_ci,
                "evalue_nonnull_point": ev_pt_2pct,
                "evalue_nonnull_ci": ev_ci_2pct,
                "nonnull_threshold": "-2% enrollment",
            })
            if draws is not None:
                ev_draws = evalue_from_rr(np.exp(np.abs(draws)))
                row.update({
                    "evalue_post_mean": float(np.mean(ev_draws)),
                    "evalue_post_median": float(np.median(ev_draws)),
                    "evalue_post_q025": float(np.quantile(ev_draws, 0.025)),
                    "evalue_post_q975": float(np.quantile(ev_draws, 0.975)),
                    "prob_evalue_gt_1_25": float(np.mean(ev_draws > 1.25)),
                    "prob_evalue_gt_1_50": float(np.mean(ev_draws > 1.50)),
                })
        else:
            rr_pt, ev_pt, ev_ci = evalue_ratio_linear(est, lo, hi, sc["treated_baseline_mean"], null_val=0.0)
            _, ev_pt_1d, ev_ci_1d = evalue_ratio_linear(est, lo, hi, sc["treated_baseline_mean"], null_val=-1.0)
            row.update({
                "rr_point": rr_pt,
                "evalue_ratio_point": ev_pt,
                "evalue_ratio_ci": ev_ci,
                "evalue_nonnull_point": ev_pt_1d,
                "evalue_nonnull_ci": ev_ci_1d,
                "nonnull_threshold": "-$1/family",
            })
            if draws is not None:
                # Posterior distribution of within-county SMD E-value for redemption
                d_draws = np.abs(draws) / sc["sd_within"]
                ev_draws = evalue_from_rr(np.exp(0.91 * d_draws))
                row.update({
                    "evalue_post_mean": float(np.mean(ev_draws)),
                    "evalue_post_median": float(np.median(ev_draws)),
                    "evalue_post_q025": float(np.quantile(ev_draws, 0.025)),
                    "evalue_post_q975": float(np.quantile(ev_draws, 0.975)),
                    "prob_evalue_gt_1_25": float(np.mean(ev_draws > 1.25)),
                    "prob_evalue_gt_1_50": float(np.mean(ev_draws > 1.50)),
                })

        for sd_name, sd_val in (
            ("within", sc["sd_within"]),
            ("twfe_resid", sc["sd_twfe_resid"]),
            ("total", sc["sd_total"]),
        ):
            d_pt, ev_s_pt, ev_s_ci = evalue_smd(est, lo, hi, sd_val, null_val=0.0)
            row[f"smd_{sd_name}"] = d_pt
            row[f"evalue_smd_{sd_name}_point"] = ev_s_pt
            row[f"evalue_smd_{sd_name}_ci"] = ev_s_ci

        # Non-null SMD E-value on within-county scale
        nn_val = np.log(0.98) if outcome == "enrollment" else -1.0
        _, ev_nn_smd_pt, ev_nn_smd_ci = evalue_smd(est, lo, hi, sc["sd_within"], null_val=nn_val)
        row["evalue_smd_within_nonnull_point"] = ev_nn_smd_pt
        row["evalue_smd_within_nonnull_ci"] = ev_nn_smd_ci
        att_rows.append(row)

    for spec_label, freq, la_tag, outcome, est_label, folder in didbcf_specs:
        est_file = folder / "route3_dfp2_estimands.csv"
        if not est_file.exists():
            continue
        df_est = pd.read_csv(est_file)
        npz_file = folder / "route3_dfp2_posterior_draws.npz"
        npz = np.load(npz_file) if npz_file.exists() else {}

        for mname, wlabel in (("plain", "baseline_weighted"), ("plain_unweighted", "unweighted")):
            sub = df_est[(df_est["method"] == mname) & (df_est["estimand_type"] == "ATT")]
            if sub.empty:
                continue
            r = sub.iloc[0]
            draws = npz[f"{mname}_ATT"] if f"{mname}_ATT" in npz else None
            add_att_row(
                spec_label, freq, la_tag, outcome, est_label, wlabel,
                r["post_mean"], r["sd"], r["q025"], r["q975"], draws=draws,
            )

        # Event-study E-values (primary rfx=unit weighted)
        if est_label == "DiD-BCF (rfx=unit)":
            sc = scales[(outcome, la_tag)]
            es_sub = df_est[(df_est["method"] == "plain") & (df_est["estimand_type"] == "ES")].sort_values("k")
            for _, r in es_sub.iterrows():
                ev_r_pt, ev_r_ci = (
                    evalue_ci_from_log_effect(r["post_mean"], r["q025"], r["q975"])
                    if outcome == "enrollment"
                    else evalue_ratio_linear(r["post_mean"], r["q025"], r["q975"], sc["treated_baseline_mean"])[1:]
                )
                d_w, ev_w_pt, ev_w_ci = evalue_smd(r["post_mean"], r["q025"], r["q975"], sc["sd_within"])
                es_rows.append({
                    "spec": spec_label,
                    "freq": freq,
                    "la_sample": la_tag,
                    "outcome": outcome,
                    "k": int(r["k"]),
                    "post_mean": float(r["post_mean"]),
                    "q025": float(r["q025"]),
                    "q975": float(r["q975"]),
                    "evalue_ratio_point": ev_r_pt,
                    "evalue_ratio_ci": ev_r_ci,
                    "smd_within": d_w,
                    "evalue_smd_within_point": ev_w_pt,
                    "evalue_smd_within_ci": ev_w_ci,
                })

            # Vendor CATE E-values
            vfile = folder / "route3_dfp2_cate_by_vendor.csv"
            if vfile.exists():
                vdf = pd.read_csv(vfile)
                for _, r in vdf.iterrows():
                    ev_r_pt, ev_r_ci = (
                        evalue_ci_from_log_effect(r["post_mean"], r["q025"], r["q975"])
                        if outcome == "enrollment"
                        else evalue_ratio_linear(r["post_mean"], r["q025"], r["q975"], sc["treated_baseline_mean"])[1:]
                    )
                    d_w, ev_w_pt, ev_w_ci = evalue_smd(r["post_mean"], r["q025"], r["q975"], sc["sd_within"])
                    cate_rows.append({
                        "spec": spec_label,
                        "freq": freq,
                        "la_sample": la_tag,
                        "outcome": outcome,
                        "vendor_group": r["group"],
                        "n_units": int(r["n_units"]),
                        "post_mean": float(r["post_mean"]),
                        "q025": float(r["q025"]),
                        "q975": float(r["q975"]),
                        "evalue_ratio_point": ev_r_pt,
                        "evalue_ratio_ci": ev_r_ci,
                        "smd_within": d_w,
                        "evalue_smd_within_point": ev_w_pt,
                        "evalue_smd_within_ci": ev_w_ci,
                    })

    # Also add CS-DR and SynthDiD benchmarks
    bench_specs = [
        ("Monthly (with LA)", "monthly", "with_la", "enrollment", HERE / "dfp2_benchmarks_enrollment"),
        ("Monthly (with LA)", "monthly", "with_la", "redemption", HERE / "dfp2_benchmarks_redemption"),
        ("Monthly (without LA)", "monthly", "without_la", "enrollment", SENS / "without_la/benchmarks_enrollment"),
        ("Monthly (without LA)", "monthly", "without_la", "redemption", SENS / "without_la/benchmarks_redemption"),
        ("Quarterly (2010Q1-2020Q1)", "quarterly", "with_la", "enrollment", SENS / "quarterly/benchmarks_enrollment"),
        ("Quarterly (2010Q1-2020Q1)", "quarterly", "with_la", "redemption", SENS / "quarterly/benchmarks_redemption"),
        ("Quarterly Complete (2010Q1-2019Q4)", "quarterly_complete", "with_la", "enrollment", SENS / "quarterly/benchmarks_complete_enrollment"),
        ("Quarterly Complete (2010Q1-2019Q4)", "quarterly_complete", "with_la", "redemption", SENS / "quarterly/benchmarks_complete_redemption"),
        ("Quarterly (without LA)", "quarterly", "without_la", "enrollment", SENS / "quarterly/benchmarks_nola_enrollment"),
        ("Quarterly (without LA)", "quarterly", "without_la", "redemption", SENS / "quarterly/benchmarks_nola_redemption"),
    ]
    for spec_label, freq, la_tag, outcome, bdir in bench_specs:
        cs_file = bdir / f"did_dr_{outcome}_summary.csv"
        if cs_file.exists():
            cs = pd.read_csv(cs_file)
            att = cs[cs["estimand"] == "ATT"]
            if not att.empty:
                r = att.iloc[0]
                add_att_row(
                    spec_label, freq, la_tag, outcome, "Callaway-Sant'Anna DR", "simple_att",
                    r["estimate"], r["se"], r["lower"], r["upper"],
                )
        sd_file = bdir / f"synthdid_{outcome}_aggregate.csv"
        if sd_file.exists():
            sd = pd.read_csv(sd_file)
            if not sd.empty:
                r = sd.iloc[0]
                add_att_row(
                    spec_label, freq, la_tag, outcome, "Synthetic DiD aggregate", "cohort_weighted",
                    r["estimate"], r["se"], r["lower"], r["upper"],
                )

    return pd.DataFrame(att_rows), pd.DataFrame(es_rows), pd.DataFrame(cate_rows)


# --------------------------------------------------------------------------- #
# 2. Cinelli & Hazlett (2020) OVB Sensitivity Analysis & Confounder Benchmarking
# --------------------------------------------------------------------------- #
def run_ovb_analysis(raw: pd.DataFrame, evalues_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Cinelli-Hazlett OVB robustness values + observed confounder benchmarks."""
    # First, compute OVB RVs for DiD-BCF primary and sensitivity ATTs using conservative cluster df = N_counties - 1
    ovb_rows = []
    for _, r in evalues_df[
        (evalues_df["estimator"] == "DiD-BCF (rfx=unit)")
        & (evalues_df["weighting"] == "baseline_weighted")
    ].iterrows():
        n_c = 56 if r["outcome"] == "enrollment" else 55
        if r["la_sample"] == "without_la":
            n_c -= 1
        if r["freq"] == "quarterly_complete":
            n_c -= 3
        df_cluster = n_c - 1
        t_val = r["estimate"] / r["se_or_sd"]
        ch = cinelli_hazlett_rv(t_val, df=df_cluster, q=1.0, alpha=0.05)
        ovb_rows.append({
            "spec": r["spec"],
            "outcome": r["outcome"],
            "estimator": "DiD-BCF (rfx=unit)",
            "estimate": r["estimate"],
            "se": r["se_or_sd"],
            **ch,
        })

    # Second, run county-clustered TWFE OVB benchmarking via R fixest (exact partial R^2 of observed time-varying confounders)
    bench_script = r'''
    suppressPackageStartupMessages(library(fixest))
    args <- commandArgs(trailingOnly = TRUE)
    raw <- readRDS(args[1])
    out_ovb <- args[2]
    out_bench <- args[3]

    ovb_list <- list()
    bench_list <- list()

    partial_r2_t <- function(tval, df) (tval^2) / (tval^2 + df)

    for (outcome in c("enrollment", "redemption")) {
      for (excl_la in c(FALSE, TRUE)) {
        d <- if (excl_la) raw[raw$county_code != 19, , drop = FALSE] else raw
        d$D <- as.numeric(d$rollout_seq > 0 & d$time_seq >= d$rollout_seq)
        d$Y <- if (outcome == "enrollment") log(d$enrollment) else d$redemption_per_family
        base_enr <- d[d$year_month == 201901, c("county_code", "enrollment")]
        base_enr <- base_enr[!duplicated(base_enr$county_code), ]
        d$w <- if (outcome == "enrollment") {
          base_enr$enrollment[match(d$county_code, base_enr$county_code)]
        } else {
          d$baseline_redemption
        }
        d$log_medicaid <- log(pmax(d$medicaid_eligible, 1))
        d <- d[is.finite(d$Y) & is.finite(d$w) & d$w > 0 & is.finite(d$log_medicaid), ]
        n_c <- length(unique(d$county_code))
        df_c <- n_c - 1

        # Full 2010-2020 TWFE with time-varying log_medicaid
        fit_y <- feols(Y ~ D + log_medicaid | county_code + time_seq, data = d, weights = ~w, cluster = ~county_code)
        fit_d <- feols(D ~ log_medicaid | county_code + time_seq, data = d, weights = ~w, cluster = ~county_code)
        ct_y <- coeftable(fit_y)
        ct_d <- coeftable(fit_d)

        t_D <- ct_y["D", "t value"]
        est_D <- ct_y["D", "Estimate"]
        se_D <- ct_y["D", "Std. Error"]

        ovb_list[[length(ovb_list) + 1L]] <- data.frame(
          spec = if (excl_la) "Monthly TWFE (without LA, 2010-2020)" else "Monthly TWFE (with LA, 2010-2020)",
          outcome = outcome,
          estimator = "Weighted TWFE (+Medicaid)",
          estimate = est_D,
          se = se_D,
          t_stat = t_D,
          df = df_c,
          partial_r2_yd = partial_r2_t(t_D, df_c),
          stringsAsFactors = FALSE
        )

        # Partial R^2 of observed time-varying log_medicaid (within county+time FE, exact Frisch-Waugh)
        r2_y_med <- partial_r2_t(ct_y["log_medicaid", "t value"], df_c)
        r2_d_med <- partial_r2_t(ct_d["log_medicaid", "t value"], df_c)
        bench_list[[length(bench_list) + 1L]] <- data.frame(
          la_sample = if (excl_la) "without_la" else "with_la",
          outcome = outcome,
          window = "2010-2020",
          confounder = "Time-varying log(Medicaid eligibles)",
          r2_dz_x = r2_d_med,
          r2_yz_dx = r2_y_med,
          stringsAsFactors = FALSE
        )

        # 2014-2020 subpanel with unemployment and log(CalFresh/SNAP households)
        d14 <- d[is.finite(d$unemployment) & is.finite(d$snaphh) & d$snaphh > 0, ]
        d14$log_snap <- log(d14$snaphh)
        fit_y14 <- feols(Y ~ D + log_medicaid + unemployment + log_snap | county_code + time_seq, data = d14, weights = ~w, cluster = ~county_code)
        fit_d14 <- feols(D ~ log_medicaid + unemployment + log_snap | county_code + time_seq, data = d14, weights = ~w, cluster = ~county_code)
        ct_y14 <- coeftable(fit_y14)
        ct_d14 <- coeftable(fit_d14)
        for (nm in list(
          c("unemployment", "Time-varying county unemployment rate"),
          c("log_snap", "Time-varying log(CalFresh/SNAP households)"),
          c("log_medicaid", "Time-varying log(Medicaid eligibles) [2014-2020]")
        )) {
          col <- nm[1]; lab <- nm[2]
          bench_list[[length(bench_list) + 1L]] <- data.frame(
            la_sample = if (excl_la) "without_la" else "with_la",
            outcome = outcome,
            window = "2014-2020",
            confounder = lab,
            r2_dz_x = partial_r2_t(ct_d14[col, "t value"], df_c),
            r2_yz_dx = partial_r2_t(ct_y14[col, "t value"], df_c),
            stringsAsFactors = FALSE
          )
        }
      }
    }
    write.csv(do.call(rbind, ovb_list), out_ovb, row.names = FALSE)
    write.csv(do.call(rbind, bench_list), out_bench, row.names = FALSE)
    '''
    with tempfile.TemporaryDirectory(prefix="ovb_r_") as tmp:
        rfile = Path(tmp) / "ovb.R"
        out_ovb_r = Path(tmp) / "ovb_twfe.csv"
        out_bench_r = Path(tmp) / "ovb_bench.csv"
        rfile.write_text(bench_script)
        subprocess.run(
            ["Rscript", str(rfile), str(HERE / "dfp2.rds"), str(out_ovb_r), str(out_bench_r)],
            check=True,
        )
        twfe_df = pd.read_csv(out_ovb_r)
        bench_df = pd.read_csv(out_bench_r)

    for _, r in twfe_df.iterrows():
        ch = cinelli_hazlett_rv(r["t_stat"], df=r["df"], q=1.0, alpha=0.05)
        ovb_rows.append({
            "spec": r["spec"],
            "outcome": r["outcome"],
            "estimator": r["estimator"],
            "estimate": float(r["estimate"]),
            "se": float(r["se"]),
            **ch,
        })

    # Add 1x, 2x, 3x benchmark bounds (Cinelli & Hazlett eq. 20-22) relative to DiD-BCF primary
    bench_out = []
    for _, b in bench_df.iterrows():
        r2_d = min(float(b["r2_dz_x"]), 0.99)
        r2_y = min(float(b["r2_yz_dx"]), 0.99)
        # Match DiD-BCF primary estimate
        la_spec = "Monthly (with LA)" if b["la_sample"] == "with_la" else "Monthly (without LA)"
        sub = [
            x for x in ovb_rows
            if x["spec"] == la_spec and x["outcome"] == b["outcome"] and x["estimator"] == "DiD-BCF (rfx=unit)"
        ]
        if not sub:
            continue
        ref = sub[0]
        for mult in (1, 2, 3):
            r2_dz = min(0.99, mult * r2_d / max(1.0 - r2_d, 1e-6))
            r2_yz = min(0.99, mult * r2_y / max(1.0 - r2_y, 1e-6))
            bias = ref["se"] * np.sqrt(ref["df"]) * np.sqrt((r2_yz * r2_dz) / max(1.0 - r2_dz, 1e-6))
            adj_est = ref["estimate"] + np.sign(-ref["estimate"]) * bias
            adj_se = ref["se"] * np.sqrt(((1.0 - r2_yz) / max(1.0 - r2_dz, 1e-6)) * (ref["df"] / max(ref["df"] - 1.0, 1.0)))
            t_crit = float(stats.t.ppf(0.975, df=max(ref["df"] - 1.0, 1.0)))
            adj_lo = adj_est - t_crit * adj_se
            adj_hi = adj_est + t_crit * adj_se
            bench_out.append({
                "la_sample": b["la_sample"],
                "outcome": b["outcome"],
                "window": b["window"],
                "confounder": b["confounder"],
                "multiplier": mult,
                "obs_r2_dz": r2_d,
                "obs_r2_yz": r2_y,
                "bound_r2_dz": r2_dz,
                "bound_r2_yz": r2_yz,
                "unadjusted_est": ref["estimate"],
                "max_bias": float(bias),
                "adjusted_est": float(adj_est),
                "adjusted_ci_low": float(adj_lo),
                "adjusted_ci_high": float(adj_hi),
                "still_excludes_zero": bool((adj_lo > 0) or (adj_hi < 0)),
            })

    return pd.DataFrame(ovb_rows), pd.DataFrame(bench_out)


# --------------------------------------------------------------------------- #
# 3. Export joint DiD-BCF pre+post draws for HonestDiD (Rambachan & Roth 2023)
# --------------------------------------------------------------------------- #
def export_honestdid_inputs() -> None:
    pairs = [
        ("enrollment_monthly_with_la", CONF / "pretrend_enrollment_with_la", HERE / "route3_dfp2_enrollment_rfx", "w12"),
        ("redemption_monthly_with_la", CONF / "pretrend_redemption_with_la", HERE / "route3_dfp2_redemption_rfx", "w12"),
        ("enrollment_monthly_without_la", CONF / "pretrend_enrollment_without_la", SENS / "without_la/didbcf_enrollment_rfx", "w12"),
        ("redemption_monthly_without_la", CONF / "pretrend_redemption_without_la", SENS / "without_la/didbcf_redemption_rfx", "w12"),
        ("enrollment_quarterly_with_la", CONF / "pretrend_enrollment_quarterly", SENS / "quarterly/didbcf_enrollment_rfx", "w8"),
        ("redemption_quarterly_with_la", CONF / "pretrend_redemption_quarterly", SENS / "quarterly/didbcf_redemption_rfx", "w8"),
    ]
    for name, pre_dir, post_dir, wtag in pairs:
        pre_npz_p = pre_dir / "pretrend_draws.npz"
        post_npz_p = post_dir / "route3_dfp2_posterior_draws.npz"
        if not (pre_npz_p.exists() and post_npz_p.exists()):
            continue
        pre_npz = np.load(pre_npz_p)
        post_npz = np.load(post_npz_p)

        pre_key = f"pretrend_{wtag}_weighted"
        if f"{pre_key}_draws" not in pre_npz or "plain_ES_draws" not in post_npz:
            continue
        pre_ks = pre_npz[f"{pre_key}_ks"]
        pre_draws = pre_npz[f"{pre_key}_draws"]      # (n_pre, S_pre)
        post_ks = post_npz["plain_ES_k"]
        post_draws = post_npz["plain_ES_draws"]      # (n_post, S_post)

        pre_mean = pre_draws.mean(axis=1)
        post_mean = post_draws.mean(axis=1)
        cov_pre = np.cov(pre_draws)
        cov_post = np.cov(post_draws)
        if np.ndim(cov_pre) == 0:
            cov_pre = np.array([[float(cov_pre)]])
        if np.ndim(cov_post) == 0:
            cov_post = np.array([[float(cov_post)]])

        n_pre = len(pre_ks)
        n_post = len(post_ks)
        cov_full = np.zeros((n_pre + n_post, n_pre + n_post), dtype=float)
        cov_full[:n_pre, :n_pre] = cov_pre
        cov_full[n_pre:, n_pre:] = cov_post

        # Equal weight across post periods (matching HonestDiD post-average target)
        rows = []
        for k, m in zip(pre_ks, pre_mean):
            rows.append({"event_time": int(k), "period_type": "pre", "estimate": float(m), "l_weight": 0.0})
        for k, m in zip(post_ks, post_mean):
            rows.append({"event_time": int(k), "period_type": "post", "estimate": float(m), "l_weight": 1.0 / n_post})

        pd.DataFrame(rows).to_csv(CONF / f"honestdid_input_{name}.csv", index=False)
        cols = [f"k_{int(k)}" for k in list(pre_ks) + list(post_ks)]
        pd.DataFrame(cov_full, columns=cols).to_csv(CONF / f"honestdid_cov_{name}.csv", index=False)


# --------------------------------------------------------------------------- #
# 4. Publication-grade comparative figures across all 3 sensitivity studies
# --------------------------------------------------------------------------- #
def make_all_figures(evalues_df: pd.DataFrame, ovb_df: pd.DataFrame, bench_df: pd.DataFrame) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # --- Figure A: Sensitivity Study 1 (Timeframe per Quarter) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    spec_order = [
        ("Monthly (with LA)", "Monthly\n(2010M1-2020M2)"),
        ("Quarterly (2010Q1-2020Q1)", "Quarterly\n(2010Q1-2020Q1)"),
        ("Quarterly Complete (2010Q1-2019Q4)", "Quarterly complete\n(2010Q1-2019Q4)"),
        ("Quarterly (without LA)", "Quarterly\n(excl. LA County)"),
    ]
    est_styles = [
        ("DiD-BCF (rfx=unit)", "baseline_weighted", "#1f77b4", "o", -0.18),
        ("Callaway-Sant'Anna DR", "simple_att", "#ff7f0e", "s", 0.0),
        ("Synthetic DiD aggregate", "cohort_weighted", "#2ca02c", "^", 0.18),
    ]
    for ax, outcome, ylabel, title in [
        (axes[0], "enrollment", "ATT on log enrollment", "A. Enrollment (log scale)"),
        (axes[1], "redemption", "ATT on redemption per family ($)", "B. Redemption per family ($)"),
    ]:
        for est_name, wname, color, marker, offset in est_styles:
            xs, ys, lo_e, hi_e = [], [], [], []
            for idx, (sp_key, _) in enumerate(spec_order):
                sub = evalues_df[
                    (evalues_df["spec"] == sp_key)
                    & (evalues_df["outcome"] == outcome)
                    & (evalues_df["estimator"] == est_name)
                    & (evalues_df["weighting"] == wname)
                ]
                if not sub.empty:
                    r = sub.iloc[0]
                    xs.append(idx + offset)
                    ys.append(r["estimate"])
                    lo_e.append(r["estimate"] - r["ci_low"])
                    hi_e.append(r["ci_high"] - r["estimate"])
            if xs:
                ax.errorbar(xs, ys, yerr=[lo_e, hi_e], fmt=marker, color=color, capsize=3.5, markersize=6, label=est_name)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(spec_order)), [lab for _, lab in spec_order], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="lower left", fontsize=8.5)
    fig.suptitle("Sensitivity Study 1: Monthly vs. Quarterly Timeframe Aggregation", y=0.98)
    fig.tight_layout()
    fig.savefig(SENS / "fig_quarterly_comparison.png", dpi=200)
    plt.close(fig)

    # --- Figure B: Sensitivity Study 2 (With vs. Without LA County) ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    la_rows = [
        ("Monthly (with LA)", "DiD-BCF (rfx=unit)", "baseline_weighted", "DiD-BCF\nWeighted"),
        ("Monthly (with LA)", "DiD-BCF (rfx=unit)", "unweighted", "DiD-BCF\nUnweighted"),
        ("Monthly (with LA)", "DiD-BCF (rfx=none)", "baseline_weighted", "DiD-BCF\n(no rfx)"),
        ("Monthly (with LA)", "Callaway-Sant'Anna DR", "simple_att", "CS-DR"),
        ("Monthly (with LA)", "Synthetic DiD aggregate", "cohort_weighted", "SynthDiD"),
    ]
    for ax, outcome, ylabel, title in [
        (axes[0], "enrollment", "ATT on log enrollment", "A. Enrollment (log scale)"),
        (axes[1], "redemption", "ATT on redemption per family ($)", "B. Redemption per family ($)"),
    ]:
        for la_tag, sp_name, color, marker, offset in [
            ("With LA County", "Monthly (with LA)", "#1f77b4", "o", -0.14),
            ("Without LA County", "Monthly (without LA)", "#d62728", "D", 0.14),
        ]:
            xs, ys, lo_e, hi_e = [], [], [], []
            for idx, (_, est_name, wname, _) in enumerate(la_rows):
                sub = evalues_df[
                    (evalues_df["spec"] == sp_name)
                    & (evalues_df["outcome"] == outcome)
                    & (evalues_df["estimator"] == est_name)
                    & (evalues_df["weighting"] == wname)
                ]
                if not sub.empty:
                    r = sub.iloc[0]
                    xs.append(idx + offset)
                    ys.append(r["estimate"])
                    lo_e.append(r["estimate"] - r["ci_low"])
                    hi_e.append(r["ci_high"] - r["estimate"])
            ax.errorbar(xs, ys, yerr=[lo_e, hi_e], fmt=marker, color=color, capsize=3.5, markersize=6, label=la_tag)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        ax.set_xticks(range(len(la_rows)), [lab for _, _, _, lab in la_rows], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.suptitle("Sensitivity Study 2: With vs. Without Los Angeles County", y=0.98)
    fig.tight_layout()
    fig.savefig(SENS / "fig_la_sensitivity_comparison.png", dpi=200)
    plt.close(fig)

    # --- Figure C: E-values across Specifications ---
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    sp_e = [
        "Monthly (with LA)",
        "Monthly (without LA)",
        "Quarterly (2010Q1-2020Q1)",
        "Quarterly Complete (2010Q1-2019Q4)",
        "Quarterly (without LA)",
    ]
    sp_short = ["Monthly\n(with LA)", "Monthly\n(no LA)", "Quarterly\n(all)", "Quarterly\n(complete)", "Quarterly\n(no LA)"]
    for ax, outcome, col_pt, col_ci, ylabel, title in [
        (axes[0], "enrollment", "evalue_ratio_point", "evalue_ratio_ci", "E-value (IRR scale)", "A. Enrollment (Exact IRR E-values)"),
        (axes[1], "redemption", "evalue_smd_within_point", "evalue_smd_within_ci", "E-value (within-county SMD scale)", "B. Redemption (Within-County SMD E-values)"),
    ]:
        sub = evalues_df[
            (evalues_df["outcome"] == outcome)
            & (evalues_df["estimator"] == "DiD-BCF (rfx=unit)")
            & (evalues_df["weighting"] == "baseline_weighted")
        ].set_index("spec").reindex(sp_e)
        x = np.arange(len(sp_e))
        w = 0.34
        ax.bar(x - w / 2, sub[col_pt], width=w, color="#1f77b4", label="Point estimate E-value")
        ax.bar(x + w / 2, sub[col_ci], width=w, color="#aec7e8", edgecolor="#1f77b4", label="95% CrI bound E-value")
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
        for i, (vp, vc) in enumerate(zip(sub[col_pt], sub[col_ci])):
            if np.isfinite(vp):
                ax.text(i - w / 2, vp + 0.03, f"{vp:.2f}", ha="center", va="bottom", fontsize=8)
            if np.isfinite(vc):
                ax.text(i + w / 2, vc + 0.03, f"{vc:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, sp_short, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max(float(sub[col_pt].max()) * 1.22, 1.8))
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.5)
    fig.suptitle("Sensitivity Study 3A: VanderWeele & Ding E-Values for DiD-BCF (rfx = unit)", y=0.98)
    fig.tight_layout()
    fig.savefig(CONF / "fig_evalues_comparison.png", dpi=200)
    plt.close(fig)

    # --- Figure D: Cinelli & Hazlett (2020) OVB Contour Plots ---
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5))
    grid = np.linspace(0.001, 0.78, 260)
    R2_D, R2_Y = np.meshgrid(grid, grid)
    for ax, outcome, title in [
        (axes[0], "enrollment", "A. Enrollment (log scale, DiD-BCF rfx=unit)"),
        (axes[1], "redemption", "B. Redemption per family ($, DiD-BCF rfx=unit)"),
    ]:
        ref = ovb_df[
            (ovb_df["spec"] == "Monthly (with LA)")
            & (ovb_df["outcome"] == outcome)
            & (ovb_df["estimator"] == "DiD-BCF (rfx=unit)")
        ]
        if ref.empty:
            continue
        r = ref.iloc[0]
        est = abs(float(r["estimate"]))
        se = float(r["se"])
        df_c = float(r["df"])
        bias = se * np.sqrt(df_c) * np.sqrt((R2_Y * R2_D) / (1.0 - R2_D))
        adj = -(est - bias)
        levels = (
            [-0.08, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04]
            if outcome == "enrollment"
            else [-1.8, -1.2, -0.6, 0.0, 0.6, 1.2]
        )
        cs = ax.contour(R2_D, R2_Y, adj, levels=[lv for lv in levels if lv != 0.0],
                        colors="#4c72b0", linewidths=0.95)
        ax.clabel(cs, inline=True, fontsize=8, fmt="%.2f" if outcome == "enrollment" else "%.1f")
        ax.contour(R2_D, R2_Y, adj, levels=[0.0], colors="#d62728", linewidths=2.2, linestyles="--")

        # Plot 3x observed benchmarks cleanly with legend (avoiding clutter near origin)
        bsub = bench_df[
            (bench_df["la_sample"] == "with_la")
            & (bench_df["outcome"] == outcome)
            & (bench_df["multiplier"] == 3)
            & (~bench_df["confounder"].str.contains("2014-2020"))
        ]
        styles = {
            "Time-varying log(Medicaid eligibles)": ("o", "#2ca02c", "3x Medicaid (2010-2020)"),
            "Time-varying county unemployment rate": ("^", "#ff7f0e", "3x Unemployment (2014-2020)"),
            "Time-varying log(CalFresh/SNAP households)": ("s", "#9467bd", "3x CalFresh/SNAP (2014-2020)"),
        }
        ax.scatter(
            [0.0], [0.0], marker="*", color="black", s=110, zorder=6,
            label=(f"Unadjusted ({r['estimate']:.3f})" if outcome == "enrollment" else f"Unadjusted ({r['estimate']:.2f})"),
        )
        for _, br in bsub.iterrows():
            mk, col, lbl = styles.get(br["confounder"], ("x", "black", br["confounder"]))
            ax.scatter(
                br["bound_r2_dz"], br["bound_r2_yz"], marker=mk, color=col, s=70, zorder=5,
                label=f"{lbl} ({br['adjusted_est']:.3f})" if outcome == "enrollment" else f"{lbl} ({br['adjusted_est']:.2f})",
            )
        ax.plot([], [], color="#d62728", linestyle="--", linewidth=2.2, label="Null boundary (effect = 0)")
        ax.set_xlabel(r"Partial $R^2$ of confounder with treatment ($R^2_{D \sim Z | X}$)")
        ax.set_ylabel(r"Partial $R^2$ of confounder with outcome ($R^2_{Y \sim Z | D, X}$)")
        ax.set_title(f"{title}\nRV(q=1) = {100*r['rv_q1']:.1f}%, RV(q=1, a=0.05) = {100*r['rv_q1_alpha05']:.1f}%")
        ax.set_xlim(-0.02, 0.78)
        ax.set_ylim(-0.02, 0.78)
        ax.grid(alpha=0.2)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8, loc="upper left")
    fig.suptitle("Sensitivity Study 3B: Cinelli & Hazlett (2020) OVB Contour Plots", y=0.99)
    fig.tight_layout()
    fig.savefig(CONF / "fig_ovb_contours.png", dpi=200)
    plt.close(fig)

    # --- Figure E: DiD-BCF Conditional Pre-Trend Diagnostics ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    panels = [
        (axes[0, 0], CONF / "pretrend_enrollment_with_la", "w12", "A. Enrollment (Monthly, with LA)", "Pre-trend Delta(k) [log]"),
        (axes[0, 1], CONF / "pretrend_redemption_with_la", "w12", "B. Redemption (Monthly, with LA)", "Pre-trend Delta(k) [$]"),
        (axes[1, 0], CONF / "pretrend_enrollment_without_la", "w12", "C. Enrollment (Monthly, without LA)", "Pre-trend Delta(k) [log]"),
        (axes[1, 1], CONF / "pretrend_enrollment_quarterly", "w8", "D. Enrollment (Quarterly, with LA)", "Pre-trend Delta(k) [log]"),
    ]
    for ax, pdir, wtag, title, ylab in panels:
        pfile = pdir / "pretrend_window_estimands.csv"
        if not pfile.exists():
            continue
        pdf = pd.read_csv(pfile)
        sub = pdf[(pdf["method"] == f"pretrend_{wtag}_weighted") & (pdf["k"].notna())].sort_values("k")
        slope_row = pdf[(pdf["method"] == f"pretrend_{wtag}_weighted") & (pdf["estimand_id"] == "slope")]
        ax.errorbar(
            sub["k"], sub["post_mean"],
            yerr=[sub["post_mean"] - sub["q025"], sub["q975"] - sub["post_mean"]],
            fmt="o-", color="#1f77b4", capsize=3, markersize=4.5, label="Baseline-weighted",
        )
        ax.scatter([-1], [0], color="black", zorder=5, s=35, label="Reference (k = -1)")
        ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
        if not slope_row.empty:
            sr = slope_row.iloc[0]
            title += f"\nSlope = {sr['post_mean']:.4f} (95% CrI [{sr['q025']:.4f}, {sr['q975']:.4f}], p = {sr['p_bayes']:.3f})"
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Periods relative to rollout (k < 0)")
        ax.set_ylabel(ylab)
        ax.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Sensitivity Study 3C: DiD-BCF Conditional Parallel-Trends Lead Diagnostics", y=0.99)
    fig.tight_layout()
    fig.savefig(CONF / "fig_pretrend_diagnostics.png", dpi=200)
    plt.close(fig)


def make_honestdid_figure() -> None:
    rm_file = CONF / "honestdid_delta_rm.csv"
    if not rm_file.exists():
        return
    rm = pd.read_csv(rm_file)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    for ax, sp, ylabel, title in [
        (axes[0], "enrollment_monthly_with_la", "Robust 95% CI on log enrollment", "A. Enrollment (Monthly, with LA)"),
        (axes[1], "redemption_monthly_with_la", "Robust 95% CI on redemption ($)", "B. Redemption (Monthly, with LA)"),
    ]:
        for est, color, offset in [("DiD-BCF", "#1f77b4", -0.04), ("CS-DR", "#ff7f0e", 0.04)]:
            sub = rm[(rm["spec"] == sp) & (rm["estimator"] == est)].sort_values("Mbar")
            if sub.empty:
                continue
            mid = 0.5 * (sub["lb"] + sub["ub"])
            half = 0.5 * (sub["ub"] - sub["lb"])
            ax.errorbar(
                sub["Mbar"] + offset, mid, yerr=half, fmt="none", ecolor=color,
                elinewidth=2.2, capsize=4, label=est,
            )
        ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
        ax.set_xlabel(r"Relative magnitude bound $\bar{M}$ ($\Delta^{RM}(\bar{M})$)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("Sensitivity Study 3D: Rambachan & Roth (2023) HonestDiD Robust Confidence Sets", y=0.98)
    fig.tight_layout()
    fig.savefig(CONF / "fig_honestdid_sensitivity.png", dpi=200)
    plt.close(fig)


def main() -> None:
    CONF.mkdir(parents=True, exist_ok=True)
    raw = read_rds(HERE / "dfp2.rds")
    scales = compute_outcome_scales(raw)
    (CONF / "outcome_scales.json").write_text(
        json.dumps({f"{k[0]}_{k[1]}": v for k, v in scales.items()}, indent=2) + "\n"
    )

    evalues_df, es_df, cate_df = collect_evalues(scales)
    evalues_df.to_csv(CONF / "evalues_summary.csv", index=False)
    es_df.to_csv(CONF / "evalues_event_study.csv", index=False)
    cate_df.to_csv(CONF / "evalues_cates.csv", index=False)

    ovb_df, bench_df = run_ovb_analysis(raw, evalues_df)
    ovb_df.to_csv(CONF / "ovb_sensitivity.csv", index=False)
    bench_df.to_csv(CONF / "ovb_benchmarks.csv", index=False)

    export_honestdid_inputs()
    # Run R HonestDiD script
    subprocess.run(
        ["Rscript", str(HERE / "run_honestdid.R"), "--in-dir", str(CONF), "--out-dir", str(CONF), "--rds", str(HERE / "dfp2.rds")],
        check=True,
    )

    make_all_figures(evalues_df, ovb_df, bench_df)
    make_honestdid_figure()
    print(f"Wrote all confounding sensitivity outputs and figures to {CONF}", flush=True)


if __name__ == "__main__":
    main()
