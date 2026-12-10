#!/usr/bin/env python3
"""Run DiD-BCF on the California WIC EBT ``dfp2.rds`` panel using the official
GitHub library https://github.com/hugogobato/DiD-BCF.

Supports:
  - Main structured DiD-BCF fits (``--mode structured``) using
    ``didbcf_structured.StructuredDiDBCF`` with the verified repaired native
    engine and proper IG(2, 1) noise-variance prior from ``hugogobato/DiD-BCF``.
  - Auxiliary conditional parallel-trends lead diagnostics (``--mode pretrend``)
    using ``did_bcf_revision.pretrend.fit_pretrend`` from ``hugogobato/DiD-BCF``.
  - Sensitivity Study 1 (``--freq monthly|quarterly|quarterly_complete``) plus
    quarterly post-rollout event-time aggregation for monthly panels.
  - Sensitivity Study 2 (``--exclude-la`` to exclude Los Angeles County,
    ``county_code == 19``) plus both baseline-weighted and unweighted estimands.
  - Saves compact posterior draw archives (``route3_dfp2_posterior_draws.npz`` /
    ``pretrend_draws.npz``) for Sensitivity Study 3 (E-values, OVB, HonestDiD).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GITHUB_REPO_URL = "https://github.com/hugogobato/DiD-BCF"
DEFAULT_DIDBCF_REPO = Path(
    os.environ.get(
        "DIDBCF_REPO",
        str(HERE.parent / ".didbcf_github" / "DiD-BCF"),
    )
)
DEFAULT_DIDBCF_SETUP = Path(
    os.environ.get(
        "DIDBCF_SETUP",
        str(HERE.parent / ".didbcf_github" / "native_work" / "setup_complete.json"),
    )
)
CAMPAIGN_REL = Path(
    "simulation_studies/didbcf_campaigns/pretrend_sensitivity_and_application"
)

BASELINE_COVARIATES = [
    "medicaid_baseline",
    "sum_vendors",
    "terrain",
]
EFFECT_MODIFIERS = ["sum_vendors"]


def activate_github_didbcf(repo_root: Path, setup_path: Path) -> dict:
    """Verify and activate the pinned GitHub DiD-BCF library and native engine."""
    repo_root = repo_root.resolve()
    setup_path = setup_path.resolve()
    package = repo_root / CAMPAIGN_REL
    helpers = package / "helpers"
    if not helpers.is_dir():
        raise FileNotFoundError(
            f"Could not find DiD-BCF helpers at {helpers}. "
            f"Clone {GITHUB_REPO_URL} and prepare the native engine first."
        )
    if str(helpers) not in sys.path:
        sys.path.insert(0, str(helpers))

    from common import bootstrap, read, verify_package

    _, manifest = verify_package()
    versions = {
        name: importlib.metadata.version(name)
        for name in manifest["dependencies"]
    }
    if versions != manifest["dependencies"]:
        raise ValueError(
            f"Dependency versions {versions} differ from DiD-BCF requirements-paper.txt "
            f"{manifest['dependencies']}"
        )
    if read(setup_path).get("status") != "PASS":
        raise ValueError(f"Native setup at {setup_path} has not passed controls")

    bootstrap(setup_path)
    from recovery_engine import activate, fingerprint

    engine = fingerprint(activate())
    if engine["specification"] != manifest["engine_specification"]:
        raise ValueError("Loaded native engine differs from DiD-BCF paper engine")

    # Also expose simulation_studies for did_bcf_revision.pretrend
    sim_dir = str(repo_root / "simulation_studies")
    if sim_dir not in sys.path:
        sys.path.append(sim_dir)

    commit = "unknown"
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        pass

    return {
        "github_repo": GITHUB_REPO_URL,
        "git_commit": commit,
        "manifest": manifest,
        "engine": engine,
        "dependencies": versions,
        "package_root": str(package),
    }


def read_input_table(rds_path: Path | None, csv_path: Path | None) -> pd.DataFrame:
    """Read panel from CSV (if given) or RDS through Rscript."""
    if csv_path is not None:
        return pd.read_csv(csv_path)
    assert rds_path is not None
    with tempfile.TemporaryDirectory(prefix="didbcf_dfp2_") as tmp:
        out_csv = Path(tmp) / "dfp2.csv"
        expr = (
            "a <- commandArgs(trailingOnly=TRUE); "
            "a <- a[a != '--args']; "
            "write.csv(readRDS(a[1]), a[2], row.names=FALSE)"
        )
        subprocess.run(
            ["Rscript", "-e", expr, "--args", str(rds_path), str(out_csv)],
            check=True,
        )
        return pd.read_csv(out_csv)


def ym_to_qindex(ym: pd.Series) -> pd.Series:
    ym_int = ym.astype(int)
    yr = ym_int // 100
    mo = ym_int % 100
    q = (mo - 1) // 3 + 1
    return (yr - 2010) * 4 + q


def prepare_panel(
    raw: pd.DataFrame,
    outcome: str,
    freq: str = "monthly",
    exclude_la: bool = False,
) -> pd.DataFrame:
    """Translate ``dfp2`` into the DiD-BCF panel schema for monthly or quarterly runs."""
    required = {
        "county_code",
        "year_month",
        "time_seq",
        "rollout",
        "rollout_seq",
        "medicaid_eligible",
        "sum_vendors",
        "terrain",
        "enrollment",
    }
    outcome_col = {
        "enrollment": "enrollment",
        "redemption": "redemption_per_family",
    }[outcome]
    required.add(outcome_col)
    if outcome == "redemption":
        required.add("baseline_redemption")
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise KeyError(f"dfp2 is missing required columns: {missing}")

    df = raw.copy()
    if exclude_la:
        df = df.loc[df["county_code"].astype(int) != 19].copy()

    if freq == "monthly":
        df = df.loc[df[outcome_col].notna() & (df[outcome_col] > 0)].copy()
        df = df.sort_values(["county_code", "time_seq"]).reset_index(drop=True)

        if outcome == "enrollment":
            baseline = (
                df.loc[df["year_month"].eq(201901), ["county_code", "enrollment"]]
                .drop_duplicates("county_code")
                .set_index("county_code")["enrollment"]
            )
            df["baseline_weight"] = df["county_code"].map(baseline).fillna(0.0)
            df["Y_model"] = np.log(df[outcome_col].astype(float))
        else:
            df["baseline_weight"] = df["baseline_redemption"].fillna(0.0)
            df["Y_model"] = df[outcome_col].astype(float)

        df["medicaid_baseline"] = df.groupby("county_code", sort=False)[
            "medicaid_eligible"
        ].transform("first")

        panel = pd.DataFrame(index=df.index)
        panel["unit_id"] = df["county_code"].astype(int)
        if "county" in df.columns:
            panel["county"] = df["county"].astype(str)
        panel["time"] = df["time_seq"].astype(int)
        panel["year_month"] = df["year_month"].astype(int)
        treated_unit = df["rollout_seq"].ne(0)
        panel["cohort"] = np.where(
            treated_unit, df["rollout_seq"].astype(float), np.inf
        )
        panel["event_time"] = np.where(
            treated_unit,
            df["time_seq"].to_numpy(dtype=float)
            - df["rollout_seq"].to_numpy(dtype=float),
            np.nan,
        )
        panel["D"] = (
            treated_unit & df["time_seq"].ge(df["rollout_seq"])
        ).astype(float)
        panel["eventually_treated"] = treated_unit.astype(float)
        panel["Y"] = df["Y_model"].astype(float)
        panel["baseline_weight"] = df["baseline_weight"].astype(float)
        for col in BASELINE_COVARIATES:
            panel[col] = df[col].astype(float)
    elif freq in ("quarterly", "quarterly_complete"):
        df["q_seq"] = ym_to_qindex(df["year_month"]).astype(int)
        df["rollout_q"] = np.where(
            df["rollout"].astype(int) == 0,
            0,
            ym_to_qindex(df["rollout"].where(df["rollout"] > 0, 201001)),
        ).astype(int)

        if freq == "quarterly_complete":
            # Restrict to 40 complete 3-month quarters (2010Q1-2019Q4, q_seq <= 40)
            # and exclude mid-2019Q4 partial-treatment counties (201911, 201912).
            df = df.loc[df["q_seq"] <= 40].copy()
            df = df.loc[~df["rollout"].astype(int).isin([201911, 201912])].copy()
            df["rollout_q"] = np.where(
                df["rollout"].astype(int) >= 202001, 0, df["rollout_q"]
            )

        agg_dict = {
            "enrollment": "mean",
            "redemption_per_family": "mean",
            "medicaid_eligible": "mean",
            "sum_vendors": "first",
            "terrain": "first",
            "rollout_q": "first",
        }
        if "county" in df.columns:
            agg_dict["county"] = "first"

        qdf = (
            df.groupby(["county_code", "q_seq"], as_index=False)
            .agg(agg_dict)
            .sort_values(["county_code", "q_seq"])
            .reset_index(drop=True)
        )
        qdf = qdf.loc[qdf[outcome_col].notna() & (qdf[outcome_col] > 0)].copy()
        qdf = qdf.sort_values(["county_code", "q_seq"]).reset_index(drop=True)

        # 2019Q1 corresponds to q_seq == 37
        base_q = (
            qdf.loc[qdf["q_seq"].eq(37), ["county_code", outcome_col]]
            .drop_duplicates("county_code")
            .set_index("county_code")[outcome_col]
        )
        qdf["baseline_weight"] = qdf["county_code"].map(base_q).fillna(0.0)
        qdf["Y_model"] = (
            np.log(qdf[outcome_col].astype(float))
            if outcome == "enrollment"
            else qdf[outcome_col].astype(float)
        )
        qdf["medicaid_baseline"] = qdf.groupby("county_code", sort=False)[
            "medicaid_eligible"
        ].transform("first")

        panel = pd.DataFrame(index=qdf.index)
        panel["unit_id"] = qdf["county_code"].astype(int)
        if "county" in qdf.columns:
            panel["county"] = qdf["county"].astype(str)
        panel["time"] = qdf["q_seq"].astype(int)
        treated_unit = qdf["rollout_q"].ne(0)
        panel["cohort"] = np.where(
            treated_unit, qdf["rollout_q"].astype(float), np.inf
        )
        panel["event_time"] = np.where(
            treated_unit,
            qdf["q_seq"].to_numpy(dtype=float)
            - qdf["rollout_q"].to_numpy(dtype=float),
            np.nan,
        )
        panel["D"] = (
            treated_unit & qdf["q_seq"].ge(qdf["rollout_q"])
        ).astype(float)
        panel["eventually_treated"] = treated_unit.astype(float)
        panel["Y"] = qdf["Y_model"].astype(float)
        panel["baseline_weight"] = qdf["baseline_weight"].astype(float)
        for col in BASELINE_COVARIATES:
            panel[col] = qdf[col].astype(float)
    else:
        raise ValueError(f"Unsupported freq: {freq}")

    if panel[BASELINE_COVARIATES].isna().any().any():
        raise ValueError("Baseline DiD-BCF covariates contain missing values")
    for col in BASELINE_COVARIATES:
        n_values = panel.groupby("unit_id")[col].nunique(dropna=False)
        if (n_values > 1).any():
            raise ValueError(f"DiD-BCF covariate is time-varying: {col}")

    return panel.reset_index(drop=True)


def summarise(
    draws: np.ndarray,
    method: str,
    kind: str,
    ident: str,
    k: int | None = None,
    g: float | None = None,
    t: int | None = None,
) -> dict:
    above = float(np.mean(draws > 0))
    below = float(np.mean(draws < 0))
    return {
        "method": method,
        "estimand_type": kind,
        "estimand_id": ident,
        "g": g,
        "t": t,
        "k": k,
        "post_mean": float(np.mean(draws)),
        "sd": float(np.std(draws, ddof=1)),
        "q025": float(np.quantile(draws, 0.025)),
        "q05": float(np.quantile(draws, 0.05)),
        "q95": float(np.quantile(draws, 0.95)),
        "q975": float(np.quantile(draws, 0.975)),
        "p_bayes": min(above, below),
    }


def weighted_draws(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    if values.shape[0] != weights.size:
        raise ValueError("values and weights have incompatible row counts")
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("non-positive aggregation weight")
    return (values * (weights / total)[:, None]).sum(axis=0)


def fit_structured(panel: pd.DataFrame, args, env_info: dict):
    from didbcf_structured import ForestPrior, GlobalPrior, StructuredDiDBCF

    model_source = Path(sys.modules["didbcf_structured"].__file__).resolve()
    spec = env_info["manifest"]["model_spec"]

    model = StructuredDiDBCF(
        level_prior=ForestPrior(**spec["forest_priors"]["level"]),
        trend_prior=ForestPrior(**spec["forest_priors"]["trend"]),
        effect_prior=ForestPrior(**spec["forest_priors"]["effect"]),
        global_prior=GlobalPrior(**spec["global_prior"]),
        rfx=args.rfx,
    ).sample(
        panel,
        covariates=BASELINE_COVARIATES,
        effect_modifiers=EFFECT_MODIFIERS,
        effect_by_cohort=spec["effect_by_cohort"],
        num_gfr=args.num_gfr,
        num_burnin=args.num_burnin,
        num_mcmc=args.num_mcmc,
        keep_every=args.keep_every,
        num_chains=args.num_chains,
        seed=args.seed,
    )
    check = model.check_identification()
    return model, check, str(model_source)


def make_results(
    model, max_event: int, freq: str
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    df = model.df
    tau = np.asarray(model.tau_draws, dtype=float)
    rows = df.index[df["D"].eq(1)].to_numpy()

    plain_cells = {}
    unw_cells = {}
    cell_weights = {}
    cell_counts = {}

    for (g, t), group in df.loc[rows].groupby(["cohort", "time"]):
        cell_rows = group.index.to_numpy()
        w = df.loc[cell_rows, "baseline_weight"].to_numpy(dtype=float)
        if w.sum() > 0:
            plain_cells[(float(g), int(t))] = weighted_draws(tau[cell_rows, :], w)
            cell_weights[(float(g), int(t))] = float(w.sum())
        unw_cells[(float(g), int(t))] = tau[cell_rows, :].mean(axis=0)
        cell_counts[(float(g), int(t))] = float(len(cell_rows))

    records = []
    draw_store: dict[str, np.ndarray] = {}

    for (g, t), draws in plain_cells.items():
        records.append(
            summarise(draws, "plain", "GATT", f"g={g:g}_t={t}", k=int(t - g), g=g, t=t)
        )
    for (g, t), draws in unw_cells.items():
        records.append(
            summarise(
                draws,
                "plain_unweighted",
                "GATT",
                f"g={g:g}_t={t}",
                k=int(t - g),
                g=g,
                t=t,
            )
        )

    def aggregate(cells: dict, weights_map: dict, selected):
        keys = [key for key in selected if key in cells and key in weights_map]
        if not keys:
            return None
        vals = np.vstack([cells[key] for key in keys])
        w = np.array([weights_map[key] for key in keys], dtype=float)
        return weighted_draws(vals, w)

    for method, cells, wmap in (
        ("plain", plain_cells, cell_weights),
        ("plain_unweighted", unw_cells, cell_counts),
    ):
        att = aggregate(cells, wmap, cells.keys())
        if att is not None:
            records.append(summarise(att, method, "ATT", "ATT"))
            draw_store[f"{method}_ATT"] = att

        es_ks = []
        es_mat = []
        for k in range(max_event + 1):
            es = aggregate(
                cells, wmap, [key for key in cells if int(key[1] - key[0]) == k]
            )
            if es is not None:
                records.append(summarise(es, method, "ES", f"k={k}", k=k))
                es_ks.append(k)
                es_mat.append(es)
        if es_mat:
            draw_store[f"{method}_ES_k"] = np.asarray(es_ks, dtype=int)
            draw_store[f"{method}_ES_draws"] = np.vstack(es_mat)

        # For monthly fits, also compute quarterly post-rollout event-time bins
        # Q0: months 0-2, Q1: months 3-5, Q2: months 6-7
        if freq == "monthly":
            q_bins = [(0, [0, 1, 2]), (1, [3, 4, 5]), (2, [6, 7])]
            q_ks = []
            q_mat = []
            for q_idx, k_list in q_bins:
                q_draws = aggregate(
                    cells,
                    wmap,
                    [key for key in cells if int(key[1] - key[0]) in k_list],
                )
                if q_draws is not None:
                    records.append(
                        summarise(q_draws, method, "ES_Q", f"q={q_idx}", k=q_idx)
                    )
                    q_ks.append(q_idx)
                    q_mat.append(q_draws)
            if q_mat:
                draw_store[f"{method}_ES_Q_k"] = np.asarray(q_ks, dtype=int)
                draw_store[f"{method}_ES_Q_draws"] = np.vstack(q_mat)

    if hasattr(model, "sigma2_draws"):
        draw_store["sigma2_draws"] = np.asarray(model.sigma2_draws, dtype=float)

    return pd.DataFrame.from_records(records), draw_store


def plot_event_study(
    results: pd.DataFrame, path: Path, max_event: int, outcome: str, freq: str
) -> None:
    import matplotlib.pyplot as plt

    es = results.query("estimand_type == 'ES' and k <= @max_event")
    fig, ax = plt.subplots(figsize=(8, 5))
    z = es[es["method"] == "plain"].sort_values("k")
    ax.errorbar(
        z["k"],
        z["post_mean"],
        yerr=[z["post_mean"] - z["q025"], z["q975"] - z["post_mean"]],
        marker="o",
        color="#2a78d6",
        capsize=3,
        label="DiD-BCF (baseline-weighted)",
    )
    zu = es[es["method"] == "plain_unweighted"].sort_values("k")
    if not zu.empty:
        ax.errorbar(
            zu["k"] + 0.12,
            zu["post_mean"],
            yerr=[zu["post_mean"] - zu["q025"], zu["q975"] - zu["post_mean"]],
            marker="s",
            color="#d95f02",
            alpha=0.8,
            capsize=3,
            linestyle="--",
            label="DiD-BCF (unweighted)",
        )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.7)
    ax.axvline(-0.5, color="black", linestyle=":", linewidth=0.7)
    y_label = {
        "enrollment": "Effect on log enrollment",
        "redemption": "Effect on redemption per family ($)",
    }[outcome]
    x_label = (
        "Months relative to rollout"
        if freq == "monthly"
        else "Quarters relative to rollout"
    )
    ax.set(xlabel=x_label, ylabel=y_label)
    ax.set_xticks(range(max_event + 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def cate_summary(
    df: pd.DataFrame,
    tau_draws: np.ndarray,
    group_col: str,
    label: str,
    weighted: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    treated = df.index[df["D"].eq(1)].to_numpy()
    records = []
    draws_map: dict[str, np.ndarray] = {}
    method = "plain" if weighted else "plain_unweighted"
    for group, block in df.loc[treated].groupby(group_col, observed=True):
        rows = block.index.to_numpy()
        if weighted:
            weights = df.loc[rows, "baseline_weight"].to_numpy(dtype=float)
            if weights.sum() <= 0:
                continue
            draws = weighted_draws(tau_draws[rows, :], weights)
        else:
            draws = tau_draws[rows, :].mean(axis=0)
        rec = summarise(draws, method, label, str(group))
        rec.update(
            {
                "group": str(group),
                "n_rows": int(len(rows)),
                "n_units": int(df.loc[rows, "unit_id"].nunique()),
            }
        )
        records.append(rec)
        draws_map[str(group)] = draws
    return pd.DataFrame.from_records(records), draws_map


def plot_cate_distribution(cate: pd.DataFrame, path: Path, outcome: str) -> None:
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    order = ["Low vendors", "Medium vendors", "High vendors"]
    colors = {
        "Low vendors": "#2a78d6",
        "Medium vendors": "#2ca02c",
        "High vendors": "#d62728",
    }
    plot_data = cate.copy()
    if outcome == "enrollment":
        plot_data["plot_cate"] = 100.0 * np.expm1(plot_data["cate_mean"])
        x_label = "Posterior mean CATE (percent change in enrollment)"
        title = "DiD-BCF enrollment CATE distributions by vendor group"
    else:
        plot_data["plot_cate"] = plot_data["cate_mean"]
        x_label = "Posterior mean CATE (dollars per family)"
        title = "DiD-BCF redemption CATE distributions by vendor group"

    plot_data = plot_data[np.isfinite(plot_data["plot_cate"])]
    all_values = plot_data["plot_cate"].to_numpy(dtype=float)
    value_range = float(np.ptp(all_values)) if len(all_values) else 1.0
    padding = max(0.08 * value_range, 0.25 if outcome == "redemption" else 0.5)
    x_min = float(np.min(all_values) - padding)
    x_max = float(np.max(all_values) + padding)
    grid = np.linspace(x_min, x_max, 500)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafafa")
    for group in order:
        values = plot_data.loc[
            plot_data["vendor_group"] == group, "plot_cate"
        ].to_numpy(dtype=float)
        if len(values) == 0:
            continue
        color = colors[group]
        if len(values) > 1 and np.std(values) > 1e-10:
            kde = gaussian_kde(values, bw_method=0.8)
            density = kde(grid)
            ax.plot(
                grid,
                density,
                color=color,
                linewidth=2.4,
                label=f"{group} (n={len(values)})",
            )
        else:
            ax.axvline(
                values[0],
                color=color,
                linewidth=2.4,
                label=f"{group} (n={len(values)})",
            )
        ax.axvline(
            np.mean(values), color=color, linestyle=":", linewidth=1.1, alpha=0.85
        )

    ax.axvline(0, color="#222222", linestyle="--", linewidth=1.0, label="Zero effect")
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Density")
    ax.set_title(title, pad=12)
    ax.grid(axis="y", color="#cccccc", alpha=0.35, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(title="Baseline vendor group", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)


def make_cate_outputs(
    model,
    results: pd.DataFrame,
    draw_store: dict[str, np.ndarray],
    out_dir: Path,
    outcome: str,
) -> None:
    import matplotlib.pyplot as plt

    df = model.df.copy()
    tau_draws = np.asarray(model.tau_draws, dtype=float)
    units = df[["unit_id", "sum_vendors"]].drop_duplicates("unit_id")
    units["vendor_group"] = pd.qcut(
        units["sum_vendors"],
        q=3,
        labels=["Low vendors", "Medium vendors", "High vendors"],
    )
    vendor_map = units.set_index("unit_id")["vendor_group"]
    df["vendor_group"] = df["unit_id"].map(vendor_map)

    treated = df.index[df["D"].eq(1)].to_numpy()
    tau = tau_draws[treated, :]
    cols = [
        "unit_id",
        "time",
        "cohort",
        "event_time",
        "baseline_weight",
        "sum_vendors",
        "terrain",
        "medicaid_baseline",
        "vendor_group",
    ]
    if "county" in df.columns:
        cols.insert(1, "county")
    cate = df.loc[treated, cols].copy()
    cate["cate_mean"] = tau.mean(axis=1)
    cate["cate_lower"] = np.quantile(tau, 0.025, axis=1)
    cate["cate_upper"] = np.quantile(tau, 0.975, axis=1)
    cate.to_csv(out_dir / "route3_dfp2_cate_observation_level.csv", index=False)

    vendor, vendor_draws = cate_summary(
        df, tau_draws, "vendor_group", "CATE_by_vendor_group", weighted=True
    )
    vendor_unw, _ = cate_summary(
        df, tau_draws, "vendor_group", "CATE_by_vendor_group", weighted=False
    )
    cohort, _ = cate_summary(df, tau_draws, "cohort", "CATE_by_cohort", weighted=True)
    county, _ = cate_summary(df, tau_draws, "unit_id", "CATE_by_county", weighted=True)

    vendor.to_csv(out_dir / "route3_dfp2_cate_by_vendor.csv", index=False)
    vendor_unw.to_csv(out_dir / "route3_dfp2_cate_by_vendor_unweighted.csv", index=False)
    cohort.to_csv(out_dir / "route3_dfp2_cate_by_cohort.csv", index=False)
    county.to_csv(out_dir / "route3_dfp2_cate_by_county.csv", index=False)

    for gname, gdraws in vendor_draws.items():
        safe = gname.lower().replace(" ", "_")
        draw_store[f"vendor_{safe}"] = gdraws

    order = ["Low vendors", "Medium vendors", "High vendors"]
    z = vendor.set_index("group").reindex(order)
    z = z[z["post_mean"].notna()]
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(z))
    ax.errorbar(
        x,
        z["post_mean"],
        yerr=[z["post_mean"] - z["q025"], z["q975"] - z["post_mean"]],
        fmt="o",
        color="#2a78d6",
        capsize=4,
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.7)
    ax.set_xticks(x, z.index)
    ax.set_ylabel(
        {
            "enrollment": "Weighted CATE on log enrollment",
            "redemption": "Weighted CATE on redemption per family ($)",
        }[outcome]
    )
    ax.set_title("DiD-BCF CATE by baseline vendor group")
    fig.tight_layout()
    fig.savefig(out_dir / "route3_dfp2_cate_by_vendor.png", dpi=180)
    plt.close(fig)

    plot_cate_distribution(
        cate, out_dir / "route3_dfp2_cate_distribution_vendor.png", outcome
    )

    gatt = results.query(
        "method == 'plain' and estimand_type == 'GATT' and k >= 0"
    ).copy()
    if not gatt.empty:
        table = gatt.pivot(index="g", columns="k", values="post_mean").sort_index()
        bound = float(np.nanmax(np.abs(table.to_numpy(dtype=float))))
        if bound == 0:
            bound = 1.0
        fig, ax = plt.subplots(figsize=(9, 4.5))
        image = ax.imshow(
            table.to_numpy(dtype=float),
            aspect="auto",
            cmap="RdBu_r",
            vmin=-bound,
            vmax=bound,
        )
        ax.set_xticks(np.arange(len(table.columns)), table.columns.astype(int))
        ax.set_yticks(np.arange(len(table.index)), table.index.astype(int))
        ax.set_xlabel("Event time")
        ax.set_ylabel("Rollout cohort")
        ax.set_title("DiD-BCF GATT by cohort and event time")
        fig.colorbar(image, ax=ax, label="Posterior mean effect")
        fig.tight_layout()
        fig.savefig(out_dir / "route3_dfp2_gatt_heatmap.png", dpi=180)
        plt.close(fig)

    z = county.sort_values("post_mean")
    fig, ax = plt.subplots(figsize=(8, 9))
    y = np.arange(len(z))
    ax.errorbar(
        z["post_mean"],
        y,
        xerr=[z["post_mean"] - z["q025"], z["q975"] - z["post_mean"]],
        fmt="o",
        color="#2a78d6",
        markersize=3,
        capsize=2,
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=0.7)
    ax.set_yticks(y, z["group"])
    ax.set_xlabel("Weighted county CATE")
    ax.set_ylabel("County code")
    ax.set_title("DiD-BCF county-level effects")
    fig.tight_layout()
    fig.savefig(out_dir / "route3_dfp2_cate_by_county.png", dpi=180)
    plt.close(fig)


def run_pretrend_mode(panel: pd.DataFrame, args, env_info: dict) -> None:
    """Run the official DiD-BCF conditional parallel-trends lead diagnostic."""
    import stochtree
    from did_bcf_revision.pretrend import (
        fit_pretrend,
        pretrend_estimands,
        quantile_subgroups,
    )

    t0 = time.monotonic()
    bcf_params = {
        "num_gfr": args.num_gfr,
        "num_burnin": args.num_burnin,
        "num_mcmc": args.num_mcmc,
        "keep_every": args.keep_every,
        "num_chains": args.num_chains,
        "sigma2_shape": 2.0,
        "sigma2_rate": 1.0,
    }
    prog_cols = BASELINE_COVARIATES + ["time"]
    treat_cols = EFFECT_MODIFIERS + ["k_diag"]

    # pandas 3.0 Copy-on-Write returns read-only NumPy views from Series.to_numpy();
    # stochtree's C++ AddBasis requires writeable C-contiguous arrays.
    _orig_bcf = stochtree.BCFModel

    class _WriteableBCF(_orig_bcf):
        def sample(self, *s_args, **s_kw):
            for key in ("X_train", "Z_train", "y_train", "rfx_basis_train"):
                if key in s_kw and s_kw[key] is not None:
                    s_kw[key] = np.array(s_kw[key], dtype=float, copy=True)
            if "rfx_group_ids_train" in s_kw and s_kw["rfx_group_ids_train"] is not None:
                s_kw["rfx_group_ids_train"] = np.array(
                    s_kw["rfx_group_ids_train"], dtype=np.int32, copy=True
                )
            return super().sample(*s_args, **s_kw)

    stochtree.BCFModel = _WriteableBCF
    try:
        fit = fit_pretrend(
            panel,
            bcf_params=bcf_params,
            seed=args.seed,
            rfx=args.rfx,
            prognostic_cols=prog_cols,
            treatment_cols=treat_cols,
            outcome="Y",
        )
    finally:
        stochtree.BCFModel = _orig_bcf

    # Full-panel official pretrend_estimands with vendor tercile subgroups
    subgroups = quantile_subgroups("sum_vendors", n=3)
    full_est = pretrend_estimands(fit, subgroups=subgroups)
    full_est.to_csv(args.out_dir / "pretrend_estimands_full.csv", index=False)

    # Focused pre-rollout window (matching CS-DR and HonestDiD):
    # monthly: k in [-12, -2] (and [-24, -2]); quarterly: k in [-8, -2]
    df = fit.df
    pre = df[(df["eventually_treated"] == 1) & (df["event_time"] < 0)]
    ref_rows, keep_idx = [], []
    for idx, u, g in zip(pre.index, pre["unit_id"], pre["cohort"]):
        r = fit.row_of.get((int(u), int(g) - 1))
        if r is not None:
            ref_rows.append(r)
            keep_idx.append(idx)
    pre = pre.loc[keep_idx]
    ref_rows = np.asarray(ref_rows, dtype=np.int64)
    tau = np.asarray(fit.tau_draws, dtype=float)

    window_k = 12 if args.freq == "monthly" else 8
    windows = [("w12" if args.freq == "monthly" else "w8", -window_k, -2)]
    if args.freq == "monthly":
        windows.append(("w24", -24, -2))

    window_records = []
    draw_payload: dict[str, np.ndarray] = {}

    for wname, k_lo, k_hi in windows:
        ks = sorted(
            int(k)
            for k in pre["event_time"].unique()
            if k_lo <= int(k) <= k_hi
        )
        for weighted in (True, False):
            method = f"pretrend_{wname}_weighted" if weighted else f"pretrend_{wname}"
            per_k = {}
            for k in ks:
                m = (pre["event_time"] == k).to_numpy()
                rows_k = pre.index.to_numpy()[m]
                refs_k = ref_rows[m]
                diff_draws = tau[rows_k, :] - tau[refs_k, :]
                if weighted:
                    w = df.loc[rows_k, "baseline_weight"].to_numpy(dtype=float)
                    draws = weighted_draws(diff_draws, w)
                else:
                    draws = diff_draws.mean(axis=0)
                per_k[k] = draws
                window_records.append(summarise(draws, method, "PRE", f"k={k}", k=k))

            if per_k:
                w_slope = np.array([k - (-1) for k in ks], dtype=float)
                stack = np.vstack([per_k[k] for k in ks])
                slope = (w_slope @ stack) / float(w_slope @ w_slope)
                window_records.append(summarise(slope, method, "PRE", "slope"))
                max_abs = np.max(np.abs(stack), axis=0)
                window_records.append(summarise(max_abs, method, "PRE", "max_abs_pre"))
                tails = [
                    min(float(np.mean(d > 0)), float(np.mean(d < 0))) for d in stack
                ]
                p_min = float(min(tails))
                for eid, pval in (
                    ("any", p_min),
                    ("any_bonf", min(1.0, len(ks) * p_min)),
                ):
                    window_records.append(
                        {
                            "method": method,
                            "estimand_type": "PRE",
                            "estimand_id": eid,
                            "g": None,
                            "t": None,
                            "k": None,
                            "post_mean": np.nan,
                            "sd": np.nan,
                            "q025": np.nan,
                            "q05": np.nan,
                            "q95": np.nan,
                            "q975": np.nan,
                            "p_bayes": pval,
                        }
                    )
                draw_payload[f"{method}_ks"] = np.asarray(ks, dtype=int)
                draw_payload[f"{method}_draws"] = stack
                draw_payload[f"{method}_slope"] = slope

    window_df = pd.DataFrame.from_records(window_records)
    window_df.to_csv(args.out_dir / "pretrend_window_estimands.csv", index=False)
    np.savez_compressed(args.out_dir / "pretrend_draws.npz", **draw_payload)

    metadata = {
        "mode": "pretrend",
        "github_repo": env_info["github_repo"],
        "git_commit": env_info["git_commit"],
        "engine_sha256": env_info["engine"].get("extension_sha256"),
        "outcome": args.outcome,
        "freq": args.freq,
        "exclude_la": bool(args.exclude_la),
        "rfx": args.rfx,
        "n_rows": int(len(panel)),
        "n_counties": int(panel["unit_id"].nunique()),
        "n_draws": int(fit.n_draws),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    (args.out_dir / "pretrend_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"wrote pretrend outputs to {args.out_dir}", flush=True)


def main() -> None:
    default_rds = HERE / "dfp2.rds"
    ap = argparse.ArgumentParser()
    ap.add_argument("--rds", type=Path, default=default_rds)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--didbcf-repo", type=Path, default=DEFAULT_DIDBCF_REPO)
    ap.add_argument("--setup", type=Path, default=DEFAULT_DIDBCF_SETUP)
    ap.add_argument("--mode", choices=["structured", "pretrend"], default="structured")
    ap.add_argument("--rfx", choices=["none", "unit"], default="unit")
    ap.add_argument(
        "--outcome", choices=["enrollment", "redemption"], default="enrollment"
    )
    ap.add_argument(
        "--freq",
        choices=["monthly", "quarterly", "quarterly_complete"],
        default="monthly",
    )
    ap.add_argument("--exclude-la", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-gfr", type=int, default=50)
    ap.add_argument("--num-burnin", type=int, default=0)
    ap.add_argument("--num-mcmc", type=int, default=500)
    ap.add_argument("--keep-every", type=int, default=5)
    ap.add_argument("--num-chains", type=int, default=3)
    ap.add_argument("--max-event", type=int, default=None)
    args = ap.parse_args()

    if args.max_event is None:
        args.max_event = (
            7
            if args.freq == "monthly"
            else (2 if args.freq == "quarterly" else 1)
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env_info = activate_github_didbcf(args.didbcf_repo, args.setup)
    raw = read_input_table(args.rds if args.csv is None else None, args.csv)
    panel = prepare_panel(
        raw, args.outcome, freq=args.freq, exclude_la=args.exclude_la
    )
    print(
        f"panel: {len(panel)} rows, {panel.unit_id.nunique()} counties, "
        f"{panel.time.nunique()} periods (freq={args.freq}, exclude_la={args.exclude_la})",
        flush=True,
    )

    if args.mode == "pretrend":
        run_pretrend_mode(panel, args, env_info)
        return

    t0 = time.monotonic()
    print(f"fit: structured (rfx={args.rfx}) via {GITHUB_REPO_URL}", flush=True)
    model, check, model_source = fit_structured(panel, args, env_info)
    elapsed = time.monotonic() - t0
    print(json.dumps(check, sort_keys=True), flush=True)

    results, draw_store = make_results(model, args.max_event, args.freq)
    results_path = args.out_dir / "route3_dfp2_estimands.csv"
    results.to_csv(results_path, index=False)

    plot_event_study(
        results,
        args.out_dir / "route3_dfp2_event_study.png",
        args.max_event,
        args.outcome,
        args.freq,
    )
    make_cate_outputs(model, results, draw_store, args.out_dir, args.outcome)
    np.savez_compressed(
        args.out_dir / "route3_dfp2_posterior_draws.npz", **draw_store
    )

    metadata = {
        "input": str(args.csv if args.csv is not None else args.rds),
        "github_repo": env_info["github_repo"],
        "git_commit": env_info["git_commit"],
        "python_model": model_source,
        "engine": env_info["engine"],
        "dependencies": env_info["dependencies"],
        "prior": model.prior_metadata,
        "route": "structured",
        "rfx": args.rfx,
        "outcome": args.outcome,
        "freq": args.freq,
        "exclude_la": bool(args.exclude_la),
        "baseline_covariates": BASELINE_COVARIATES,
        "effect_modifiers": EFFECT_MODIFIERS,
        "n_rows": int(len(panel)),
        "n_counties": int(panel["unit_id"].nunique()),
        "n_periods": int(panel["time"].nunique()),
        "n_treated_post_rows": int(panel["D"].sum()),
        "n_draws": int(model.tau_draws.shape[1]),
        "identification_check": check,
        "elapsed_seconds": round(elapsed, 2),
        "estimands_sha256": hashlib.sha256(results_path.read_bytes()).hexdigest(),
    }
    (args.out_dir / "route3_dfp2_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print(f"wrote {results_path} in {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
