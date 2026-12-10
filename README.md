# California WIC Digitization: DiD-BCF Experiments & Sensitivity Analyses

Replication code and output artifacts for the empirical experiments accompanying **Effects of California's WIC Digitization on Redemption: A Quasi-Experimental Study**.

All Difference-in-Differences Bayesian Causal Forests (DiD-BCF) models use the official public library [hugogobato/DiD-BCF](https://github.com/hugogobato/DiD-BCF) (pinned commit `a1da9fc11f755625dfc19b438303cce07413713a`), pairing `didbcf_structured.StructuredDiDBCF` (proper $\mathrm{IG}(2, 1)$ standardized noise-variance prior, 125 level / 125 trend / 100 effect trees, county random intercepts) and `did_bcf_revision.pretrend` with the repository's verified repaired native `stochtree` engine.

> **Data notice:** The prepared county-month panel (`dfp2.rds`) is **not** redistributed in this repository. Place `dfp2.rds` in the repository root before running the scripts below.

## Repository Structure

```text
.
├── run_route3_dfp2.py               # DiD-BCF structured & pre-trend runner (via hugogobato/DiD-BCF)
├── run_all_didbcf.py                # Parallel batch runner for all 22 DiD-BCF fits
├── refit_dfp2_benchmarks.R          # Callaway-Sant'Anna DR & Synthetic DiD benchmarks
├── run_confounding_sensitivity.py   # E-values, Cinelli-Hazlett OVB, HonestDiD dispatch & plots
├── run_honestdid.R                  # Rambachan & Roth (2023) HonestDiD sensitivity bounds
└── results/
    ├── route3_dfp2_enrollment_rfx/  # Primary monthly DiD-BCF enrollment (rfx=unit)
    ├── route3_dfp2_enrollment_full/ # Monthly DiD-BCF enrollment (rfx=none)
    ├── route3_dfp2_redemption_rfx/  # Primary monthly DiD-BCF redemption (rfx=unit)
    ├── route3_dfp2_redemption_full/ # Monthly DiD-BCF redemption (rfx=none)
    ├── dfp2_benchmarks_enrollment/  # Monthly CS-DR & SynthDiD enrollment benchmarks
    ├── dfp2_benchmarks_redemption/  # Monthly CS-DR & SynthDiD redemption benchmarks
    └── sensitivity_analyses/
        ├── quarterly/               # Sensitivity Study 1: Timeframe per quarter
        ├── without_la/              # Sensitivity Study 2: With vs. without Los Angeles County
        └── confounding/             # Sensitivity Study 3: E-values, OVB, pre-trends, HonestDiD
```

## Included Analyses

1. **Primary monthly analysis (`2010M1–2020M2`):** Structured DiD-BCF (`rfx="unit"` primary and `rfx="none"` sensitivity, both baseline-weighted and unweighted), Callaway–Sant'Anna doubly robust (`did`), and cohort-specific Synthetic DiD (`synthdid`) for log enrollment and redemption dollars per family, including vendor-tercile, cohort, and county CATEs.
2. **Sensitivity Study 1 (Timeframe per quarter):** Collapsing the panel to 41 calendar quarters (`2010Q1–2020Q1`), a strict complete-quarter panel (`2010Q1–2019Q4`, excluding mid-quarter partial-rollout cohorts), quarterly excluding Los Angeles County, and quarterly post-rollout aggregations of monthly posterior draws.
3. **Sensitivity Study 2 (With vs. without Los Angeles County):** Refitting all estimators without LA County (45.4% of treated baseline enrollment and 826 vendors) alongside baseline-weighted vs. unweighted summaries and vendor-group CATEs.
4. **Sensitivity Study 3 (Confounding sensitivity analysis):**
   - VanderWeele & Ding (2017) E-values (exact IRR/ratio scale, within-county and TWFE-residual SMD scales, posterior E-value distributions across MCMC draws, non-null thresholds, and vendor-group CATE E-values).
   - Cinelli & Hazlett (2020) omitted variable bias robustness values ($RV_{q=1}$, $RV_{q=1,\alpha=0.05}$) and formal benchmarking against observed time-varying county Medicaid eligibility, unemployment, and CalFresh/SNAP caseloads.
   - DiD-BCF conditional parallel-trends lead diagnostics (`did_bcf_revision.pretrend`) and Rambachan & Roth (2023) `HonestDiD` ($\Delta^{RM}(\bar{M})$ and $\Delta^{SD}(M)$) breakdown bounds.

## Reproduction

1. Follow [hugogobato/DiD-BCF `MODEL_USAGE.md`](https://github.com/hugogobato/DiD-BCF/blob/main/MODEL_USAGE.md) to set up the pinned Python environment and compile the verified repaired native `stochtree` engine, setting `DIDBCF_REPO` and `DIDBCF_SETUP` to your checkout and `setup_complete.json`.
2. Place `dfp2.rds` in the repository root.
3. Run the full suite:

```bash
# 1. All 22 DiD-BCF fits (primary monthly, quarterly, without-LA, and conditional pre-trends)
python run_all_didbcf.py --workers 8

# 2. Conventional R benchmarks (requires did, synthdid)
Rscript refit_dfp2_benchmarks.R --rds dfp2.rds --outcome enrollment --freq monthly --out-dir dfp2_benchmarks_enrollment
Rscript refit_dfp2_benchmarks.R --rds dfp2.rds --outcome redemption --freq monthly --out-dir dfp2_benchmarks_redemption
# (add --freq quarterly, --freq quarterly_complete, and/or --exclude-la for sensitivity specs)

# 3. Confounding sensitivity suite & comparative figures (requires fixest, HonestDiD in R)
python run_confounding_sensitivity.py
```
