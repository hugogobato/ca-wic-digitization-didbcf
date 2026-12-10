#!/usr/bin/env python3
"""Parallel runner for all DiD-BCF primary and sensitivity fits via GitHub DiD-BCF.

Executes all 22 DiD-BCF fits (main monthly, quarterly timeframe sensitivity,
without-LA sensitivity, and conditional parallel-trends pre-trend diagnostics)
using the official https://github.com/hugogobato/DiD-BCF library.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SENS = HERE / "sensitivity_analyses"


def build_jobs() -> list[dict]:
    jobs = [
        # 1. Primary updated monthly fits (with LA)
        dict(name="main_enrollment_rfx_unit", mode="structured", outcome="enrollment", freq="monthly", rfx="unit", exclude_la=False, out_dir=HERE / "route3_dfp2_enrollment_rfx"),
        dict(name="main_enrollment_rfx_none", mode="structured", outcome="enrollment", freq="monthly", rfx="none", exclude_la=False, out_dir=HERE / "route3_dfp2_enrollment_full"),
        dict(name="main_redemption_rfx_unit", mode="structured", outcome="redemption", freq="monthly", rfx="unit", exclude_la=False, out_dir=HERE / "route3_dfp2_redemption_rfx"),
        dict(name="main_redemption_rfx_none", mode="structured", outcome="redemption", freq="monthly", rfx="none", exclude_la=False, out_dir=HERE / "route3_dfp2_redemption_full"),
        # 2. Sensitivity Study 2: Monthly without LA County
        dict(name="nola_enrollment_rfx_unit", mode="structured", outcome="enrollment", freq="monthly", rfx="unit", exclude_la=True, out_dir=SENS / "without_la/didbcf_enrollment_rfx"),
        dict(name="nola_enrollment_rfx_none", mode="structured", outcome="enrollment", freq="monthly", rfx="none", exclude_la=True, out_dir=SENS / "without_la/didbcf_enrollment_full"),
        dict(name="nola_redemption_rfx_unit", mode="structured", outcome="redemption", freq="monthly", rfx="unit", exclude_la=True, out_dir=SENS / "without_la/didbcf_redemption_rfx"),
        dict(name="nola_redemption_rfx_none", mode="structured", outcome="redemption", freq="monthly", rfx="none", exclude_la=True, out_dir=SENS / "without_la/didbcf_redemption_full"),
        # 3. Sensitivity Study 1: Quarterly Timeframe (2010Q1-2020Q1)
        dict(name="qtr_enrollment_rfx_unit", mode="structured", outcome="enrollment", freq="quarterly", rfx="unit", exclude_la=False, out_dir=SENS / "quarterly/didbcf_enrollment_rfx"),
        dict(name="qtr_enrollment_rfx_none", mode="structured", outcome="enrollment", freq="quarterly", rfx="none", exclude_la=False, out_dir=SENS / "quarterly/didbcf_enrollment_full"),
        dict(name="qtr_redemption_rfx_unit", mode="structured", outcome="redemption", freq="quarterly", rfx="unit", exclude_la=False, out_dir=SENS / "quarterly/didbcf_redemption_rfx"),
        dict(name="qtr_redemption_rfx_none", mode="structured", outcome="redemption", freq="quarterly", rfx="none", exclude_la=False, out_dir=SENS / "quarterly/didbcf_redemption_full"),
        # 3b. Sensitivity Study 1B: Quarterly Complete (2010Q1-2019Q4, strict full-quarter treatment)
        dict(name="qtr_complete_enrollment_rfx_unit", mode="structured", outcome="enrollment", freq="quarterly_complete", rfx="unit", exclude_la=False, out_dir=SENS / "quarterly/didbcf_complete_enrollment_rfx"),
        dict(name="qtr_complete_redemption_rfx_unit", mode="structured", outcome="redemption", freq="quarterly_complete", rfx="unit", exclude_la=False, out_dir=SENS / "quarterly/didbcf_complete_redemption_rfx"),
        # 3c. Sensitivity Study 1 x 2: Quarterly without LA County
        dict(name="qtr_nola_enrollment_rfx_unit", mode="structured", outcome="enrollment", freq="quarterly", rfx="unit", exclude_la=True, out_dir=SENS / "quarterly/didbcf_nola_enrollment_rfx"),
        dict(name="qtr_nola_redemption_rfx_unit", mode="structured", outcome="redemption", freq="quarterly", rfx="unit", exclude_la=True, out_dir=SENS / "quarterly/didbcf_nola_redemption_rfx"),
        # 4. Sensitivity Study 3: DiD-BCF Conditional Parallel-Trends Pre-trend Diagnostics
        dict(name="pretrend_enrollment_with_la", mode="pretrend", outcome="enrollment", freq="monthly", rfx="unit", exclude_la=False, out_dir=SENS / "confounding/pretrend_enrollment_with_la"),
        dict(name="pretrend_redemption_with_la", mode="pretrend", outcome="redemption", freq="monthly", rfx="unit", exclude_la=False, out_dir=SENS / "confounding/pretrend_redemption_with_la"),
        dict(name="pretrend_enrollment_without_la", mode="pretrend", outcome="enrollment", freq="monthly", rfx="unit", exclude_la=True, out_dir=SENS / "confounding/pretrend_enrollment_without_la"),
        dict(name="pretrend_redemption_without_la", mode="pretrend", outcome="redemption", freq="monthly", rfx="unit", exclude_la=True, out_dir=SENS / "confounding/pretrend_redemption_without_la"),
        dict(name="pretrend_enrollment_quarterly", mode="pretrend", outcome="enrollment", freq="quarterly", rfx="unit", exclude_la=False, out_dir=SENS / "confounding/pretrend_enrollment_quarterly"),
        dict(name="pretrend_redemption_quarterly", mode="pretrend", outcome="redemption", freq="quarterly", rfx="unit", exclude_la=False, out_dir=SENS / "confounding/pretrend_redemption_quarterly"),
    ]
    return jobs


def is_done(job: dict) -> bool:
    out_dir = Path(job["out_dir"])
    if job["mode"] == "structured":
        return (out_dir / "route3_dfp2_posterior_draws.npz").exists() and (out_dir / "route3_dfp2_metadata.json").exists()
    return (out_dir / "pretrend_draws.npz").exists() and (out_dir / "pretrend_metadata.json").exists()


def run_one(job: dict, csv_path: Path) -> tuple[str, float, int]:
    t0 = time.monotonic()
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    cmd = [
        sys.executable,
        str(HERE / "run_route3_dfp2.py"),
        "--csv", str(csv_path),
        "--out-dir", str(out_dir),
        "--mode", job["mode"],
        "--outcome", job["outcome"],
        "--freq", job["freq"],
        "--rfx", job["rfx"],
    ]
    if job["exclude_la"]:
        cmd.append("--exclude-la")

    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env["MPLBACKEND"] = "Agg"

    with log_path.open("w") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    return job["name"], time.monotonic() - t0, proc.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    # Export dfp2.rds once to a shared CSV to avoid concurrent Rscript spawns
    csv_path = SENS / "dfp2_exported.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "Rscript", "-e",
            "a <- commandArgs(trailingOnly=TRUE); a <- a[a != '--args']; write.csv(readRDS(a[1]), a[2], row.names=FALSE)",
            "--args", str(HERE / "dfp2.rds"), str(csv_path),
        ],
        check=True,
    )

    jobs = build_jobs()
    if args.only:
        only_set = set(args.only)
        jobs = [j for j in jobs if j["name"] in only_set]
    pending = [j for j in jobs if args.force or not is_done(j)]
    skipped = len(jobs) - len(pending)
    print(f"Total jobs: {len(jobs)} | Already complete: {skipped} | Running: {len(pending)} (workers={args.workers})", flush=True)

    t_all = time.monotonic()
    failed = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_one, j, csv_path): j for j in pending}
        for fut in concurrent.futures.as_completed(futs):
            name, elapsed, rc = fut.result()
            status = "OK" if rc == 0 else f"FAIL(rc={rc})"
            print(f"[{status}] {name} ({elapsed:.1f}s)", flush=True)
            if rc != 0:
                failed.append((name, rc, str(futs[fut]["out_dir"] / "run.log")))

    print(f"Finished batch in {time.monotonic() - t_all:.1f}s | failures={len(failed)}", flush=True)
    if failed:
        for name, rc, logp in failed:
            print(f"  FAILED: {name} rc={rc} log={logp}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
