#!/usr/bin/env python
"""
aggregate_and_compare_3way.py
=========================================================================
WRITTEN FOR THIS RERUN. NOT PART OF ANY KOUROSH REPO.
Same aggregation conventions as xgb_shap_rerun_20260923/aggregate_and_compare.py
(see that folder's README_added_by_us.md) -- pooled-OOF AUC per seed for
internal-CV conditions, labeled-pred AUC for cross-species, fraction >=
threshold for recovery-rate conditions, plus a 100-seed mean-probability
ensemble for each.

This is NOT a reproduction check: the with-PAE runs use different input
feature values (5 PAE columns populated instead of all-NaN), so differences
are expected and no stop-threshold is applied. Reports three columns per
condition:
  original (_d.py, no PAE) | _c.py rerun (no PAE) | _c.py with PAE
plus delta = (with PAE) - (_c.py rerun no PAE), which isolates the PAE
effect (same script, same env, same seeds -- only the data differs).
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PAE_BASE = Path("/share/work/sarah/xgb_shap_rerun_with_PAE_20260923")
NOPAE_BASE = Path("/share/work/sarah/xgb_shap_rerun_20260923")

CONDITIONS = [
    ("04_yeriA_cv", "internal_cv_auc", None),
    ("05_yeriA_to_MED4", "cross_species_auc", None),
    ("06_yeriA_to_17K", "recovery_rate", "fixed_0.5"),
    ("07_yeriA_to_P95", "recovery_rate", "fixed_0.5"),
    ("08_yeriB_cv", "internal_cv_auc", None),
    ("09_yeriB_to_MED4", "cross_species_auc", None),
    ("10_yeriB_to_17K", "recovery_rate", "fixed_0.5"),
    ("11_yeriB_to_P95", "recovery_rate", "fixed_0.5"),
    ("12_yeriA_QT2D_to_MED4", "cross_species_auc", None),
]


def load_internal_cv_auc(cdir):
    files = sorted(glob.glob(str(cdir / "seed_*" / "cv_predictions.csv")))
    assert len(files) == 100, f"{cdir}: {len(files)} files"
    per_seed, frames = [], []
    for f in files:
        df = pd.read_csv(f)[["RowID_train", "Label", "OOF_Prob"]]
        per_seed.append(roc_auc_score(df["Label"], df["OOF_Prob"]))
        frames.append(df)
    agg = pd.concat(frames, ignore_index=True).groupby("RowID_train").agg(
        Label=("Label", "first"), ens=("OOF_Prob", "mean")).reset_index()
    return np.array(per_seed), roc_auc_score(agg["Label"], agg["ens"])


def load_cross_species_auc(cdir):
    files = sorted(glob.glob(str(cdir / "seed_*" / "predictions.csv")))
    assert len(files) == 100, f"{cdir}: {len(files)} files"
    per_seed, frames = [], []
    for f in files:
        df = pd.read_csv(f)
        idc = "Interaction" if "Interaction" in df.columns else df.columns[0]
        df = df[[idc, "Label", "Pred_Prob"]].rename(columns={idc: "id"})
        per_seed.append(roc_auc_score(df["Label"], df["Pred_Prob"]))
        frames.append(df)
    agg = pd.concat(frames, ignore_index=True).groupby("id").agg(
        Label=("Label", "first"), ens=("Pred_Prob", "mean")).reset_index()
    return np.array(per_seed), roc_auc_score(agg["Label"], agg["ens"])


def load_recovery(cdir, mode):
    files = sorted(glob.glob(str(cdir / "seed_*" / "predictions.csv")))
    assert len(files) == 100, f"{cdir}: {len(files)} files"
    per_seed, frames, thrs = [], [], []
    for f in files:
        df = pd.read_csv(f)
        idc = "Interaction" if "Interaction" in df.columns else ("pair_id" if "pair_id" in df.columns else df.columns[0])
        thr = 0.5 if mode == "fixed_0.5" else float(df["Decision_Threshold"].iloc[0])
        thrs.append(thr)
        per_seed.append(float((df["Pred_Prob"] >= thr).mean()))
        frames.append(df[[idc, "Pred_Prob"]].rename(columns={idc: "id"}))
    agg = pd.concat(frames, ignore_index=True).groupby("id").agg(ens=("Pred_Prob", "mean")).reset_index()
    ens_thr = 0.5 if mode == "fixed_0.5" else float(np.mean(thrs))
    return np.array(per_seed), float((agg["ens"] >= ens_thr).mean())


def measure(base, name, kind, mode):
    cdir = base / name / "hundred_seed_loop"
    if kind == "internal_cv_auc":
        return load_internal_cv_auc(cdir)
    if kind == "cross_species_auc":
        return load_cross_species_auc(cdir)
    return load_recovery(cdir, mode)


def main():
    # original _d.py numbers, read from the prior comparison file (which itself
    # sourced them from each original run's own summary.json -- path recorded there)
    prior = json.load(open(NOPAE_BASE / "comparison_vs_original.json"))["conditions"]

    rows = []
    for name, kind, mode in CONDITIONS:
        ps_pae, ens_pae = measure(PAE_BASE, name, kind, mode)
        ps_nopae, ens_nopae = measure(NOPAE_BASE, name, kind, mode)
        orig_mean = prior[name]["orig_mean"]
        orig_ens = prior[name]["orig_ens"]
        rows.append(dict(
            condition=name, kind=kind,
            orig_d_mean=orig_mean, orig_d_ens=orig_ens,
            rerun_c_nopae_mean=float(ps_nopae.mean()), rerun_c_nopae_std=float(ps_nopae.std(ddof=1)),
            rerun_c_nopae_ens=ens_nopae,
            rerun_c_pae_mean=float(ps_pae.mean()), rerun_c_pae_std=float(ps_pae.std(ddof=1)),
            rerun_c_pae_ens=ens_pae,
            delta_mean=float(ps_pae.mean() - ps_nopae.mean()),
            delta_ens=float(ens_pae - ens_nopae),
        ))
        print(f"{name:24s} orig={orig_mean:.4f} | c_noPAE={ps_nopae.mean():.4f}±{ps_nopae.std(ddof=1):.4f} "
              f"| c_PAE={ps_pae.mean():.4f}±{ps_pae.std(ddof=1):.4f} | Δ={ps_pae.mean()-ps_nopae.mean():+.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(PAE_BASE / "comparison_3way.csv", index=False)
    json.dump(rows, open(PAE_BASE / "comparison_3way.json", "w"), indent=2)
    print(f"\nWrote {PAE_BASE / 'comparison_3way.csv'}")


if __name__ == "__main__":
    main()
