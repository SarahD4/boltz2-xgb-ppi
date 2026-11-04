#!/usr/bin/env python
"""
aggregate_globalscreen.py
=========================================================================
WRITTEN FOR THIS TASK. NOT PART OF ANY KOUROSH REPO.
Same conventions as the other aggregation scripts in this project
(see xgb_shap_rerun_20260923/README_added_by_us.md).

Reads the 100 seed `predictions.csv` files produced by the UNMODIFIED
af2-3_pair_classifier_w_shap_c.py for each of 3 training sets, all scored
against global_screen_boltz_all_25feat.csv (3,452 pairs).

Reports recovery rate (fraction of pairs called positive) at TWO thresholds:
  (a) fixed 0.50                      -- our choice, comparable across models
                                         only when their own thresholds are
                                         near 0.50 (see AUDIT.md Addendum 4)
  (b) each seed's own Decision_Threshold -- the repo script's own mean-per-seed
                                         Youden value (af2-3_..._c.py line 476)
Both as per-seed mean +/- SD across 100 seeds, and as an ensemble (mean
probability per pair across seeds, then thresholded).

Subsets, all computed from the SAME predictions (so identical models):
  - all             3,452
  - noCAP16453      2,075  (Interactions listed in the noCAP16453 input file)
  - MED4-trained only, additionally:
      held-out      pairs NOT in MED4 PRS-or-RRS training (3,148 / 1,878)
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("/share/work/sarah/xgb_globalscreen_20260924")
GS = Path("/share/work/sarah/Boltz/global screen")

def load_preds(name):
    files = sorted(glob.glob(str(BASE / name / "hundred_seed_loop" / "seed_*" / "predictions.csv")))
    assert len(files) == 100, f"{name}: {len(files)} files"
    frames, thrs = [], []
    for f in files:
        seed = int(Path(f).parent.name.split("_")[1])
        df = pd.read_csv(f)[["Interaction", "Pred_Prob", "Decision_Threshold"]]
        thrs.append(float(df["Decision_Threshold"].iloc[0]))
        frames.append(df.assign(seed=seed))
    return pd.concat(frames, ignore_index=True), np.array(thrs)

def recovery(allp, thrs, keep=None):
    """keep = set of Interaction strings, or None for all."""
    d = allp if keep is None else allp[allp.Interaction.isin(keep)]
    n_pairs = d.Interaction.nunique()
    # per-seed
    r05, ryj = [], []
    for seed, g in d.groupby("seed"):
        t = float(g["Decision_Threshold"].iloc[0])
        r05.append(float((g.Pred_Prob >= 0.5).mean()))
        ryj.append(float((g.Pred_Prob >= t).mean()))
    r05, ryj = np.array(r05), np.array(ryj)
    # ensemble
    ens = d.groupby("Interaction").Pred_Prob.mean()
    return dict(n_pairs=n_pairs,
                r05_mean=r05.mean(), r05_sd=r05.std(ddof=1), r05_ens=float((ens >= 0.5).mean()),
                ryj_mean=ryj.mean(), ryj_sd=ryj.std(ddof=1), ryj_ens=float((ens >= thrs.mean()).mean()),
                thr_mean=thrs.mean(), thr_sd=thrs.std(ddof=1))

def main():
    no_cap = set(pd.read_csv(GS / "global_screen_boltz_noCAP16453_25feat.csv").Interaction)
    flags = pd.read_csv(GS / "overlap_flags_all.csv")
    held_out = set(flags.loc[~flags.in_med4_train, "Interaction"])
    held_out_nocap = held_out & no_cap

    rows = []
    for name in ["MED4trained", "YeRI_condA", "YeRI_condB"]:
        allp, thrs = load_preds(name)
        subsets = [("all (3452)", None), ("noCAP16453 (2075)", no_cap)]
        if name == "MED4trained":
            subsets += [("all, held-out (3148)", held_out),
                        ("noCAP16453, held-out (1878)", held_out_nocap)]
        for label, keep in subsets:
            r = recovery(allp, thrs, keep)
            rows.append(dict(training_set=name, subset=label, **r))
            print(f"{name:12s} {label:30s} n={r['n_pairs']:5d} | "
                  f"@0.50 {r['r05_mean']*100:6.2f}±{r['r05_sd']*100:4.2f}% ens {r['r05_ens']*100:6.2f}% | "
                  f"@Youden {r['ryj_mean']*100:6.2f}±{r['ryj_sd']*100:4.2f}% ens {r['ryj_ens']*100:6.2f}% | "
                  f"thr {r['thr_mean']:.4f}±{r['thr_sd']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(BASE / "globalscreen_recovery.csv", index=False)
    json.dump(rows, open(BASE / "globalscreen_recovery.json", "w"), indent=2)
    print(f"\nWrote {BASE/'globalscreen_recovery.csv'}")

if __name__ == "__main__":
    main()
