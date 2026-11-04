#!/usr/bin/env python
"""
aggregate_and_compare.py
=========================================================================
THIS SCRIPT WAS WRITTEN FOR THIS RERUN. IT IS NOT PART OF ANY KOUROSH REPO
(not AF3-QuantumTunneling-XGB, not boltz). See README_added_by_us.md in
this folder for exactly what it does and does not compute, and why.

It reads ONLY the unmodified `af2-3_pair_classifier_w_shap_c.py` output
files already on disk under <condition>/hundred_seed_loop/seed_<N>/
(cv_predictions.csv, predictions.csv) -- nothing here re-runs or touches
the classifier. It replaces multiseed_wrapper.py's aggregation role (that
script is also not part of any repo -- see AUDIT.md) with a fresh,
independently-written implementation, then compares against the original
run's own recorded summary numbers and flags per the stop-conditions given:
  - AUC or recovery rate differs from the original by more than 0.01
    (absolute, i.e. 1 percentage point for recovery), or
  - a conclusion changes sign (specifically: the direction of the QT-2D /
    QT-3D effect on within-MED4 CV AUC vs. Boltz-only).

Usage:
  python aggregate_and_compare.py
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BASE = Path("/share/work/sarah/xgb_shap_rerun_20260923")

# -------------------------------------------------------------------------
# Manifest: condition name, type, and the ORIGINAL run's own recorded numbers
# (re-read fresh from /share/work/sarah/xgb_runs/.../*.json during this
# comparison -- not retyped from memory). "orig_source" is the exact file.
# -------------------------------------------------------------------------
XR = "/share/work/sarah/xgb_runs"
CONDITIONS = [
    dict(name="01_within_MED4_Boltz", kind="internal_cv_auc",
         orig_mean=0.7112680757342629, orig_std=0.0050849532731026305, orig_ens=0.7226387508340029,
         orig_source=f"{XR}/med4_qt_compare/med4_qt_comparison_summary.json [Boltz]"),
    dict(name="02_within_MED4_QT2D", kind="internal_cv_auc",
         orig_mean=0.6975375726773874, orig_std=0.005711513962029621, orig_ens=0.7102350866682099,
         orig_source=f"{XR}/med4_qt_compare/med4_qt_comparison_summary.json [Boltz+QT-2D]"),
    dict(name="03_within_MED4_QT3D", kind="internal_cv_auc",
         orig_mean=0.6983345389496332, orig_std=0.005468351276605791, orig_ens=0.711318439291404,
         orig_source=f"{XR}/med4_qt_compare/med4_qt_comparison_summary.json [Boltz+QT-3D]"),
    dict(name="04_yeriA_cv", kind="internal_cv_auc",
         orig_mean=0.6902280232915543, orig_std=0.0039260258989604465, orig_ens=0.6980610293364298,
         orig_source=f"{XR}/yeri_condA_cv_multiseed_100/aggregate/med4_cv_3panel_summary.json"),
    dict(name="05_yeriA_to_MED4", kind="cross_species_auc",
         orig_mean=0.6599835752508817, orig_std=0.0014990681105476937, orig_ens=0.6607753162402472,
         orig_source=f"{XR}/yeri_condA_to_MED4_multiseed_100/aggregate/yeri_to_med4_summary.json"),
    dict(name="06_yeriA_to_17K", kind="recovery_rate", threshold_mode="fixed_0.5",
         orig_mean=0.3971937313607392, orig_std=0.0025280434864720534, orig_ens=0.39734518449213496,
         orig_source=f"{XR}/yeri_condA_to_17K_multiseed_100/aggregate/yeri_to_17k_summary.json"),
    dict(name="07_yeriA_to_P95", kind="recovery_rate", threshold_mode="fixed_0.5",
         orig_mean=0.4102126929674099, orig_std=0.003998529493324928, orig_ens=0.40926243567753,
         orig_source=f"{XR}/yeri_condA_to_P95_multiseed_100/aggregate/yeri_to_p95_summary.json"),
    dict(name="08_yeriB_cv", kind="internal_cv_auc",
         orig_mean=0.6933044542883857, orig_std=0.003937076061874251, orig_ens=0.700779343686575,
         orig_source=f"{XR}/yeri_condB_cv_multiseed_100/aggregate/med4_cv_3panel_summary.json"),
    dict(name="09_yeriB_to_MED4", kind="cross_species_auc",
         orig_mean=0.6546629267030678, orig_std=0.0015809374944077239, orig_ens=0.6553917430318215,
         orig_source=f"{XR}/yeri_condB_to_MED4_multiseed_100/aggregate/yeri_to_med4_summary.json"),
    dict(name="10_yeriB_to_17K", kind="recovery_rate", threshold_mode="fixed_0.5",
         orig_mean=0.42409098883106255, orig_std=0.0021760686420471873, orig_ens=0.42453657680837376,
         orig_source=f"{XR}/yeri_condB_to_17K_multiseed_100/aggregate/yeri_to_17k_summary.json"),
    dict(name="11_yeriB_to_P95", kind="recovery_rate", threshold_mode="fixed_0.5",
         orig_mean=0.4314408233276157, orig_std=0.0037291819523027473, orig_ens=0.4312178387650086,
         orig_source=f"{XR}/yeri_condB_to_P95_multiseed_100/aggregate/yeri_to_p95_summary.json"),
    dict(name="12_yeriA_QT2D_to_MED4", kind="cross_species_auc",
         orig_mean=0.6651320107297013, orig_std=0.0015533596362558564, orig_ens=0.666362284010294,
         orig_source=f"{XR}/yeri_condA_QT2D_to_MED4_multiseed_100/aggregate/yeri_to_med4_summary.json"),
    dict(name="13_MED4trained_to_17K", kind="recovery_rate", threshold_mode="per_seed_youden",
         orig_mean=0.5016314835389742, orig_std=0.04026036474806977, orig_ens=0.5019004736565114,
         orig_source=f"{XR}/med4_fulltrain_multiseed_100/aggregate_MED4_lowconf/med4_lowconf_scoredist_summary.json"),
]

AUC_TOL = 0.01
REC_TOL = 0.01  # 1 percentage point, same numeric scale (fraction)


def load_internal_cv_auc(cdir: Path):
    files = sorted(glob.glob(str(cdir / "seed_*" / "cv_predictions.csv")))
    assert len(files) == 100, f"{cdir}: expected 100 cv_predictions.csv, found {len(files)}"
    per_seed = []
    frames = []
    for f in files:
        seed = int(Path(f).parent.name.split("_")[1])
        df = pd.read_csv(f)[["RowID_train", "Label", "OOF_Prob"]]
        per_seed.append(roc_auc_score(df["Label"], df["OOF_Prob"]))
        df["seed"] = seed
        frames.append(df)
    per_seed = np.array(per_seed)
    allc = pd.concat(frames, ignore_index=True)
    agg = allc.groupby("RowID_train").agg(Label=("Label", "first"), ens=("OOF_Prob", "mean")).reset_index()
    ens_auc = roc_auc_score(agg["Label"], agg["ens"])
    return per_seed, ens_auc


def load_cross_species_auc(cdir: Path):
    files = sorted(glob.glob(str(cdir / "seed_*" / "predictions.csv")))
    assert len(files) == 100, f"{cdir}: expected 100 predictions.csv, found {len(files)}"
    per_seed = []
    frames = []
    for f in files:
        seed = int(Path(f).parent.name.split("_")[1])
        df = pd.read_csv(f)
        idcol = "Interaction" if "Interaction" in df.columns else df.columns[0]
        df = df[[idcol, "Label", "Pred_Prob"]].rename(columns={idcol: "id"})
        per_seed.append(roc_auc_score(df["Label"], df["Pred_Prob"]))
        df["seed"] = seed
        frames.append(df)
    per_seed = np.array(per_seed)
    allc = pd.concat(frames, ignore_index=True)
    agg = allc.groupby("id").agg(Label=("Label", "first"), ens=("Pred_Prob", "mean")).reset_index()
    ens_auc = roc_auc_score(agg["Label"], agg["ens"])
    return per_seed, ens_auc


def load_recovery_rate(cdir: Path, threshold_mode: str):
    files = sorted(glob.glob(str(cdir / "seed_*" / "predictions.csv")))
    assert len(files) == 100, f"{cdir}: expected 100 predictions.csv, found {len(files)}"
    per_seed = []
    frames = []
    thr_per_seed = []
    for f in files:
        seed = int(Path(f).parent.name.split("_")[1])
        df = pd.read_csv(f)
        idcol = "Interaction" if "Interaction" in df.columns else ("pair_id" if "pair_id" in df.columns else df.columns[0])
        thr = 0.5 if threshold_mode == "fixed_0.5" else float(df["Decision_Threshold"].iloc[0])
        thr_per_seed.append(thr)
        per_seed.append(float((df["Pred_Prob"] >= thr).mean()))
        frames.append(df[[idcol, "Pred_Prob"]].rename(columns={idcol: "id"}).assign(seed=seed))
    per_seed = np.array(per_seed)
    allc = pd.concat(frames, ignore_index=True)
    agg = allc.groupby("id").agg(ens=("Pred_Prob", "mean")).reset_index()
    ens_thr = 0.5 if threshold_mode == "fixed_0.5" else float(np.mean(thr_per_seed))
    ens_rate = float((agg["ens"] >= ens_thr).mean())
    return per_seed, ens_rate, ens_thr


def main():
    results = {}
    rows = []
    for c in CONDITIONS:
        cdir = BASE / c["name"] / "hundred_seed_loop"
        if c["kind"] == "internal_cv_auc":
            per_seed, ens = load_internal_cv_auc(cdir)
        elif c["kind"] == "cross_species_auc":
            per_seed, ens = load_cross_species_auc(cdir)
        else:
            per_seed, ens, ens_thr = load_recovery_rate(cdir, c["threshold_mode"])

        new_mean, new_std = float(per_seed.mean()), float(per_seed.std(ddof=1))
        d_mean = new_mean - c["orig_mean"]
        d_ens = ens - c["orig_ens"]
        tol = AUC_TOL if c["kind"] != "recovery_rate" else REC_TOL
        flag = abs(d_mean) > tol or abs(d_ens) > tol

        results[c["name"]] = dict(kind=c["kind"], new_mean=new_mean, new_std=new_std, new_ens=ens,
                                  orig_mean=c["orig_mean"], orig_std=c["orig_std"], orig_ens=c["orig_ens"],
                                  delta_mean=d_mean, delta_ens=d_ens, flagged=flag,
                                  orig_source=c["orig_source"])
        rows.append({**results[c["name"]], "condition": c["name"]})
        print(f"{c['name']:26s} [{c['kind']:18s}] new={new_mean:.4f}±{new_std:.4f} (ens {ens:.4f})  "
              f"orig={c['orig_mean']:.4f}±{c['orig_std']:.4f} (ens {c['orig_ens']:.4f})  "
              f"Δmean={d_mean:+.4f} Δens={d_ens:+.4f}  {'FLAGGED' if flag else 'ok'}")

    # ---- conclusion-direction check: QT-2D / QT-3D effect on within-MED4 CV ----
    orig_delta_qt2d = CONDITIONS[1]["orig_mean"] - CONDITIONS[0]["orig_mean"]
    orig_delta_qt3d = CONDITIONS[2]["orig_mean"] - CONDITIONS[0]["orig_mean"]
    new_delta_qt2d = results["02_within_MED4_QT2D"]["new_mean"] - results["01_within_MED4_Boltz"]["new_mean"]
    new_delta_qt3d = results["03_within_MED4_QT3D"]["new_mean"] - results["01_within_MED4_Boltz"]["new_mean"]
    direction_flip_qt2d = (orig_delta_qt2d > 0) != (new_delta_qt2d > 0)
    direction_flip_qt3d = (orig_delta_qt3d > 0) != (new_delta_qt3d > 0)

    print("\n=== QT effect direction check ===")
    print(f"QT-2D vs Boltz:  orig Δ={orig_delta_qt2d:+.4f}  new Δ={new_delta_qt2d:+.4f}  "
          f"{'DIRECTION FLIPPED -- STOP' if direction_flip_qt2d else 'same direction'}")
    print(f"QT-3D vs Boltz:  orig Δ={orig_delta_qt3d:+.4f}  new Δ={new_delta_qt3d:+.4f}  "
          f"{'DIRECTION FLIPPED -- STOP' if direction_flip_qt3d else 'same direction'}")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(BASE / "comparison_vs_original.csv", index=False)
    summary = dict(conditions=results,
                  qt_direction_check=dict(orig_delta_qt2d=orig_delta_qt2d, new_delta_qt2d=new_delta_qt2d,
                                          direction_flip_qt2d=direction_flip_qt2d,
                                          orig_delta_qt3d=orig_delta_qt3d, new_delta_qt3d=new_delta_qt3d,
                                          direction_flip_qt3d=direction_flip_qt3d),
                  any_flagged=any(r["flagged"] for r in results.values()) or direction_flip_qt2d or direction_flip_qt3d)
    json.dump(summary, open(BASE / "comparison_vs_original.json", "w"), indent=2)
    print(f"\nWrote {BASE / 'comparison_vs_original.csv'}")
    print(f"Wrote {BASE / 'comparison_vs_original.json'}")
    print(f"\n{'STOP: something is flagged, see above.' if summary['any_flagged'] else 'Nothing flagged: all within tolerance, no conclusion flipped.'}")


if __name__ == "__main__":
    main()
