#!/usr/bin/env python
"""
build_input_tables.py -- rebuild the classifier input tables in data/{yeri,med4,global_screen}/ from the
per-pair Boltz-2 summaries in data/upstream/.

Written 2026-11-04 to document a step that was originally done without a saved script. It reproduces every
existing input table byte for byte (run with --check).

Rules (each one verified by the byte-for-byte check):
  YeRI (data/yeri/YeRI_{PRS,RRS_OD,RRS_train}.csv)
    - 20 non-PAE features: data/upstream/YeRI_full_summary.csv (scripts/01_extract/boltz_to_af3_summary.py on the
      5,615 YeRI handover structures; PAE matrices were not on this machine, so its PAE columns are empty).
    - 5 PAE features: data/upstream/yeri_handover_boltz_summary.csv (same summary, computed where the PAE matrices
      are). Its Interaction IDs carry a doubled prefix (pair_0001_pair_0001_...), which is removed; 23 pairs appear
      more than once, and the row whose 20 non-PAE values equal ours is used (exactly one matches in every case).
    - Split by set_name in data/upstream/yeri_handover_pairs.tsv: positives -> PRS (Label 1), neg_heldout ->
      RRS_OD (condition A negatives, Label 0), neg_train -> RRS_train (condition B negatives, Label 0).
      Row order = order in YeRI_full_summary.csv.
    - _dummy_pred.csv: first 20 rows of YeRI_RRS_OD without Label and with empty PAE columns (the classifier needs a
      --pred_csv; used only by the internal-CV conditions, its predictions are not used).
  MED4 (data/med4/)
    - MED4_PRS_train.csv: data/upstream/MED4_PRS_Boltz_summary_fresh.csv + Label 1.
    - MED4_RRS_train.csv: no stored upstream summary; rebuilt by `extract` (boltz_to_af3_summary.py on the 1,084
      MED4 RRS structure folders) + Label 0. Not part of `assemble`; see README.
    - MED4_1084_pred_with_truth.csv: MED4_PRS_train + MED4_RRS_train concatenated (labelled transfer test set).
    - low_conf_17101.csv (17K, low-confidence MED4 set): rows of FINAL_all_17116_rows_with_af3_metrics.csv with
      is_representative == True (drops 15 duplicate rows of the CAE19276|CAE19857 paralog pair).
  Global screen (data/global_screen/)
    - global_screen_boltz_all_25feat.csv: global_screen_p995_summary.csv without Category, N_Chains, Total_Length.
    - global_screen_boltz_noCAP16453_25feat.csv: the above without rows whose Interaction contains CAP16453.

usage (env: requirements.txt, i.e. xgb_env_repo_c; pandas 2.3.3):
    python build_input_tables.py assemble --out OUTDIR            # writes all tables except MED4_RRS_train
    python build_input_tables.py med4_rrs --summary RRS_SUMMARY --out OUTDIR   # RRS table from an extracted summary
    python build_input_tables.py check --out OUTDIR                 # byte-compare OUTDIR against data/
"""
import argparse
import filecmp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
UP = REPO / "data" / "upstream"
LEGACY = ["Category", "N_Chains", "Total_Length"]
YERI_SETS = [("YeRI_PRS", "positives", 1), ("YeRI_RRS_OD", "neg_heldout", 0), ("YeRI_RRS_train", "neg_train", 0)]
TARGETS = {  # rebuilt file -> existing file in data/
    "yeri/YeRI_PRS.csv": "yeri/YeRI_PRS.csv",
    "yeri/YeRI_RRS_OD.csv": "yeri/YeRI_RRS_OD.csv",
    "yeri/YeRI_RRS_train.csv": "yeri/YeRI_RRS_train.csv",
    "yeri/_dummy_pred.csv": "yeri/_dummy_pred.csv",
    "med4/MED4_PRS_train.csv": "med4/MED4_PRS_train.csv",
    "med4/MED4_RRS_train.csv": "med4/MED4_RRS_train.csv",
    "med4/MED4_1084_pred_with_truth.csv": "med4/MED4_1084_pred_with_truth.csv",
    "med4/low_conf_17101.csv": "med4/low_conf_17101.csv",
    "global_screen/global_screen_boltz_all_25feat.csv": "global_screen/global_screen_boltz_all_25feat.csv",
    "global_screen/global_screen_boltz_noCAP16453_25feat.csv": "global_screen/global_screen_boltz_noCAP16453_25feat.csv",
}


def write(df, out, name):
    p = out / name
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    print(f"wrote {name}: {len(df)} rows")


def yeri(out):
    full = pd.read_csv(UP / "YeRI_full_summary.csv")
    hs = pd.read_csv(UP / "yeri_handover_boltz_summary.csv")
    sets = pd.read_csv(UP / "yeri_handover_pairs.tsv", sep="\t").set_index("pair_id").set_name
    pae = [c for c in full.columns if c.endswith("_PAE")]
    nonpae = [c for c in full.columns if c != "Interaction" and c not in pae]
    hs["Interaction"] = hs.Interaction.str.replace(r"^pair_\d{4}_(?=pair_)", "", regex=True)
    ours = full.set_index("Interaction")
    hs = hs[hs.Interaction.isin(ours.index)].copy()
    hs["_diff"] = np.abs(hs[nonpae].values - ours.loc[hs.Interaction, nonpae].values).max(axis=1)
    match = hs[hs._diff == 0]
    assert match.Interaction.is_unique and set(match.Interaction) == set(ours.index), "handover PAE: not exactly one matching row per pair"
    match = match.set_index("Interaction")
    for name, set_name, label in YERI_SETS:
        t = full[full.Interaction.map(sets) == set_name].copy()
        t.insert(1, "Label", label)
        if name == "YeRI_RRS_OD":
            write(t.head(20).drop(columns="Label"), out, "yeri/_dummy_pred.csv")  # dummy keeps the empty PAE columns
        t[pae] = match.loc[t.Interaction, pae].values
        write(t, out, f"yeri/{name}.csv")


def med4_and_screens(out):
    prs = pd.read_csv(UP / "MED4_PRS_Boltz_summary_fresh.csv")
    prs.insert(1, "Label", 1)
    write(prs, out, "med4/MED4_PRS_train.csv")
    rrs_path = out / "med4/MED4_RRS_train.csv"
    rrs = pd.read_csv(rrs_path if rrs_path.exists() else REPO / "data/med4/MED4_RRS_train.csv")
    print(f"  (pred_with_truth uses RRS table {rrs_path if rrs_path.exists() else 'data/med4/MED4_RRS_train.csv'})")
    write(pd.concat([prs, rrs]), out, "med4/MED4_1084_pred_with_truth.csv")
    f17 = pd.read_csv(UP / "FINAL_all_17116_rows_with_af3_metrics.csv")
    write(f17[f17.is_representative], out, "med4/low_conf_17101.csv")
    gs = pd.read_csv(UP / "global_screen_p995_summary.csv").drop(columns=LEGACY)
    write(gs, out, "global_screen/global_screen_boltz_all_25feat.csv")
    write(gs[~gs.Interaction.str.contains("CAP16453")], out, "global_screen/global_screen_boltz_noCAP16453_25feat.csv")


def med4_rrs(summary, out):
    t = pd.read_csv(summary)
    t.insert(1, "Label", 0)
    write(t, out, "med4/MED4_RRS_train.csv")


def check(out):
    bad = 0
    for new, old in TARGETS.items():
        a, b = out / new, REPO / "data" / old
        if not a.exists():
            print(f"MISSING  {new}"); bad += 1; continue
        same = filecmp.cmp(a, b, shallow=False)
        print(f"{'IDENTICAL' if same else 'DIFFERENT'}  {new}"); bad += not same
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["assemble", "med4_rrs", "check"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--summary", type=Path, help="med4_rrs: boltz_to_af3_summary.py output for the MED4 RRS structures")
    a = ap.parse_args()
    if a.mode == "assemble":
        yeri(a.out); med4_and_screens(a.out)
    elif a.mode == "med4_rrs":
        med4_rrs(a.summary, a.out)
    else:
        sys.exit(1 if check(a.out) else 0)
