#!/usr/bin/env python
"""
make_representative_figures.py  --  ADDED BY US, NOT IN THE REPO.

Read-only over existing 100-seed results (xgb_shap_rerun_20260923/,
xgb_shap_rerun_with_PAE_20260923/, xgb_globalscreen_20260924/). Reruns nothing; never writes into the
seed_<N>/ or shap_seed42/ folders.

Stages (run one at a time):
  --stage 1 [--global_screen]  Seed-42 typicality check -> stage1_seed42_check[_globalscreen].csv
  --stage 2 [--global_screen]  Per-condition aggregated figures -> <condition>/aggregated/
  --stage 3panel               3-panel figure per condition (incl. QT 02/03/12, supplementary)
  --stage 3                    Summary figures for slides -> summary_figures/
  --stage package              Copies + INDEX/README/contact sheet/zip -> ../summary_results_figures_ppt/

Keep it light: thread count capped at 4 (another job shares this box).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "4"

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, percentileofscore
from sklearn.metrics import roc_auc_score

BASE = Path("/share/work/sarah")
NOPAE = BASE / "xgb_shap_rerun_20260923"
PAE = BASE / "xgb_shap_rerun_with_PAE_20260923"
OUT = BASE / "xgb_representative_figures_20260924"
# P95 with real PAE (2026-09-24): 07/11 rerun + new 14, target P95_Boltz25_withPAE_summary.csv.
# The earlier P95 runs (PAE missing in target, "provisional") stay in PAE/07_*, PAE/11_*.
P95NEW = BASE / "xgb_p95_withPAE_20260924"

PROVISIONAL = "PAE missing in target set — provisional"

# kind:
#   cv       -> AUC = pooled OOF AUC (cv_predictions.csv); predictions.csv ignored
#               (04/08 used the dummy pred file; 01's is the 17K scoring, reported under 13)
#   cross    -> AUC = roc_auc(Label, Pred_Prob) on the labelled MED4-1084 pred set
#   target   -> single-class target set; AUC = pooled OOF AUC of the training CV,
#               plus recovery rate (Pred_Prob >= 0.50) from predictions.csv
CONDITIONS = [
    dict(key="01", name="01_within_MED4_Boltz", dir=NOPAE / "01_within_MED4_Boltz",
         train="MED4", target="MED4 CV", kind="cv", label="Within-MED4 CV"),
    dict(key="13", name="13_MED4trained_to_17K", dir=NOPAE / "13_MED4trained_to_17K",
         train="MED4", target="17K", kind="target", label="MED4 → 17K"),
    dict(key="04", name="04_yeriA_cv", dir=PAE / "04_yeriA_cv",
         train="YeRI A", target="YeRI A CV", kind="cv", label="YeRI A CV"),
    dict(key="05", name="05_yeriA_to_MED4", dir=PAE / "05_yeriA_to_MED4",
         train="YeRI A", target="MED4-1084", kind="cross", label="YeRI A → MED4-1084"),
    dict(key="06", name="06_yeriA_to_17K", dir=PAE / "06_yeriA_to_17K",
         train="YeRI A", target="17K", kind="target", label="YeRI A → 17K"),
    dict(key="07", name="07_yeriA_to_P95", dir=P95NEW / "07_yeriA_to_P95", shap_dir=PAE / "04_yeriA_cv/shap_seed42",
         train="YeRI A", target="P95", kind="target", label="YeRI A → P95"),
    dict(key="08", name="08_yeriB_cv", dir=PAE / "08_yeriB_cv",
         train="YeRI B", target="YeRI B CV", kind="cv", label="YeRI B CV"),
    dict(key="09", name="09_yeriB_to_MED4", dir=PAE / "09_yeriB_to_MED4",
         train="YeRI B", target="MED4-1084", kind="cross", label="YeRI B → MED4-1084"),
    dict(key="10", name="10_yeriB_to_17K", dir=PAE / "10_yeriB_to_17K",
         train="YeRI B", target="17K", kind="target", label="YeRI B → 17K"),
    dict(key="11", name="11_yeriB_to_P95", dir=P95NEW / "11_yeriB_to_P95", shap_dir=PAE / "08_yeriB_cv/shap_seed42",
         train="YeRI B", target="P95", kind="target", label="YeRI B → P95"),
    dict(key="14", name="14_MED4trained_to_P95", dir=P95NEW / "14_MED4trained_to_P95",
         shap_dir=NOPAE / "01_within_MED4_Boltz/shap_seed42",
         train="MED4", target="P95", kind="target", label="MED4 → P95"),
]

# Global screen (3,452 pairs; unlabelled). kind "global" = single-class target set with subsets.
GSB = BASE / "xgb_globalscreen_20260924"
GS_INPUT = BASE / "Boltz/global screen"
GLOBAL_CONDITIONS = [
    dict(key="GS_M", name="globalscreen_MED4trained", dir=GSB / "MED4trained",
         train="MED4", target="Global screen", kind="global", label="MED4 → global screen"),
    dict(key="GS_A", name="globalscreen_YeRI_condA", dir=GSB / "YeRI_condA",
         train="YeRI A", target="Global screen", kind="global", label="YeRI A → global screen"),
    dict(key="GS_B", name="globalscreen_YeRI_condB", dir=GSB / "YeRI_condB",
         train="YeRI B", target="Global screen", kind="global", label="YeRI B → global screen"),
]


# -------------------- readers --------------------

def seed_dirs(cond):
    d = cond["dir"] / "hundred_seed_loop"
    dirs = sorted((p for p in d.glob("seed_*") if p.is_dir()),
                  key=lambda p: int(p.name.split("_")[1]))
    assert len(dirs) == 100, f"{cond['name']}: expected 100 seeds, found {len(dirs)}"
    return dirs


def seed42_dir(cond):
    """Seed-42 run. For the with-PAE P95 runs no seed-42 run was made: SHAP depends only on the
    training set, so they point (shap_dir) at the seed-42 run with the same training set."""
    return Path(cond.get("shap_dir", cond["dir"] / "shap_seed42")).resolve()


def oof_auc(run_dir):
    cv = pd.read_csv(run_dir / "cv_predictions.csv")
    return roc_auc_score(cv["Label"], cv["OOF_Prob"])


def cross_auc(run_dir):
    p = pd.read_csv(run_dir / "predictions.csv")
    return roc_auc_score(p["Label"], p["Pred_Prob"])


def headline_auc(cond, run_dir):
    return cross_auc(run_dir) if cond["kind"] == "cross" else oof_auc(run_dir)


def recovery(run_dir, thr=0.5):
    p = pd.read_csv(run_dir / "predictions.csv", usecols=["Pred_Prob"])
    return float((p["Pred_Prob"] >= thr).mean())


def perm_importance(run_dir):
    return pd.read_csv(run_dir / "feature_importance_perm.csv").set_index("feature")["importance_mean"]


def pair_key(s):
    """Order-free pair identity: the set of ORF ids, ignoring 'pair' and numeric indices."""
    return frozenset(t for t in s.split("_") if t != "pair" and not t.isdigit())


def global_subsets(cond, interactions):
    """Boolean masks over the global-screen rows, in predictions.csv order."""
    inter = pd.Series(interactions)
    nocap = set(pd.read_csv(GS_INPUT / "global_screen_boltz_noCAP16453_25feat.csv", usecols=["Interaction"])["Interaction"])
    subs = {"all": np.ones(len(inter), bool), "noCAP16453": inter.isin(nocap).values}
    if cond["train"] == "MED4":
        mi = BASE / "xgb_runs/med4_inputs"
        train_keys = set(map(pair_key, pd.concat(
            [pd.read_csv(mi / f, usecols=["Interaction"]) for f in ("MED4_PRS_train.csv", "MED4_RRS_train.csv")]
        )["Interaction"]))
        held = ~inter.map(lambda s: pair_key(s) in train_keys).values
        subs["all, held-out"] = held
        subs["noCAP16453, held-out"] = held & subs["noCAP16453"]
    return subs


def load_global_scores(cond, dirs):
    """S (pairs x seeds), per-seed Decision_Threshold, Interaction list."""
    frames = [pd.read_csv(d / "predictions.csv", usecols=["Interaction", "Pred_Prob", "Decision_Threshold"]) for d in dirs]
    ref = frames[0]["Interaction"]
    for f in frames[1:]:
        assert f["Interaction"].equals(ref), f"{cond['name']}: row order differs"
    S = np.column_stack([f["Pred_Prob"].values for f in frames])
    thr = np.array([f["Decision_Threshold"].iloc[0] for f in frames])
    assert np.allclose(thr, cv_thresholds(dirs)), "Decision_Threshold != metrics_oof thr_mean"
    return S, thr, ref.tolist()


def global_recovery_table(cond, dirs):
    S, thr, inter = load_global_scores(cond, dirs)
    rows = []
    for sub, m in global_subsets(cond, inter).items():
        r05 = (S[m] >= 0.5).mean(0) * 100
        ryj = (S[m] >= thr[None, :]).mean(0) * 100
        rows.append(dict(condition=cond["name"], training_set=cond["train"], subset=sub, n_pairs=int(m.sum()),
                         rec050_mean=r05.mean(), rec050_sd=r05.std(ddof=1),
                         rec_youden_mean=ryj.mean(), rec_youden_sd=ryj.std(ddof=1),
                         youden_thr_mean=thr.mean(), youden_thr_sd=thr.std(ddof=1), n_seeds=S.shape[1]))
    return rows


# -------------------- stage 1 --------------------

def stage1(conds=None, out_name="stage1_seed42_check.csv"):
    conds = CONDITIONS if conds is None else conds
    rows = []
    for cond in conds:
        dirs = seed_dirs(cond)
        s42 = seed42_dir(cond)

        aucs = np.array([headline_auc(cond, d) for d in dirs])
        a42 = headline_auc(cond, s42)
        pct = percentileofscore(aucs, a42, kind="mean")

        imp = pd.concat([perm_importance(d) for d in dirs], axis=1)
        mean_imp = imp.mean(axis=1)
        imp42 = perm_importance(s42).reindex(mean_imp.index)
        assert imp42.notna().all(), f"{cond['name']}: seed-42 feature set differs"
        rho = spearmanr(imp42.values, mean_imp.values).statistic

        top_all = list(mean_imp.sort_values(ascending=False).index[:5])
        top_42 = list(imp42.sort_values(ascending=False).index[:5])

        row = dict(
            condition=cond["name"], label=cond["label"], kind=cond["kind"],
            auc_metric=("cross-species AUC (Pred_Prob vs MED4 Label)" if cond["kind"] == "cross"
                        else "pooled OOF AUC (training CV)"),
            seed_range=f"{dirs[0].name.split('_')[1]}-{dirs[-1].name.split('_')[1]}",
            auc_100_mean=aucs.mean(), auc_100_sd=aucs.std(ddof=1),
            auc_100_p10=np.percentile(aucs, 10), auc_100_p90=np.percentile(aucs, 90),
            auc_seed42=a42, auc_seed42_percentile=pct,
            perm_spearman_seed42_vs_mean=rho,
            top5_100seed=";".join(top_all), top5_seed42=";".join(top_42),
            top5_same_set=set(top_all) == set(top_42),
            top5_same_order=top_all == top_42,
            top5_overlap=len(set(top_all) & set(top_42)),
        )
        if cond["kind"] in ("target", "global"):
            rec = np.array([recovery(d) for d in dirs])
            r42 = recovery(s42)
            row.update(recovery050_100_mean=rec.mean(), recovery050_100_sd=rec.std(ddof=1),
                       recovery050_seed42=r42,
                       recovery050_seed42_percentile=percentileofscore(rec, r42, kind="mean"))
        flags = []
        if pct < 10 or pct > 90:
            flags.append(f"AUC percentile {pct:.0f}")
        if rho < 0.8:
            flags.append(f"Spearman {rho:.2f} < 0.8")
        row["flag"] = "; ".join(flags)
        row["note"] = PROVISIONAL if cond.get("provisional") else ""
        rows.append(row)
        print(f"{cond['name']}: AUC42={a42:.4f} pct={pct:.0f} rho={rho:.3f} "
              f"top5 overlap={row['top5_overlap']} {row['flag']}", flush=True)

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / out_name, index=False)
    print(f"\nwrote {OUT / out_name}")


def stage1_global():
    stage1(GLOBAL_CONDITIONS, "stage1_seed42_check_globalscreen.csv")
    rows = []
    for cond in GLOBAL_CONDITIONS:
        rows += global_recovery_table(cond, seed_dirs(cond))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "globalscreen_recovery_100seeds.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())
    print(f"wrote {OUT / 'globalscreen_recovery_100seeds.csv'}")


# -------------------- shared figure style --------------------

REPO_PY = BASE / "envs/xgb_env_repo_c/bin/python"      # env the runs used (sklearn 1.1.3)
REPO_CLS = BASE / "repos/AF3-QuantumTunneling-XGB/af2-3_pair_classifier_w_shap_c.py"

# Reference categorical palette, first three slots (validated all-pairs, light mode).
C_POS = "#2a78d6"     # positives / single-class / slot 1
C_NEG = "#eb6834"     # negatives / slot 2
C_3 = "#1baf7a"       # slot 3
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
THR_LABEL = "CV threshold (Youden's J)"
FPR_GRID = np.linspace(0, 1, 501)


def setup_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 14,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
        "figure.titlesize": 16, "figure.titleweight": "bold",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "svg.fonttype": "none",
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt


def subtitle(cond, extra=""):
    parts = [cond["label"]]
    if extra:
        parts.append(extra)
    s = "  |  ".join(parts)
    if cond.get("provisional"):
        s += "\n" + PROVISIONAL
    return s


def finish(fig, ax, title, sub, path_stem, tight=False):
    kw = dict(bbox_inches="tight", pad_inches=0.25) if tight else {}
    if tight:   # no layout engine (SHAP beeswarm's colorbar breaks constrained layout)
        ax.set_title(sub, loc="left", fontsize=12.5, color=INK2, pad=10)
        ax.annotate(title, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 10 + 17 * (1 + sub.count("\n")) + 6), textcoords="offset points",
                    fontsize=16, fontweight="bold", va="bottom", ha="left")
    else:
        fig.suptitle(title, x=0.02, ha="left")
        ax.set_title(sub, loc="left", fontsize=12.5, color=INK2)
    fig.savefig(f"{path_stem}.png", dpi=300, **kw)
    fig.savefig(f"{path_stem}.svg", **kw)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return [f"{path_stem}.png", f"{path_stem}.svg"]


# -------------------- aggregation helpers --------------------

def roc_on_grid(y, s):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    t = np.interp(FPR_GRID, fpr, tpr)
    t[0] = 0.0
    return t


def roc_stack(cond, dirs):
    """Per-seed interpolated TPR + per-seed AUC. 'cross' uses Pred_Prob vs Label."""
    tprs, aucs = [], []
    for d in dirs:
        if cond["kind"] == "cross":
            p = pd.read_csv(d / "predictions.csv", usecols=["Label", "Pred_Prob"])
            y, s = p["Label"].values, p["Pred_Prob"].values
        else:
            cv = pd.read_csv(d / "cv_predictions.csv", usecols=["Label", "OOF_Prob"])
            y, s = cv["Label"].values, cv["OOF_Prob"].values
        tprs.append(roc_on_grid(y, s))
        aucs.append(roc_auc_score(y, s))
    return np.array(tprs), np.array(aucs)


def mean_scores(cond, dirs):
    """Mean score per pair across seeds. Returns df with Interaction, [Label], mean_score, sd_score."""
    if cond["kind"] == "cv":
        frames = [pd.read_csv(d / "cv_predictions.csv",
                              usecols=["RowID_train", "Label", "Interaction", "OOF_Prob"])
                  .set_index("RowID_train") for d in dirs]
        ref = frames[0]
        S = np.column_stack([f.loc[ref.index, "OOF_Prob"].values for f in frames])
        out = ref[["Interaction", "Label"]].copy()
    else:
        hdr = pd.read_csv(dirs[0] / "predictions.csv", nrows=0).columns
        idc = "Interaction" if "Interaction" in hdr else "pair_id"      # 17K file uses pair_id
        cols = [idc, "Pred_Prob"] + (["Label"] if cond["kind"] == "cross" else [])
        frames = [pd.read_csv(d / "predictions.csv", usecols=cols) for d in dirs]
        ref = frames[0]
        for f in frames[1:]:
            assert f[idc].equals(ref[idc]), f"{cond['name']}: row order differs"
        S = np.column_stack([f["Pred_Prob"].values for f in frames])
        out = ref[[c for c in cols if c != "Pred_Prob"]].copy()
    out["mean_score"] = S.mean(axis=1)
    out["sd_score"] = S.std(axis=1, ddof=1)
    return out.reset_index(drop=True), S


def cv_thresholds(dirs):
    import json
    return np.array([json.load(open(d / "metrics_oof.json"))["aggregate"]["thr_mean"] for d in dirs])


# -------------------- SHAP worker (runs under the repo's own env) --------------------

SHAP_WORKER = r'''
import os, sys, importlib.util, joblib, numpy as np
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="4"
cls_path, run_dir, out_npz = sys.argv[1:4]
spec = importlib.util.spec_from_file_location("repo_cls", cls_path)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)   # repo code, used as-is
bundle = joblib.load(os.path.join(run_dir, "model.joblib"))
a = bundle["args"]
train_df, prs, rrs = m.read_training(a["prs_csv"], a["rrs_csv"], a.get("train_csv"))
train_df = train_df.copy().reset_index(drop=True)
fc = m.compute_feature_cols(train_df, prs, rrs, a["feature_mode"], label_col="Label")
assert fc == list(bundle["feature_cols"]), "feature_cols mismatch"
train_df = m.coerce_numeric(train_df, fc)
X = train_df[fc].copy()
pipe = bundle["pipeline"]
pre = pipe.named_steps["pre"]; xgb = pipe.named_steps["clf"].calibrated_classifiers_[0].base_estimator
xgb.set_params(n_jobs=4)
X_mat = pre.transform(X)
assert X_mat.shape[1] == len(fc), f"imputer dropped columns: {X_mat.shape[1]} vs {len(fc)}"
import shap
sv = shap.TreeExplainer(xgb)(X_mat)
np.savez(out_npz, values=sv.values, data=X_mat, base=np.atleast_1d(sv.base_values), features=np.array(fc))
'''


def shap_seed42(cond, outdir):
    """Recompute seed-42 SHAP exactly as _c.py does, verify vs its shap_mean_abs.csv."""
    import subprocess
    npz = outdir / "shap_seed42_values.npz"
    if not npz.exists():
        worker = outdir / "_shap_worker.py"
        worker.write_text(SHAP_WORKER)
        env = dict(os.environ, OMP_NUM_THREADS="4")
        subprocess.run(["taskset", "-c", "0-3", str(REPO_PY), str(worker), str(REPO_CLS),
                        str(seed42_dir(cond)), str(npz)], check=True, env=env)
        worker.unlink()
    z = np.load(npz, allow_pickle=False)
    feats = [str(f) for f in z["features"]]
    mean_abs = pd.Series(np.abs(z["values"]).mean(axis=0), index=feats)
    saved = pd.read_csv(seed42_dir(cond) / "shap_mean_abs.csv").set_index("feature")["mean_abs_shap"]
    diff = (mean_abs - saved.reindex(mean_abs.index)).abs().max()
    assert diff < 1e-4, f"{cond['name']}: recomputed SHAP differs from repo's by {diff}"
    return z, feats, mean_abs.sort_values(ascending=False), diff


# -------------------- stage 2 --------------------

def stage2(conds=None, list_name="stage2_figures.txt"):
    """Per-condition figures. Global-screen conditions skip the ROC (target set unlabelled)."""
    conds = CONDITIONS if conds is None else conds
    plt = setup_style()
    import shap
    written = []
    for cond in conds:
        outdir = OUT / cond["name"] / "aggregated"
        outdir.mkdir(parents=True, exist_ok=True)
        dirs = seed_dirs(cond)
        thr = cv_thresholds(dirs)

        # 1. ROC (not for the global screen) ------------------------------
        if cond["kind"] != "global":
            tprs, aucs = roc_stack(cond, dirs)
            mu, sd = tprs.mean(0), tprs.std(0, ddof=1)
            pd.DataFrame({"fpr": FPR_GRID, "tpr_mean": mu, "tpr_sd": sd}).to_csv(outdir / "roc_mean_curve.csv", index=False)
            pd.DataFrame({"seed": [d.name for d in dirs], "auc": aucs}).to_csv(outdir / "per_seed_auc.csv", index=False)
            fig, ax = plt.subplots(figsize=(7.5, 7), constrained_layout=True)
            ax.fill_between(FPR_GRID, np.clip(mu - sd, 0, 1), np.clip(mu + sd, 0, 1),
                            color=C_POS, alpha=0.22, linewidth=0, label="± 1 SD across seeds")
            ax.plot(FPR_GRID, mu, color=C_POS, lw=2,
                    label=f"Mean ROC, AUC = {aucs.mean():.3f} ± {aucs.std(ddof=1):.3f}")
            ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1, label="Chance")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.set_aspect("equal")
            ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            ax.legend(loc="lower right")
            if cond["kind"] == "cross":
                what = "Scores on MED4-1084 vs true labels"
            elif cond["kind"] == "cv":
                what = "Out-of-fold (5-fold CV)"
            else:
                what = f"Training CV only ({cond['train']}, OOF); target set unlabelled"
            written += finish(fig, ax, "ROC, mean of 100 seeds", subtitle(cond, what), outdir / "roc_mean_100seeds")

        # 2. Score distributions -----------------------------------------
        ms, S = mean_scores(cond, dirs)
        ms.to_csv(outdir / "mean_score_per_pair.csv", index=False)
        lo, hi = ms["mean_score"].quantile([0.001, 0.999])
        pad = 0.05
        bins = np.linspace(max(0, lo - pad), min(1, hi + pad), 51)
        fig, ax = plt.subplots(figsize=(9, 7.5), constrained_layout=True)
        t = thr.mean()
        if "Label" in ms:
            for lab, col, nm in [(1, C_POS, "Positives"), (0, C_NEG, "Negatives")]:
                v = ms.loc[ms["Label"] == lab, "mean_score"]
                ax.hist(v, bins=bins, color=col, alpha=0.35, histtype="stepfilled", linewidth=0)
                ax.hist(v, bins=bins, color=col, histtype="step", linewidth=2,
                        label=f"{nm} (n = {len(v):,}, mean {v.mean():.3f})")
            ax.axvline(t, color=INK, lw=1.8, ls="-", label=f"{THR_LABEL} = {t:.3f}")
            src = "MED4-1084 scores" if cond["kind"] == "cross" else "OOF scores"
        else:
            v = ms["mean_score"]
            ax.hist(v, bins=bins, color=C_POS, alpha=0.75, edgecolor="white", linewidth=0.6,
                    label=f"{cond['target']} pairs (n = {len(v):,}, mean {v.mean():.3f})")
            r50 = (S >= 0.5).mean(0)                 # per-seed recovery, each seed's own scores
            rt = (S >= thr[None, :]).mean(0)         # per-seed recovery at that seed's own CV threshold
            ax.axvline(0.5, color=INK, lw=1.8, ls="--",
                       label=f"0.50: {r50.mean():.1%} ± {r50.std(ddof=1):.1%} of pairs ≥ (per-seed mean ± SD)")
            ax.axvline(t, color=INK, lw=1.8, ls=":",
                       label=f"{THR_LABEL}, mean {t:.3f}: {rt.mean():.1%} ± {rt.std(ddof=1):.1%} ≥")
            src = f"{cond['target']} scores"
        ax.set_xlabel("Mean predicted probability across 100 seeds")
        ax.set_ylabel("Number of pairs")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
        written += finish(fig, ax, "Score distribution, mean per pair over 100 seeds",
                          subtitle(cond, src), outdir / "score_distribution_mean_100seeds")

        # 3. Permutation importance --------------------------------------
        imp = pd.concat([perm_importance(d) for d in dirs], axis=1)
        agg = pd.DataFrame({"mean": imp.mean(1), "sd": imp.std(1, ddof=1)}).sort_values("mean", ascending=False)
        agg.to_csv(outdir / "perm_importance_mean_sd_100seeds.csv", index_label="feature")
        top = agg.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(9, 7.5), constrained_layout=True)
        ax.barh(top.index, top["mean"], xerr=top["sd"], color=C_POS, height=0.7,
                error_kw=dict(ecolor=INK, lw=1.2, capsize=3))
        ax.set_xlabel("Permutation importance (ΔAUC on training set)")
        ax.grid(axis="y", visible=False)
        written += finish(fig, ax, "Permutation importance, mean ± SD over 100 seeds (top 15)",
                          subtitle(cond, f"trained on {cond['train']}"), outdir / "perm_importance_top15_100seeds")

        # 4. SHAP, seed 42 -----------------------------------------------
        z, feats, mean_abs, diff = shap_seed42(cond, outdir)
        mean_abs.to_csv(outdir / "shap_mean_abs_seed42.csv", header=["mean_abs_shap"], index_label="feature")
        ex = shap.Explanation(values=z["values"], data=z["data"], feature_names=feats)
        plt.figure(figsize=(9, 7.5))
        shap.plots.beeswarm(ex, max_display=15, show=False, plot_size=None)
        fig = plt.gcf(); ax = fig.axes[0]
        for a in fig.axes:
            a.tick_params(labelsize=13)
            a.xaxis.label.set_size(14); a.yaxis.label.set_size(14)
        ax.set_xlabel("SHAP value (impact on model output, log-odds)")
        written += finish(fig, ax, "SHAP, representative seed (42)",
                          subtitle(cond, f"trained on {cond['train']}; training-set rows"),
                          outdir / "shap_beeswarm_seed42", tight=True)

        top10 = mean_abs.head(10)[::-1]
        fig, ax = plt.subplots(figsize=(9, 6.5), constrained_layout=True)
        ax.barh(top10.index, top10.values, color=C_POS, height=0.7)
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
        ax.grid(axis="y", visible=False)
        written += finish(fig, ax, "SHAP, representative seed (42)",
                          subtitle(cond, f"mean |SHAP|, top 10; trained on {cond['train']}"),
                          outdir / "shap_mean_abs_top10_seed42")
        print(f"{cond['name']}: done (SHAP max |diff| vs repo = {diff:.1e})", flush=True)

    (OUT / list_name).write_text("\n".join(written) + "\n")
    print(f"\n{len(written)} files; list in {OUT / list_name}")


# -------------------- 3-panel figures --------------------

TRAIN_COLOR = {"MED4": C_POS, "YeRI A": C_NEG, "YeRI B": C_3}   # identity follows training set
TINT_MED4_HELDOUT = "#8db6e8"                                   # lighter MED4 blue = held-out subset

# Supplementary QT conditions (3-panel only). 02/03: predictions.csv used the dummy pred file,
# so only cv_predictions.csv is read. 12: the with-PAE rerun, consistent with 04–11.
QT_CONDITIONS = [
    dict(key="02", name="02_within_MED4_QT2D", dir=NOPAE / "02_within_MED4_QT2D",
         train="MED4", target="MED4 CV", kind="cv", label="Within-MED4 CV · Boltz + QT-2D",
         supplementary=True),
    dict(key="03", name="03_within_MED4_QT3D", dir=NOPAE / "03_within_MED4_QT3D",
         train="MED4", target="MED4 CV", kind="cv", label="Within-MED4 CV · Boltz + QT-3D",
         supplementary=True),
    dict(key="12", name="12_yeriA_QT2D_to_MED4", dir=PAE / "12_yeriA_QT2D_to_MED4",
         train="YeRI A", target="MED4-1084", kind="cross", label="YeRI A → MED4-1084 · Boltz + QT-2D",
         supplementary=True),
]
ALL_CONDITIONS = CONDITIONS + GLOBAL_CONDITIONS + QT_CONDITIONS
BY_KEY = {c["key"]: c for c in ALL_CONDITIONS}


def seed_range(dirs):
    return f"{dirs[0].name.split('_')[1]}–{dirs[-1].name.split('_')[1]}"


def subset_label(sub, n):
    return {"all": "All", "noCAP16453": "noCAP16453", "all, held-out": "All,\nheld-out",
            "noCAP16453, held-out": "noCAP16453,\nheld-out"}[sub] + f"\n(n = {n:,})"


LEG_BELOW = dict(loc="upper left", bbox_to_anchor=(0, -0.16), fontsize=12, ncol=1)


def threepanel(cond, plt):
    from sklearn.metrics import roc_curve
    from matplotlib.patches import Patch
    dirs = seed_dirs(cond)
    thr = cv_thresholds(dirs)
    col = TRAIN_COLOR[cond["train"]]
    prov = cond.get("provisional", False)
    ms, S = mean_scores(cond, dirs)
    n = len(ms)
    fig, axes = plt.subplots(1, 3, figsize=(21, 7), constrained_layout=True)
    a1, a2, a3 = axes
    for ax in axes:
        ax.set_box_aspect(0.85)

    if cond["kind"] in ("cv", "cross"):
        y = ms["Label"].values
        assert set(np.unique(y)) == {0, 1}, f"{cond['name']}: labels missing"
        aucs = np.array([roc_auc_score(y, S[:, j]) for j in range(S.shape[1])])
        ens_auc = roc_auc_score(y, ms["mean_score"])
        npos, nneg = int(y.sum()), int((1 - y).sum())
        pos_nm, neg_nm = ("MED4 PRS", "MED4 RRS") if (cond["train"] == "MED4" or cond["kind"] == "cross") \
            else ("YeRI PRS", "YeRI RRS")
        # (1) per-seed AUC
        m, sd = aucs.mean(), aucs.std(ddof=1)
        a1.axvspan(m - sd, m + sd, color=INK, alpha=0.07, lw=0, label="± 1 SD")
        a1.hist(aucs, bins=20, color=col, edgecolor="white", linewidth=0.8)
        a1.axvline(m, color=INK, ls="--", lw=1.8, label=f"Mean {m:.4f} ± {sd:.4f}")
        a1.set_xlabel("AUC"); a1.set_ylabel("Number of seeds")
        a1.set_title(("Per-seed pooled-OOF AUC" if cond["kind"] == "cv" else "Per-seed AUC on MED4-1084")
                     + " (100 seeds)", loc="left")
        a1.legend(**LEG_BELOW)
        # (2) ensemble ROC
        fpr, tpr, _ = roc_curve(y, ms["mean_score"])
        a2.plot(fpr, tpr, color=col, lw=2.4, label=f"Ensemble AUC = {ens_auc:.3f}")
        a2.plot([0, 1], [0, 1], ls=":", color=INK2, lw=1.2, label="Chance")
        a2.set_xlim(0, 1); a2.set_ylim(0, 1)
        a2.set_xlabel("False positive rate"); a2.set_ylabel("True positive rate")
        a2.set_title(f"Ensemble ROC (mean score per pair, n = {n:,})", loc="left")
        a2.legend(loc="lower right")
        # (3) ensemble score distribution by class
        bins = np.linspace(0, 1, 41)
        for lab, c, nm in [(1, C_POS, pos_nm), (0, C_NEG, neg_nm)]:
            v = ms.loc[ms["Label"] == lab, "mean_score"]
            a3.hist(v, bins=bins, color=c, alpha=0.35, histtype="stepfilled", lw=0)
            a3.hist(v, bins=bins, color=c, histtype="step", lw=2, label=f"{nm} (n = {len(v):,})")
        a3.axvline(thr.mean(), color=INK, ls="--", lw=1.8,
                   label=f"{THR_LABEL}\n{thr.mean():.3f} ± {thr.std(ddof=1):.3f} (mean per-seed)")
        a3.set_xlabel("Ensemble P(interaction)"); a3.set_ylabel("Number of pairs")
        a3.set_title("Ensemble score distribution", loc="left")
        a3.legend(**LEG_BELOW)
        what = "5-fold CV" if cond["kind"] == "cv" else f"trained on {cond['train']}, scored on MED4-1084"
        title = (f"{cond['label']}\n{what}, 100 seeds ({seed_range(dirs)}), "
                 f"n = {n:,} ({npos:,} positives / {nneg:,} negatives)")
    else:
        subs = (global_subsets(cond, ms["Interaction"].tolist()) if cond["kind"] == "global"
                else {"all": np.ones(n, bool)})
        # (1) per-seed recovery at 0.50, all pairs
        r_all = (S >= 0.5).mean(0) * 100
        m, sd = r_all.mean(), r_all.std(ddof=1)
        a1.axvspan(m - sd, m + sd, color=INK, alpha=0.07, lw=0, label="± 1 SD")
        a1.hist(r_all, bins=20, color=col, edgecolor="white", linewidth=0.8,
                hatch="///" if prov else None)
        a1.axvline(m, color=INK, ls="--", lw=1.8, label=f"Mean {m:.2f}% ± {sd:.2f}%")
        a1.set_xlabel("% of pairs scored ≥ 0.50"); a1.set_ylabel("Number of seeds")
        a1.set_title(f"Per-seed recovery at 0.50, all {n:,} pairs (100 seeds)", loc="left")
        a1.legend(**LEG_BELOW)
        # (2) recovery per subset, at 0.50 and at the CV threshold
        w = 0.38
        ymax = 0
        for i, (sub, msk) in enumerate(subs.items()):
            r05 = (S[msk] >= 0.5).mean(0) * 100
            ryj = (S[msk] >= thr[None, :]).mean(0) * 100
            c_sub = TINT_MED4_HELDOUT if "held-out" in sub else col
            for dx, r, alpha in [(-w / 2 - 0.01, r05, 1.0), (w / 2 + 0.01, ryj, 0.45)]:
                a2.bar(i + dx, r.mean(), width=w, color=c_sub, alpha=alpha, edgecolor="white", lw=0,
                       hatch="///" if prov else None, yerr=r.std(ddof=1),
                       error_kw=dict(ecolor=INK, lw=1.2, capsize=4))
                a2.text(i + dx, r.mean() + r.std(ddof=1) + 1.0, f"{r.mean():.1f}",
                        ha="center", va="bottom", fontsize=12, color=INK)
                ymax = max(ymax, r.mean() + r.std(ddof=1))
        a2.set_xticks(range(len(subs)), [subset_label(k, int(v.sum())) for k, v in subs.items()])
        a2.set_ylim(0, ymax * 1.35)
        a2.set_ylabel("Recovery (% of pairs ≥ threshold)")
        a2.grid(axis="x", visible=False)
        a2.set_title("Recovery, mean ± SD over 100 seeds", loc="left")
        a2.legend(handles=[Patch(color=col, label="at 0.50"),
                           Patch(color=col, alpha=0.45, label=f"at {THR_LABEL}")], loc="upper left")
        # (3) ensemble score distribution
        v = ms["mean_score"]
        bins = np.linspace(0, 1, 41)
        a3.hist(v, bins=bins, color=col, alpha=0.8, edgecolor="white", lw=0.6,
                label=f"{cond['target']} (n = {n:,})")
        a3.axvline(0.5, color=INK, ls="--", lw=1.8, label="0.50")
        a3.axvline(thr.mean(), color=INK, ls=":", lw=2,
                   label=f"{THR_LABEL}\n{thr.mean():.3f} ± {thr.std(ddof=1):.3f} (mean per-seed)")
        a3.set_xlabel("Ensemble P(interaction)"); a3.set_ylabel("Number of pairs")
        a3.set_title("Ensemble score distribution (mean per pair)", loc="left")
        a3.legend(**LEG_BELOW)
        title = (f"{cond['label']}\nmodels trained on {cond['train']}, 100 seeds ({seed_range(dirs)}), "
                 f"n = {n:,} pairs (unlabelled)")
    if cond.get("supplementary"):
        title = title.replace("\n", "   [supplementary]\n", 1)
    if prov:
        title += "\n" + PROVISIONAL
    fig.suptitle(title, fontsize=16)
    stem = OUT / cond["name"] / "aggregated" / f"{cond['name']}_3panel"
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{stem}.png", dpi=300)
    fig.savefig(f"{stem}.svg")
    plt.close(fig)
    return [f"{stem}.png", f"{stem}.svg"]


def stage_threepanel(conds=None):
    plt = setup_style()
    written = []
    for cond in (ALL_CONDITIONS if conds is None else conds):
        written += threepanel(cond, plt)
        print(f"{cond['name']}: 3-panel done", flush=True)
    lst = OUT / "threepanel_figures.txt"
    prev = lst.read_text().split() if (conds is not None and lst.exists()) else []
    lst.write_text("\n".join(dict.fromkeys(prev + written)) + "\n")
    print(f"\n{len(written)} files; list in {OUT / 'threepanel_figures.txt'}")


# -------------------- stage 3 --------------------

def stage3():
    plt = setup_style()
    from matplotlib.patches import Patch
    sf = OUT / "summary_figures"
    sf.mkdir(parents=True, exist_ok=True)
    written, table = [], []

    # A. ROC overlay ------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 8), constrained_layout=True)
    for key, ls in [("01", "-"), ("04", "-"), ("08", "-"), ("05", "--"), ("09", "--")]:
        cond = BY_KEY[key]
        agg = OUT / cond["name"] / "aggregated"
        roc = pd.read_csv(agg / "roc_mean_curve.csv")
        auc = pd.read_csv(agg / "per_seed_auc.csv")["auc"]
        assert len(auc) == 100
        col = TRAIN_COLOR[cond["train"]]
        ax.fill_between(roc["fpr"], np.clip(roc["tpr_mean"] - roc["tpr_sd"], 0, 1),
                        np.clip(roc["tpr_mean"] + roc["tpr_sd"], 0, 1), color=col, alpha=0.18, lw=0)
        ax.plot(roc["fpr"], roc["tpr_mean"], color=col, ls=ls, lw=2.2,
                label=f"{cond['label']}: AUC {auc.mean():.3f} ± {auc.std(ddof=1):.3f}")
        table.append(dict(panel="A", condition=cond["name"], training_set=cond["train"],
                          evaluated_on=cond["target"],
                          metric="ROC AUC (OOF)" if cond["kind"] == "cv" else "ROC AUC (scores vs true labels)",
                          mean=auc.mean(), sd=auc.std(ddof=1), n_pairs=np.nan, n_seeds=len(auc), note=""))
    ax.plot([0, 1], [0, 1], ls=":", color=INK2, lw=1.2, label="Chance")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right", title="Mean ± SD over 100 seeds", title_fontsize=12)
    written += finish(fig, ax, "ROC: internal CV vs cross-species (MED4-1084)",
                      "Solid = 5-fold CV (OOF); dashed = YeRI-trained scored on MED4-1084.\n"
                      "Bands = ± 1 SD across seeds", sf / "A_roc_overlay")

    # B. Recovery-rate bars ------------------------------------------------
    # Per-seed recovery at 0.50 for every (target group, bar).
    gs = {c["train"]: c for c in GLOBAL_CONDITIONS}
    gs_rec = {}
    for tr, cond in gs.items():
        S, _, inter = load_global_scores(cond, seed_dirs(cond))
        for sub, msk in global_subsets(cond, inter).items():
            gs_rec[(tr, sub)] = ((S[msk] >= 0.5).mean(0) * 100, int(msk.sum()), cond)
    tgt = {(c["train"], c["target"]): c for c in CONDITIONS if c["kind"] == "target"}

    def target_bar(tr, target):
        c = tgt.get((tr, target))
        if c is None:
            return None
        ds = seed_dirs(c)
        n_t = len(pd.read_csv(ds[0] / "predictions.csv", usecols=["Pred_Prob"]))
        return np.array([recovery(d) for d in ds]) * 100, n_t, c

    groups = [
        ("17K", "17K low-confidence\n(n = 17,101)",
         [("MED4", target_bar("MED4", "17K")), ("YeRI A", target_bar("YeRI A", "17K")),
          ("YeRI B", target_bar("YeRI B", "17K"))]),
        ("P95", "P95\n(n = 2,915)",
         [("MED4", target_bar("MED4", "P95")), ("YeRI A", target_bar("YeRI A", "P95")),
          ("YeRI B", target_bar("YeRI B", "P95"))]),
        ("Global screen: all", "Global screen: all\n(n = 3,452)",
         [("MED4", gs_rec[("MED4", "all")]), ("MED4 held-out", gs_rec[("MED4", "all, held-out")]),
          ("YeRI A", gs_rec[("YeRI A", "all")]), ("YeRI B", gs_rec[("YeRI B", "all")])]),
        ("Global screen: noCAP16453", "Global screen:\nnoCAP16453 (n = 2,075)",
         [("MED4", gs_rec[("MED4", "noCAP16453")]), ("MED4 held-out", gs_rec[("MED4", "noCAP16453, held-out")]),
          ("YeRI A", gs_rec[("YeRI A", "noCAP16453")]), ("YeRI B", gs_rec[("YeRI B", "noCAP16453")])]),
    ]
    fig, ax = plt.subplots(figsize=(16, 8.5), constrained_layout=True)
    w = 0.2
    for gi, (gname, _, bars) in enumerate(groups):
        k = len(bars)
        for bi, (bname, val) in enumerate(bars):
            x = gi + (bi - (k - 1) / 2) * (w + 0.02)
            tr = bname.replace(" held-out", "")
            held = "held-out" in bname
            if val is None:
                ax.text(x, 1.0, "not run", ha="center", va="bottom", fontsize=12, color=INK2, rotation=90)
                table.append(dict(panel="B", condition="(none)", training_set=tr, evaluated_on=gname,
                                  metric="Recovery @ 0.50", mean=np.nan, sd=np.nan, n_pairs=np.nan,
                                  n_seeds=0, note="not run"))
                continue
            rec, n_sub, cond = val
            prov = cond.get("provisional", False)
            ax.bar(x, rec.mean(), width=w, color=TINT_MED4_HELDOUT if held else TRAIN_COLOR[tr],
                   edgecolor="white", linewidth=0, hatch="///" if prov else None, yerr=rec.std(ddof=1),
                   error_kw=dict(ecolor=INK, lw=1.2, capsize=4))
            ax.text(x, rec.mean() + rec.std(ddof=1) + 0.8, f"{rec.mean():.1f}",
                    ha="center", va="bottom", fontsize=12, color=INK)
            note = PROVISIONAL if prov else ""
            if held:
                note = f"held-out pairs only (not in MED4 training), n = {n_sub:,}"
            table.append(dict(panel="B", condition=cond["name"],
                              training_set=tr, evaluated_on=gname + (", held-out" if held else ""),
                              metric="Recovery @ 0.50 (% of pairs ≥ 0.50)", mean=rec.mean(),
                              sd=rec.std(ddof=1), n_pairs=n_sub if n_sub else np.nan,
                              n_seeds=len(rec), note=note))
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylabel("Recovery at 0.50 (% of pairs scored ≥ 0.50)")
    ax.set_ylim(0, 72)
    ax.grid(axis="x", visible=False)
    handles = [Patch(color=TRAIN_COLOR[t], label=f"Trained on {t}") for t in ["MED4", "YeRI A", "YeRI B"]]
    handles.insert(1, Patch(color=TINT_MED4_HELDOUT, label="Trained on MED4, held-out pairs only"))
    if any(c.get("provisional") for c in CONDITIONS):
        handles.append(Patch(facecolor=INK2, edgecolor="white", hatch="///", label="P95: " + PROVISIONAL))
    ax.legend(handles=handles, loc="upper right", ncol=2)
    written += finish(fig, ax, "Recovery rate at 0.50, mean ± SD over 100 seeds",
                      "Single-class target sets (no labels). Held-out = global-screen pairs not in the "
                      "MED4 training set. Bar labels = mean %.", sf / "B_recovery_rate_bars")

    # C. SHAP side-by-side ------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.8), constrained_layout=True, sharex=True)
    for ax, key in zip(axes, ["01", "04"]):
        cond = BY_KEY[key]
        s = pd.read_csv(OUT / cond["name"] / "aggregated" / "shap_mean_abs_seed42.csv") \
              .set_index("feature")["mean_abs_shap"].head(10)[::-1]
        ax.barh(s.index, s.values, color=TRAIN_COLOR[cond["train"]], height=0.7)
        ax.set_title(f"Trained on {cond['train']}", loc="left", fontsize=14, color=INK, fontweight="bold")
        ax.set_xlabel("Mean |SHAP value| (log-odds)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("SHAP, representative seed (42): mean |SHAP|, top 10 features", x=0.01, ha="left")
    for ext in ("png", "svg"):
        fig.savefig(sf / f"C_shap_top10_MED4_vs_YeRIA.{ext}", **({"dpi": 300} if ext == "png" else {}))
    plt.close(fig)
    written += [str(sf / "C_shap_top10_MED4_vs_YeRIA.png"), str(sf / "C_shap_top10_MED4_vs_YeRIA.svg")]

    # D. Summary table ----------------------------------------------------
    tdf = pd.DataFrame(table)
    tdf.to_csv(sf / "D_summary_table.csv", index=False)
    written.append(str(sf / "D_summary_table.csv"))

    def fmt(r):
        if r["n_seeds"] == 0:
            return "—", "—"
        if r["panel"] == "A":
            return f"{r['mean']:.3f}", f"{r['sd']:.3f}"
        return f"{r['mean']:.1f}%", f"{r['sd']:.1f}%"
    cells = []
    for _, r in tdf.iterrows():
        m, sd = fmt(r)
        note = "provisional (PAE missing in target set)" if r["note"] == PROVISIONAL else r["note"]
        cells.append([r["panel"], r["training_set"], r["evaluated_on"],
                      "AUC" if r["panel"] == "A" else "Recovery @ 0.50", m, sd,
                      str(r["n_seeds"]) if r["n_seeds"] else "—", note])
    cols = ["Fig.", "Trained on", "Evaluated on", "Metric", "Mean", "SD", "Seeds", "Note"]
    fig, ax = plt.subplots(figsize=(16, 0.5 + 0.48 * (len(cells) + 1)))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="left", colLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(12.5); tb.scale(1, 1.75)
    tb.auto_set_column_width(list(range(len(cols))))
    for (ri, ci), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if ri == 0:
            cell.set_text_props(fontweight="bold"); cell.set_facecolor("#f1f0ec")
    fig.canvas.draw()
    bb = tb.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x0, bb.y1 + 0.01, "Summary: 100-seed means (A = ROC overlay, B = recovery bars)",
             fontsize=16, fontweight="bold", ha="left", va="bottom")
    fig.savefig(sf / "D_summary_table.png", dpi=300, bbox_inches="tight", pad_inches=0.2)
    fig.savefig(sf / "D_summary_table.svg", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    written += [str(sf / "D_summary_table.png"), str(sf / "D_summary_table.svg")]

    (OUT / "stage3_figures.txt").write_text("\n".join(map(str, written)) + "\n")
    pd.set_option("display.width", 250)
    print(tdf.to_string())
    print(f"\n{len(written)} files; list in {OUT / 'stage3_figures.txt'}")



# -------------------- PAE distributions across sets (read-only extra) --------------------

PAE_SETS = [  # (label, file, species group)
    ("YeRI PRS", BASE / "xgb_runs/yeri_inputs_with_PAE/YeRI_PRS.csv", "yeast"),
    ("YeRI RRS A (OD)", BASE / "xgb_runs/yeri_inputs_with_PAE/YeRI_RRS_OD.csv", "yeast"),
    ("YeRI RRS B", BASE / "xgb_runs/yeri_inputs_with_PAE/YeRI_RRS_train.csv", "yeast"),
    ("MED4 PRS", BASE / "xgb_runs/med4_inputs/MED4_PRS_train.csv", "MED4"),
    ("MED4 RRS", BASE / "xgb_runs/med4_inputs/MED4_RRS_train.csv", "MED4"),
    ("17K low-confidence", BASE / "xgb_runs/med4_inputs/low_conf_17101.csv", "MED4"),
    ("P95", BASE / "xgb_runs/p95_inputs_with_PAE_20260924/P95_Boltz25_withPAE_summary.csv", "MED4"),
    ("Global screen (all)", GS_INPUT / "global_screen_boltz_all_25feat.csv", "MED4"),
]


def pae_comparison():
    plt = setup_style()
    from matplotlib.patches import Patch
    sf = OUT / "summary_figures"
    sf.mkdir(parents=True, exist_ok=True)
    cols = ["Best_PAE", "Avg_PAE"]
    data, rows = {}, []
    for lab, f, grp in PAE_SETS:
        d = pd.read_csv(f, usecols=cols)
        assert d[cols].notna().all().all(), f"{lab}: NaN PAE"
        data[lab] = d
        r = dict(set=lab, group="YeRI (yeast)" if grp == "yeast" else "MED4 proteome", n=len(d), file=str(f))
        for c in cols:
            q1, med, q3 = d[c].quantile([0.25, 0.5, 0.75])
            r.update({f"{c}_median": med, f"{c}_Q1": q1, f"{c}_Q3": q3})
        rows.append(r)
    tab = pd.DataFrame(rows)
    tab.to_csv(sf / "E_pae_medians.csv", index=False)

    labels = [l for l, _, _ in PAE_SETS][::-1]
    colors = [C_NEG if g == "yeast" else C_POS for _, _, g in PAE_SETS][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5), constrained_layout=True, sharey=True)
    for ax, c in zip(axes, cols):
        bp = ax.boxplot([data[l][c].values for l in labels], vert=False, widths=0.6, showfliers=False,
                        patch_artist=True, medianprops=dict(color=INK, lw=2),
                        whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col); patch.set_alpha(0.75); patch.set_edgecolor(INK2)
        for i, l in enumerate(labels, start=1):
            ax.text(1.01, i, f"{data[l][c].median():.1f}", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=12.5, color=INK)
        ax.set_yticks(range(1, len(labels) + 1), [f"{l} (n = {len(data[l]):,})" for l in labels])
        ax.set_xlabel(f"{c} (Å)")
        ax.set_title(f"{c}   (right-hand numbers = median)", loc="left", fontsize=13.5)
        ax.grid(axis="y", visible=False)
    fig.legend(handles=[Patch(color=C_NEG, alpha=0.75, label="YeRI (yeast) training sets"),
                        Patch(color=C_POS, alpha=0.75, label="MED4 proteome sets")],
               loc="upper left", bbox_to_anchor=(0.01, -0.06), ncol=2, frameon=False)
    fig.suptitle("PAE distributions: YeRI training sets vs MED4 training and target sets", x=0.01, ha="left")
    fig.text(0.01, -0.02, "Boxes = IQR, whiskers = 1.5 × IQR, outliers not shown. YeRI-trained models are "
             "scored on MED4-proteome sets, whose PAE is several Å lower (cross-species PAE shift).",
             fontsize=12, color=INK2, ha="left", va="top")
    written = []
    for ext in ("png", "svg"):
        fig.savefig(sf / f"E_pae_distributions.{ext}", bbox_inches="tight", pad_inches=0.25,
                    **({"dpi": 300} if ext == "png" else {}))
        written.append(str(sf / f"E_pae_distributions.{ext}"))
    plt.close(fig)

    cells = [[r["set"], r["group"], f"{r['n']:,}",
              f"{r['Best_PAE_median']:.2f}", f"{r['Best_PAE_Q1']:.2f}–{r['Best_PAE_Q3']:.2f}",
              f"{r['Avg_PAE_median']:.2f}", f"{r['Avg_PAE_Q1']:.2f}–{r['Avg_PAE_Q3']:.2f}"] for r in rows]
    hdr = ["Set", "Group", "n", "Best_PAE median", "Best_PAE IQR", "Avg_PAE median", "Avg_PAE IQR"]
    fig, ax = plt.subplots(figsize=(14, 0.5 + 0.48 * (len(cells) + 1)))
    ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=hdr, loc="center", cellLoc="left", colLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(12.5); tb.scale(1, 1.75)
    tb.auto_set_column_width(list(range(len(hdr))))
    for (ri, ci), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if ri == 0:
            cell.set_text_props(fontweight="bold"); cell.set_facecolor("#f1f0ec")
    fig.canvas.draw()
    bb = tb.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    fig.text(bb.x0, bb.y1 + 0.01, "PAE medians (Å) by set", fontsize=16, fontweight="bold",
             ha="left", va="bottom")
    for ext in ("png", "svg"):
        fig.savefig(sf / f"E_pae_medians.{ext}", bbox_inches="tight", pad_inches=0.2,
                    **({"dpi": 300} if ext == "png" else {}))
        written.append(str(sf / f"E_pae_medians.{ext}"))
    plt.close(fig)
    pd.set_option("display.width", 250)
    print(tab.drop(columns="file").round(2).to_string())
    print("\n".join(written))



# -------------------- P95 before (PAE missing) vs after (real PAE) --------------------

def p95_before_after():
    """Per-seed recovery on P95 at 0.50 and at each seed's own CV threshold (Youden's J), 100-seed
    mean ± SD, for the earlier provisional runs (PAE missing, median-imputed) and the with-PAE runs."""
    runs = [("YeRI A", PAE / "07_yeriA_to_P95", BY_KEY["07"]["dir"]),
            ("YeRI B", PAE / "11_yeriB_to_P95", BY_KEY["11"]["dir"]),
            ("MED4", None, BY_KEY["14"]["dir"])]
    rows = []
    for tr, old, new in runs:
        for label, d in [("before: PAE missing (provisional)", old), ("after: real PAE", new)]:
            if d is None:
                rows.append(dict(training_set=tr, p95_version=label, note="not run")); continue
            dirs = seed_dirs(dict(dir=d, name=str(d)))
            S = np.column_stack([pd.read_csv(x / "predictions.csv", usecols=["Pred_Prob"])["Pred_Prob"].values
                                 for x in dirs])
            thr = cv_thresholds(dirs)
            r05, ryj = (S >= 0.5).mean(0) * 100, (S >= thr[None, :]).mean(0) * 100
            rows.append(dict(training_set=tr, p95_version=label, source=str(d), seeds=seed_range(dirs),
                             n_pairs=S.shape[0], rec050_mean=r05.mean(), rec050_sd=r05.std(ddof=1),
                             rec_youden_mean=ryj.mean(), rec_youden_sd=ryj.std(ddof=1),
                             youden_thr_mean=thr.mean(), mean_score=S.mean(), note=""))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "summary_figures" / "F_p95_before_after_PAE.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.drop(columns=["source"]).round(3).to_string())


# -------------------- packaging for slides --------------------

PPT = BASE / "summary_results_figures_ppt"

NICE = {  # condition key -> file-name fragment
    "01": "within-MED4_CV", "13": "MED4_to_17K",
    "04": "YeRI-A_CV", "05": "YeRI-A_to_MED4-1084", "06": "YeRI-A_to_17K", "07": "YeRI-A_to_P95",
    "08": "YeRI-B_CV", "09": "YeRI-B_to_MED4-1084", "10": "YeRI-B_to_17K", "11": "YeRI-B_to_P95", "14": "MED4_to_P95",
    "GS_M": "MED4_to_globalscreen", "GS_A": "YeRI-A_to_globalscreen", "GS_B": "YeRI-B_to_globalscreen",
    "02": "QT_within-MED4_CV_Boltz+QT2D", "03": "QT_within-MED4_CV_Boltz+QT3D",
    "12": "QT_YeRI-A_to_MED4-1084_Boltz+QT2D",
}


def package():
    import shutil
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    if PPT.exists():                # our own output folder; rebuilt from scratch each time
        assert (PPT / "INDEX.csv").exists(), f"{PPT} exists but was not made by this script; not deleting"
        shutil.rmtree(PPT)
    rows = []

    def add(src, sub, dest_stem, cond, desc, exts=("png", "svg")):
        src = Path(src)
        for ext in exts:
            s = src.with_suffix(f".{ext}")
            d = PPT / sub / f"{dest_stem}.{ext}"
            d.parent.mkdir(parents=True, exist_ok=True)
            assert s.exists(), s
            shutil.copy2(s, d)
            rows.append(dict(file=str(d.relative_to(PPT)), source_path=str(s),
                             condition=cond["name"] if cond else "(summary)",
                             training_set=cond["train"] if cond else "multiple",
                             target_set=cond["target"] if cond else "multiple",
                             description=desc + (" " + PROVISIONAL + "." if cond and cond.get("provisional") else "")))

    agg = lambda c: OUT / c["name"] / "aggregated"
    sf = OUT / "summary_figures"
    # 01 classifier performance
    add(sf / "A_roc_overlay.png", "01_classifier_performance", "ROC_overlay_CV_and_cross-species_100seeds", None,
        "Mean ROC ± SD over 100 seeds: within-MED4 / YeRI A / YeRI B CV and YeRI A/B → MED4-1084.")
    for k in ["01", "04", "05", "08", "09"]:
        c = BY_KEY[k]
        add(agg(c) / f"{c['name']}_3panel.png", "01_classifier_performance", f"3panel_{NICE[k]}", c,
            "Per-seed AUC histogram, ensemble ROC, ensemble score distribution by class (100 seeds).")
    # 02 recovery
    add(sf / "B_recovery_rate_bars.png", "02_recovery", "Recovery_bars_17K_P95_globalscreen_100seeds", None,
        "Recovery at 0.50, mean ± SD over 100 seeds: 17K, P95, global screen all / "
        "noCAP16453, incl. MED4-trained held-out pairs.")
    for k in ["13", "06", "10", "14", "07", "11", "GS_M", "GS_A", "GS_B"]:
        c = BY_KEY[k]
        add(agg(c) / f"{c['name']}_3panel.png", "02_recovery", f"3panel_{NICE[k]}", c,
            "Per-seed recovery histogram, recovery per subset at 0.50 and at CV threshold (Youden's J), "
            "ensemble score distribution (100 seeds).")
    # 03 SHAP (seed 42)
    for k, tr in [("01", "MED4"), ("04", "YeRI-A"), ("08", "YeRI-B")]:
        c = BY_KEY[k]
        add(agg(c) / "shap_beeswarm_seed42.png", "03_SHAP", f"SHAP_beeswarm_seed42_trained-{tr}", c,
            f"SHAP beeswarm, representative seed 42, model trained on {c['train']} (training-set rows).")
        add(agg(c) / "shap_mean_abs_top10_seed42.png", "03_SHAP", f"SHAP_meanabs_top10_seed42_trained-{tr}", c,
            f"Mean |SHAP| top 10, representative seed 42, model trained on {c['train']}.")
    add(sf / "C_shap_top10_MED4_vs_YeRIA.png", "03_SHAP", "SHAP_meanabs_top10_seed42_MED4_vs_YeRI-A", None,
        "Mean |SHAP| top 10 side by side, seed 42: MED4-trained vs YeRI A-trained.")
    # 04 supplementary
    for c in CONDITIONS + GLOBAL_CONDITIONS:
        add(agg(c) / "perm_importance_top15_100seeds.png", "04_supplementary",
            f"PermImportance_top15_100seeds_{NICE[c['key']]}", c,
            "Permutation importance (ΔAUC on training set), mean ± SD over 100 seeds, top 15.")
    for c in QT_CONDITIONS:
        add(agg(c) / f"{c['name']}_3panel.png", "04_supplementary", f"3panel_{NICE[c['key']]}", c,
            "Supplementary QT condition: per-seed AUC, ensemble ROC, ensemble score distribution (100 seeds).")
    add(sf / "D_summary_table.png", "04_supplementary", "Summary_table_100seed_means", None,
        "Every number in the ROC overlay and recovery bar chart (100-seed means ± SD).", exts=("png", "svg", "csv"))
    add(sf / "E_pae_distributions.png", "04_supplementary", "PAE_distributions_YeRI_vs_MED4_sets", None,
        "Best_PAE and Avg_PAE distributions: YeRI PRS/RRS A/RRS B vs MED4 PRS/RRS, 17K, P95, global screen "
        "(cross-species PAE shift).")
    add(sf / "E_pae_medians.png", "04_supplementary", "Table_PAE_medians_by_set", None,
        "Median and IQR of Best_PAE and Avg_PAE per set.", exts=("png", "svg", "csv"))
    for src, stem, desc in [
        (sf / "F_p95_before_after_PAE.csv", "Table_P95_recovery_before_vs_after_PAE",
         "P95 recovery at 0.50 and at CV threshold (Youden's J), 100-seed mean ± SD: earlier provisional runs "
         "(PAE missing) vs with-PAE reruns."),
        (OUT / "globalscreen_recovery_100seeds.csv", "Table_globalscreen_recovery_100seeds",
         "Global screen recovery per subset at 0.50 and at CV threshold (Youden's J), 100-seed mean ± SD."),
        (OUT / "stage1_seed42_check.csv", "Table_seed42_check_conditions",
         "Seed-42 typicality check (AUC percentile, importance Spearman ρ, top-5) for 01, 04–11, 13."),
        (OUT / "stage1_seed42_check_globalscreen.csv", "Table_seed42_check_globalscreen",
         "Seed-42 typicality check for the global screen (3 training sets)."),
    ]:
        add(src, "04_supplementary", stem, None, desc, exts=("csv",))

    idx = pd.DataFrame(rows)
    idx.to_csv(PPT / "INDEX.csv", index=False)
    (PPT / "README.md").write_text(PPT_README)

    # contact sheet: every PNG, two per page, labelled with its path + description
    pngs = idx[idx["file"].str.endswith(".png")].reset_index(drop=True)
    plt = setup_style()
    with PdfPages(PPT / "contact_sheet.pdf") as pdf:
        for i in range(0, len(pngs), 2):
            fig, axs = plt.subplots(2, 1, figsize=(11.69, 8.27))
            for ax, (_, r) in zip(axs, pngs.iloc[i:i + 2].iterrows()):
                im = Image.open(PPT / r["file"]).convert("RGB")
                im.thumbnail((2200, 2200))
                ax.imshow(np.asarray(im)); ax.axis("off")
                ax.set_title(f"{r['file']}\n{r['description']}", fontsize=8.5, loc="left", wrap=True)
            for ax in axs[len(pngs.iloc[i:i + 2]):]:
                ax.axis("off")
            fig.tight_layout()
            pdf.savefig(fig, dpi=200)
            plt.close(fig)

    zp = shutil.make_archive(str(BASE / "summary_results_figures_ppt"), "zip", root_dir=BASE,
                             base_dir="summary_results_figures_ppt")
    print(idx.groupby(idx["file"].str.split("/").str[0]).size())
    print(f"{len(idx)} files indexed; {len(pngs)} PNGs on {int(np.ceil(len(pngs) / 2))} contact-sheet pages")
    print("zip:", zp)


PPT_README = """# Summary results figures (for slides)

**Added by us, not in the repo.** Copies of figures made by
`/share/work/sarah/xgb_representative_figures_20260924/make_representative_figures.py` from existing
100-seed XGBoost runs (`af2-3_pair_classifier_w_shap_c.py` @ `c2241ed`, unmodified). Nothing was re-run.
Every file is listed in `INDEX.csv` with its source path. `contact_sheet.pdf` shows every PNG, labelled.
Each figure is included as a PNG (300 dpi) and an SVG.

## How to read the numbers
- **Numbers are 100-seed means** (± SD across seeds). Seed 42 is used **only for SHAP**.
- **Threshold = CV threshold (Youden's J)**: the repo's default at `c2241ed`. The repo's own
  `summary.md` calls it "F1-opt"; that label is stale (see
  `/share/work/sarah/xgb_audit_20260923/AUDIT.md`, Addenda 4–5). Recovery rates are also given at 0.50.
- **P95 uses real PAE** (full-structure Boltz summary, matched by ORF pair to the old P95 file;
  20 non-PAE columns identical). 07 (YeRI A → P95) and 11 (YeRI B → P95) were rerun on it, and
  MED4 → P95 (14) was added. The earlier P95 numbers, where PAE was missing and median-imputed, were
  provisional and are superseded (see "P95: before vs after" below).
- **Cross-species PAE shift**: YeRI training sets have much higher PAE (median Best_PAE ≈ 18–19 Å)
  than every MED4-proteome set (≈ 10–12 Å). See `04_supplementary/PAE_distributions_YeRI_vs_MED4_sets`.
- **17K, P95 and the global screen are unlabelled.** For them, the result is the score distribution
  and recovery rate. No ROC is shown for these sets (their "ROC" would be training CV only).
- **Global screen subsets**: all = 3,452 pairs; noCAP16453 = 2,075; held-out (MED4-trained only)
  = pairs not in the MED4 training set (3,148 of all, 1,878 of noCAP16453).
- **Seed-42 SHAP for P95 conditions**: no separate seed-42 run was made for the with-PAE P95 runs.
  SHAP depends only on the training set, so they use the seed-42 run with the same training set
  (MED4 → P95 uses 01, YeRI A → P95 uses 04, YeRI B → P95 uses 08).
- **`Table_seed42_check_conditions.csv`**: its 07/11 rows come from the earlier P95 runs. The AUC and
  importance columns depend only on training and still apply; the recovery columns there are the old
  (PAE-missing) P95 values.
- **Seed-42 check**: seed 42 is typical for feature importance in every condition (Spearman ρ ≥ 0.98
  vs the 100-seed mean). For YeRI B, seed 42's AUC is at about the 3rd percentile (≈ 2 SD, 0.007 AUC
  low), but its importance ranking is typical (ρ = 0.99, same top 5). It is used for SHAP only.
- **QT conditions (02, 03, 12) are supplementary.** Condition 12 is the with-PAE rerun. Its SHAP output
  is not used (feature labels are misaligned; see the rerun README).

## P95: before vs after (recovery, 100-seed mean ± SD; `04_supplementary/Table_P95_recovery_before_vs_after_PAE.csv`)
| Trained on | At 0.50: before (PAE missing, provisional) | At 0.50: after (real PAE) | At CV threshold (Youden's J): before | At CV threshold (Youden's J): after |
|---|---|---|---|---|
| MED4 | not run | 61.1 ± 0.3% | not run | 60.5 ± 4.4% |
| YeRI A | 34.1 ± 1.6% | 38.6 ± 0.4% | 35.8 ± 4.1% | 40.4 ± 4.4% |
| YeRI B | 33.4 ± 1.5% | 43.4 ± 0.5% | 32.3 ± 3.7% | 42.2 ± 3.8% |

Same training runs and seeds before and after (the CV thresholds are identical); only the P95 input changed.

## Folders
- `01_classifier_performance/`: ROC overlay; 3-panel figures for the labelled conditions.
- `02_recovery/`: recovery bar chart; 3-panel figures for the unlabelled target sets.
- `03_SHAP/`: seed-42 beeswarm and mean-|SHAP| top 10 for MED4, YeRI A, YeRI B; MED4 vs YeRI A comparison.
- `04_supplementary/`: permutation importance per condition; QT 3-panels; summary tables (CSV + PNG).

Excluded: train/optimistic ROC/PR, PR curves, per-pair prediction bar graphs, outputs of runs that used
the dummy pred file, condition C, and the 17K/P95 training-CV "ROC" figures.
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["1", "2", "3", "3panel", "pae", "p95cmp", "package"])
    ap.add_argument("--conditions", default=None,
                    help="stages 2/3panel: comma-separated condition keys (e.g. 07,11,14)")
    ap.add_argument("--global_screen", action="store_true",
                    help="stages 1/2: run only the 3 global-screen conditions")
    args = ap.parse_args()
    if args.stage == "1":
        stage1_global() if args.global_screen else stage1()
    elif args.stage == "2":
        if args.conditions:
            keys = args.conditions.split(",")
            stage2([BY_KEY[k] for k in keys], f"stage2_figures_{'_'.join(keys)}.txt")
        elif args.global_screen:
            stage2(GLOBAL_CONDITIONS, "stage2_figures_globalscreen.txt")
        else:
            stage2()
    elif args.stage == "3panel":
        stage_threepanel([BY_KEY[k] for k in args.conditions.split(",")] if args.conditions else None)
    elif args.stage == "pae":
        pae_comparison()
    elif args.stage == "p95cmp":
        p95_before_after()
    elif args.stage == "3":
        stage3()
    else:
        package()
