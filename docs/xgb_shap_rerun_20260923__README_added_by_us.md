# What's in this folder, and what's ours vs. Kourosh's

This folder holds a rerun of 13 classification conditions using the **completely
unmodified** `af2-3_pair_classifier_w_shap_c.py` from
`https://github.com/kouroshSA/AF3-QuantumTunneling-XGB` @ `c2241ed1f133b0c3ee7ee2adeddccc19c4922f83`,
plus the aggregation/comparison needed to make sense of 100 seeds of its output.
**Everything the classifier itself computes is Kourosh's, unedited. Everything
that combines multiple seeds together is ours, added for this rerun, and is
documented below rather than left to blend in.**

## What is Kourosh's (unmodified)

- `run_hundred_seed_loop.sh` — not a "wrapper" in the `multiseed_wrapper.py`
  sense: it is a plain bash `for` loop that calls
  `af2-3_pair_classifier_w_shap_c.py` once per seed with **only `--seed` and
  `--output_dir` changing**; every other argument (`--prs_csv`, `--rrs_csv`,
  `--pred_csv`, `--feature_mode intersection`) is identical across all 100
  calls and identical to the corresponding original run. It adds no
  aggregation of its own.
- `run_shap_runs.sh` — same idea, one call per condition at `--seed 42` (the
  script's own documented default) with `--shap` added, matching the README's
  own example invocation exactly.
- Every file inside `<condition>/hundred_seed_loop/seed_<N>/` and
  `<condition>/shap_seed42/` (`metrics_oof.json`, `cv_predictions.csv`,
  `predictions.csv`, `roc_oof.png`, `shap_beeswarm.png`, `model.joblib`,
  `summary.md`, etc.) — 100% produced by the unmodified repo script. Nothing
  in this project touched their contents.

## What is ours (added for this rerun, not in any Kourosh repo)

### `aggregate_and_compare.py`
Reads the 100 `seed_<N>/` outputs per condition and computes, per condition:

1. **Per-seed metric, mean ± SD across 100 seeds.**
   - For **internal-CV conditions** (within-MED4, YeRI internal CV): each
     seed's own `cv_predictions.csv` (Label, OOF_Prob) is scored with
     `sklearn.metrics.roc_auc_score` to get one **pooled-OOF AUC** per seed
     (pooling that seed's 5 folds' out-of-fold predictions before scoring,
     rather than averaging 5 per-fold AUCs). **This "pooled OOF AUC" is not a
     number `_c.py` reports itself** — its own `metrics_oof.json` only
     contains the mean/std of the 5 per-fold AUCs (`roc_auc_mean`,
     `roc_auc_std`). Pooled-OOF is a choice made throughout this whole
     engagement (originally in `multiseed_wrapper.py`, now reproduced
     independently here) because it gives one clean number per seed instead
     of a fold-mean-of-a-mean; it's a legitimate, standard way to read OOF
     predictions, but it is **our convention, not the repo's own reported
     metric.**
   - For **cross-species conditions** (→MED4-1084): each seed's own
     `predictions.csv` already carries the true MED4 `Label` (because the
     `--pred_csv` fed to `_c.py` was built, for this rerun as for the
     original, by concatenating MED4's own labeled PRS/RRS tables — `_c.py`
     itself has no concept of a "labeled prediction set" or a cross-species
     AUC; it always treats `--pred_csv` as unlabeled and never scores it).
     We compute `roc_auc_score(Label, Pred_Prob)` ourselves from that column.
   - For **recovery-rate conditions** (→17K, →P95, MED4-trained→17K): each
     seed's `predictions.csv` has no ground truth at all (these are
     single-class, all-putative-positive sets). We compute the fraction of
     rows with `Pred_Prob >= threshold` ourselves; `_c.py` reports
     `Pred_Label` using its own per-seed threshold already, but does not
     aggregate a "recovery rate" across seeds — that concept doesn't exist
     in the repo.
2. **Ensemble metric**: average each row's probability (`OOF_Prob` or
   `Pred_Prob`) across all 100 seeds first, *then* compute one AUC or one
   recovery rate from that averaged column. Also not something `_c.py` or any
   repo script does — `_c.py` has no multi-seed concept at all.
3. **Threshold convention for recovery rate** — matched to whatever the
   *original* run for that condition used, not re-decided here:
   - `06/07/10/11` (YeRI → 17K / P95): **fixed 0.5**, because a
     within-training-domain threshold doesn't transfer across species —
     this was the original run's own stated reasoning, carried forward
     unchanged.
   - `13` (MED4-trained → 17K): **mean of each seed's own `Decision_Threshold`**
     (`_c.py`'s Youden-derived value, read straight from its `predictions.csv`,
     not recomputed) — same as the original run.
4. **Comparison against the original**: for each condition, `orig_mean`/
   `orig_std`/`orig_ens` are read from that condition's *original* result
   file on `/share/work/sarah/xgb_runs/...` (path recorded per-row in
   `comparison_vs_original.csv`'s `orig_source` column) — not retyped from
   memory. Flag raised if `|new_mean − orig_mean| > 0.01` or
   `|new_ens − orig_ens| > 0.01` (recovery rate uses the same 0.01 = 1
   percentage-point threshold, since it's already a fraction), **or** if the
   sign of (QT-2D − Boltz) or (QT-3D − Boltz) on within-MED4 CV AUC flips
   between the original and this rerun.

### Known, deliberately-not-worked-around limitation: `shap_mean_abs.csv`
`_c.py`'s own SHAP code ends its mean-|SHAP| computation in a bare
`except Exception: pass` (see `AUDIT.md` addendum for the full diagnosis).
For every YeRI-trained condition (04–12), `SimpleImputer` silently drops the
5 all-NaN PAE columns (`YeRi_full_set_structures` has no `.npz` files, so
`boltz_to_af3_summary.py` could never populate PAE for YeRI), leaving
`feature_cols` (25 or 51 names) longer than the actual transformed matrix (20
or 46 columns) — the resulting length-mismatched `pd.DataFrame(...)` call
raises, and the bare `except: pass` swallows it with **no error file and no
message**. `shap_beeswarm.png` is unaffected and present for all 13
conditions (it doesn't hit this code path). This is a pre-existing repo
behavior, reproduced faithfully; **nothing in this project patches it** — per
the instruction to use the script exactly as-is.

### `shap_beeswarm.png` — NOT USABLE for feature attribution in 11 of 13 conditions

Reproduced by hand from each saved `model.joblib` (no script modified). `_c.py`
assigns `shap_values.feature_names = feature_cols` — the *pre-imputation*
25/51-name list — onto a SHAP `Explanation` whose values array has whatever
column count `SimpleImputer` actually produced *after* silently dropping
all-NaN columns. The name-to-value binding is a positional zip with no
correction for the shift, so every name past the first dropped column's
position is attached to the wrong real feature.

| condition | `shap_beeswarm.png` | why |
|---|---|---|
| **01_within_MED4_Boltz** | ✅ usable | 25 declared = 25 real, no columns dropped |
| **02_within_MED4_QT2D** | ❌ **not usable** | 51→48 (3 QT cols dropped, universally NaN); 26/48 labels wrong |
| **03_within_MED4_QT3D** | ❌ **not usable** | same as 02 |
| **04_yeriA_cv** | ❌ **not usable** | 25→20 (5 PAE cols dropped, 100% NaN — see AUDIT.md Addendum 3); every label wrong |
| **05_yeriA_to_MED4** | ❌ **not usable** | same as 04 |
| **06_yeriA_to_17K** | ❌ **not usable** | same as 04 |
| **07_yeriA_to_P95** | ❌ **not usable** | same as 04 |
| **08_yeriB_cv** | ❌ **not usable** | same as 04 |
| **09_yeriB_to_MED4** | ❌ **not usable** | same as 04 |
| **10_yeriB_to_17K** | ❌ **not usable** | same as 04 |
| **11_yeriB_to_P95** | ❌ **not usable** | same as 04 |
| **12_yeriA_QT2D_to_MED4** | ❌ **not usable** | 51→43 (5 PAE + 3 QT dropped); every label wrong |
| **13_MED4trained_to_17K** | ✅ usable | shares 01's run — 25 declared = 25 real |

Exact position→real-column mapping for each pattern: `shap_label_mapping_04_11_YeRI_Boltz25.csv`, `shap_label_mapping_02_03_MED4_QT.csv`, `shap_label_mapping_12_YeRI_QT2D.csv` in this folder. The underlying SHAP *values* are real and correctly computed — only the printed *names* on the beeswarm plot are wrong for these 11 conditions. **Not fixed here, per instruction — flagged only.** Full diagnosis in `AUDIT.md`, Addendum 2.

### Not reused from earlier in this engagement
`multiseed_wrapper.py` (see `AUDIT.md`) was **not** reused here, per
instruction. Its aggregation logic (fold-mean AUC and a pooled-OOF AUC,
computed the same way as item 1 above) was independently reimplemented in
`aggregate_and_compare.py` rather than imported or copied.
