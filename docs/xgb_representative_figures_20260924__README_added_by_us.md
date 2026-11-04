# Added by us, not in the repo

Everything in this folder — `make_representative_figures.py`, `AUDIT.md`, and all
outputs — is **added by us, not in the repo** (not in
`kouroshSA/AF3-QuantumTunneling-XGB` or any Kourosh script). The script reruns no
classifier and modifies no existing file; all outputs are written inside this folder.

## Source folders read (read-only)

| Condition | Source |
|---|---|
| 01_within_MED4_Boltz | `/share/work/sarah/xgb_shap_rerun_20260923/01_within_MED4_Boltz/` (seeds 2000–2099 + `shap_seed42/`) |
| 13_MED4trained_to_17K | `/share/work/sarah/xgb_shap_rerun_20260923/13_MED4trained_to_17K/` (seeds 2100–2199; `shap_seed42` → symlink to 01's) |
| 04–11 YeRI A/B | `/share/work/sarah/xgb_shap_rerun_with_PAE_20260923/<condition>/` (100 seeds each + `shap_seed42/`) |
| Global screen (MED4 / YeRI A / YeRI B) | `/share/work/sarah/xgb_globalscreen_20260924/{MED4trained,YeRI_condA,YeRI_condB}/` (seeds 6000–6099 / 6100–6199 / 6200–6299 + `shap_seed42/`); target `Boltz/global screen/global_screen_boltz_all_25feat.csv` (3,452 pairs) |
| Global screen subsets | noCAP16453 = the `Interaction`s in `Boltz/global screen/global_screen_boltz_noCAP16453_25feat.csv` (2,075). Held-out (MED4-trained only) = pairs whose ORF set (order-free) is not in `xgb_runs/med4_inputs/MED4_{PRS,RRS}_train.csv`: 3,148 of all, 1,878 of noCAP16453. Recomputed independently; identical to `Boltz/global screen/overlap_flags_all.csv` `in_med4_train`. |
| SHAP recomputation | `shap_seed42/model.joblib` + the training CSVs named in its saved `args`, loaded with the repo's own `read_training` / `compute_feature_cols` / `coerce_numeric` from `repos/AF3-QuantumTunneling-XGB/af2-3_pair_classifier_w_shap_c.py` under `envs/xgb_env_repo_c` |

Excluded: condition C, all QT conditions (02, 03, 12), and `predictions.csv` from
runs that used the dummy pred file (04, 08).
P95 results (07, 11) are marked "PAE missing in target set — provisional"
(`P95_Boltz25_summary.csv` has 100% NaN PAE columns; the model median-imputes them
from training).

## Stage 1 — seed-42 check (`--stage 1` → `stage1_seed42_check.csv`)
- "Seed 42" = the separate `shap_seed42/` run; the 100 seeds (2000–2099, 2100–2199,
  3000–…, 4100–4199) do not include 42.
- AUC: pooled OOF AUC from `cv_predictions.csv` for CV and target-set conditions;
  `roc_auc(Label, Pred_Prob)` on the labelled MED4-1084 set for 05/09.
- Percentile: `scipy.stats.percentileofscore(kind="mean")` among the 100 seeds.
- Importance: Spearman ρ between seed 42's `feature_importance_perm.csv`
  `importance_mean` and the 100-seed mean of the same column (25 features).
- For target-set conditions, recovery rate (Pred_Prob ≥ 0.50) percentile is also reported.
- **Result:** seed 42 is typical for feature importance everywhere (Spearman ρ ≥ 0.98, top 5 ≥ 4/5).
  **YeRI B flag (known):** seed 42's AUC for YeRI B (08, 10, 11, and the global screen) is at the
  ~3rd percentile (≈ 2 SD, 0.007 AUC low; one training run shared by those conditions), but its
  importance ranking is typical (ρ = 0.99, identical top 5). Seed 42 is used for SHAP only; all
  reported numbers are 100-seed means. YeRI A → MED4-1084 (05) seed 42 is also below all 100 seeds
  on AUC (−0.006 AUC; the 100-seed SD there is only 0.0016).

## Stage 2 — per-condition figures (`--stage 2` → `<condition>/aggregated/`)
Each figure is a 300-dpi PNG plus an SVG; the full list is in `stage2_figures.txt`.
- `roc_mean_100seeds`: per-seed ROC interpolated on a 501-point FPR grid; mean curve ± 1 SD
  band; legend AUC = mean ± SD of per-seed AUCs. OOF for CV conditions (01, 04, 08);
  Pred_Prob vs true Label for → MED4-1084 (05, 09).
  - **17K and P95 conditions (13, 06, 07, 10, 11): training CV only; target set unlabelled.**
    These ROC curves are the out-of-fold CV on the *training* set (MED4, YeRI A or YeRI B);
    they are **not** results on 17K or P95, which have no labels. The figure subtitles say
    the same. For those sets, the result is the score distribution / recovery rate.
- `score_distribution_mean_100seeds`: histogram of each pair's mean score over 100 seeds.
  Labelled sets: positives vs negatives + mean CV threshold (Youden's J). Single-class sets
  (17K, P95): 0.50 and CV-threshold lines; the legend's "% ≥" is the per-seed mean ± SD
  (each seed's own scores and own threshold), not an ensemble figure.
- `perm_importance_top15_100seeds`: mean ± SD over seeds of `feature_importance_perm.csv`
  `importance_mean` (the repo computes it on the full training set).
- `shap_beeswarm_seed42`, `shap_mean_abs_top10_seed42`: SHAP recomputed from seed 42's saved
  model exactly as `_c.py` does it (first calibrated submodel's XGB, training rows). Mean |SHAP|
  matches the repo's own `shap_mean_abs.csv` to ≤ 1.4e-8 for every condition. The 25 feature
  names are correct here because no columns are all-NaN in the PAE-rerun training sets.
  (Contrast `xgb_shap_rerun_20260923/README_added_by_us.md`, where 5 PAE columns were dropped.)
- Also in each folder: CSVs behind each figure and `shap_seed42_values.npz`.
- Threshold naming: see `AUDIT.md`.

## Stage 3 — summary figures for slides (`--stage 3` → `summary_figures/`)
The global screen is **not yet included** (that run is still in progress).
- `A_roc_overlay`: mean ROC ± 1 SD for within-MED4 CV, YeRI A CV, YeRI B CV (solid), and
  YeRI A/B → MED4-1084 (dashed). Colour = training set. Legend = per-seed AUC mean ± SD.
  Reads the `aggregated/roc_mean_curve.csv` and `per_seed_auc.csv` files written by Stage 2.
- `B_recovery_rate_bars`: % of pairs with Pred_Prob ≥ 0.50, per-seed mean ± SD (100 seeds),
  for 17K and P95 × MED4 / YeRI A / YeRI B. P95 bars are hatched and labelled provisional
  (PAE missing in target set). No MED4-trained → P95 condition exists; it is shown as "not run".
  The MED4 held-out-subset bar (pairs not in the 1,084) applies only to the global screen and
  will be added with it.
- `C_shap_top10_MED4_vs_YeRIA`: mean |SHAP| top 10, seed 42 only, for the MED4-trained
  (01/13) and YeRI A-trained (04–07) models, side by side on a shared x-axis.
- `D_summary_table.csv` / `.png` / `.svg`: every number in A and B (100-seed means and SDs only).

## Global screen — Stage 1 (`--stage 1 --global_screen`)
- `stage1_seed42_check_globalscreen.csv`: same seed-42 check and format as `stage1_seed42_check.csv`.
- `globalscreen_recovery_100seeds.csv`: recovery (% of pairs ≥ threshold) per subset, per-seed
  mean ± SD over 100 seeds, at 0.50 and at each seed's own CV threshold (Youden's J;
  `Decision_Threshold`, checked equal to `metrics_oof.json` `thr_mean`). Agrees with the other
  session's `xgb_globalscreen_20260924/globalscreen_recovery.csv` to ~1e-14 percentage points.

## Global screen — Stage 2 (`--stage 2 --global_screen`)
Same per-condition figures as Stage 2 in `globalscreen_{MED4trained,YeRI_condA,YeRI_condB}/aggregated/`,
**without ROC** (the global screen is unlabelled). SHAP recomputed from each seed-42 model matches the
repo's `shap_mean_abs.csv` to ≤ 1.4e-8. File list: `stage2_figures_globalscreen.txt`.

## 3-panel figures (`--stage 3panel` → `<condition>/aggregated/<condition>_3panel.{png,svg}`)
Same layout as the original `med4_cv_3panel_ensemble_*` figures, redrawn from the rerun data, with the
condition, seeds and n in the title. Covers 01, 04–11, 13, the 3 global-screen conditions, and QT
02/03/12 (supplementary).
- Labelled sets: (1) per-seed AUC histogram with mean ± SD; (2) ensemble ROC from the mean score
  per pair; (3) ensemble score distribution by class with the mean per-seed CV threshold (Youden's J).
- Unlabelled sets: (1) per-seed recovery at 0.50 (all pairs); (2) recovery mean ± SD per subset at
  0.50 and at the CV threshold (Youden's J). Global screen subsets: all / noCAP16453 (+ held-out for
  MED4-trained); 17K and P95 have a single subset. (3) Ensemble score distribution with the 0.50 and
  CV-threshold lines.
- QT sources: 02/03 from `xgb_shap_rerun_20260923/` (CV only; their `predictions.csv` used the dummy
  pred file and is not read). 12 from `xgb_shap_rerun_with_PAE_20260923/12_yeriA_QT2D_to_MED4/`
  (the with-PAE rerun, consistent with 04–11). Condition 12's SHAP is **not used** (labels misaligned).

## Stage 3 update
`B_recovery_rate_bars` and `D_summary_table` now include the global screen (all, noCAP16453, and
MED4-trained held-out pairs shown in a lighter MED4 blue). The global screen has no ROC, so it is not
in `A_roc_overlay`.

## Packaging (`--stage package` → `/share/work/sarah/summary_results_figures_ppt/` + `.zip`)
Copies (not moves) of the representative figures into 01_classifier_performance / 02_recovery /
03_SHAP / 04_supplementary, with descriptive names, `INDEX.csv` (file, source path, condition,
training set, target set, description), `README.md`, and `contact_sheet.pdf` (every PNG, labelled).

## P95 with real PAE (2026-09-24)
- New P95 input: `xgb_runs/p95_inputs_with_PAE_20260924/P95_Boltz25_withPAE_summary.csv` (built by
  `build_p95_with_pae.py` there: 2,915/2,915 matched by ORF pair, 20 non-PAE columns identical, no NaN).
- New runs: `/share/work/sarah/xgb_p95_withPAE_20260924/{07_yeriA_to_P95,11_yeriB_to_P95,14_MED4trained_to_P95}`
  (seeds 4000–4099 / 4100–4199 / 4200–4299; unmodified `_c.py`, `xgb_env_repo_c`, plain shell loop, 3 × 6
  threads; 25 features in all 300 runs). The old P95 runs in `xgb_shap_rerun_with_PAE_20260923/07_*, 11_*` are untouched.
- Conditions 07 and 11 now read the new runs, and 14 (MED4 → P95) was added; none is marked provisional any more.
  Their seed-42 SHAP comes from the seed-42 run with the same training set (01 / 04 / 08).
- The earlier provisional figures for 07/11 are kept in `07_yeriA_to_P95/aggregated_provisional_PAEmissing/` and
  `11_yeriB_to_P95/aggregated_provisional_PAEmissing/`.
- `--stage p95cmp` → `summary_figures/F_p95_before_after_PAE.csv` (recovery before vs after).
- `--stage pae` → `summary_figures/E_pae_distributions.*` and `E_pae_medians.*` (the cross-species PAE shift).
- `stage1_seed42_check.csv` was not regenerated. Its 07/11 recovery columns refer to the old P95 runs; the
  AUC and importance columns depend only on training and are unchanged.
