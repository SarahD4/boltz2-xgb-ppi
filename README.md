# boltz2-xgb-ppi

Protein–protein interaction (PPI) classification from **Boltz-2** structure predictions with **XGBoost**, using
25 per-pair confidence features. The model is trained on the yeast YeRI reference interactome and on the MED4
(*Prochlorococcus*) experimental network. It is tested by internal cross-validation and by transfer to MED4, to the
low-confidence MED4 set (17K) and to the global consensus screen.

## Classifier attribution

The XGBoost classifier is **`af2-3_pair_classifier_w_shap_c.py` from Kourosh Salehi-Ashtiani's repository
https://github.com/kouroshSA/AF3-QuantumTunneling-XGB, commit `c2241ed`** (MIT licence). It is **used unmodified**
(sha256 `8c878e4137e4277cce56a11544ef23bb92ed8a46b048b485cf25c399889be19c`) and included here as a git submodule
pinned to that commit (`external/AF3-QuantumTunneling-XGB`). Everything the classifier computes per run (CV folds,
calibration, Youden threshold, permutation importance, SHAP, `metrics_oof.json`, `predictions.csv`, `model.joblib`) is
the repo script's own output.

**This repository adds only** the Boltz-2 feature inputs, the run scripts, the multi-seed aggregation, the results and
the figures.

```
git clone --recurse-submodules <this repo>      # or: git submodule update --init
```

## The 25 features

Boltz-2 was run with 5 diffusion samples per pair. `scripts/01_extract/boltz_to_af3_summary.py` reads the 5 samples
of each pair and writes one row with 5 statistics of 5 metrics. The column names follow the AF3 summary schema that
the classifier expects.

| Metric | Boltz-2 source (per sample) |
|---|---|
| `ipTM` | confidence JSON `iptm` |
| `pTM` | confidence JSON `ptm` |
| `Ranking` | confidence JSON `confidence_score` (Boltz composite, analogue of AF3 ranking_score) |
| `pLDDT` | confidence JSON `complex_plddt` × 100 |
| `PAE` | mean of the whole `pae_*.npz` matrix (float32) |

| Statistic | Definition over the 5 samples |
|---|---|
| `Best_` | max (min for PAE, lower is better) |
| `Avg_` | mean |
| `SD_` | sample SD (ddof = 1) |
| `High_` / `Low_` | max / min |

All values are rounded to 4 decimals. The classifier is run with `--feature_mode intersection`, so it uses the 25 columns shared by
the training and prediction tables.

## Data (`data/`)

| File | Rows | What |
|---|---|---|
| `yeri/YeRI_PRS.csv` | 1,880 | YeRI positives (Label 1) |
| `yeri/YeRI_RRS_OD.csv` | 1,869 | YeRI held-out random pairs (Label 0): **condition A** negatives |
| `yeri/YeRI_RRS_train.csv` | 1,866 | YeRI training random pairs (Label 0): **condition B** negatives |
| `yeri/_dummy_pred.csv` | 20 | placeholder `--pred_csv` for internal-CV runs (predictions not used) |
| `med4/MED4_PRS_train.csv`, `MED4_RRS_train.csv` | 1,084 + 1,084 | MED4 experimental pairs / random reference pairs |
| `med4/MED4_1084_pred_with_truth.csv` | 2,168 | the two above, concatenated: labelled YeRI → MED4 test set |
| `med4/low_conf_17101.csv` | 17,101 | **17K**: the low-confidence MED4 set (unlabelled) |
| `global_screen/global_screen_boltz_all_25feat.csv` | 3,452 | global consensus screen (unlabelled) |
| `global_screen/global_screen_boltz_noCAP16453_25feat.csv` | 2,075 | same without pairs containing CAP16453 |
| `global_screen/overlap_flags_*.csv` | | which global-screen pairs are in the MED4 training set |
| `upstream/` | | the per-pair summaries the tables are built from (see Run order, step 2) |

The YeRI PAE columns come from the handover summary computed where the PAE matrices are (`upstream/yeri_handover_boltz_summary.csv`).
The PAE matrices themselves (85 GB) were never on this machine, so `upstream/YeRI_full_summary.csv` (our extraction) has empty PAE
columns. YeRI pairs have much higher PAE than every MED4 set (median Best_PAE about 18–19 Å vs 10–12 Å).

Not included: structures, PAE matrices, CIF files.

## Conditions in this repository

All runs: unmodified classifier, env `requirements.txt`, 100 seeds per condition plus one seed-42 `--shap` run.

| ID | Training set | Target | Seeds | Result (100-seed mean ± SD; ensemble) |
|---|---|---|---|---|
| 01 | MED4 (1,084 + 1,084) | internal 5-fold CV | 2000–2099 | AUC 0.7106 ± 0.0047 |
| 04 | YeRI A (PRS + RRS_OD) | internal 5-fold CV | 3000–3099 | AUC 0.7037 ± 0.0035; ens 0.7111 |
| 08 | YeRI B (PRS + RRS_train) | internal 5-fold CV | 3600–3699 | AUC 0.7060 ± 0.0034; ens 0.7137 |
| 05 | YeRI A | MED4 2,168 (labelled) | 3100–3199 | AUC 0.6546 ± 0.0016; ens 0.6555 |
| 09 | YeRI B | MED4 2,168 (labelled) | 3700–3799 | AUC 0.6554 ± 0.0014; ens 0.6561 |
| 06 | YeRI A | 17K (unlabelled) | 3200–3299 | recovery at 0.50: 35.1 % ± 0.3; ens 35.3 % |
| 10 | YeRI B | 17K (unlabelled) | 3800–3899 | recovery at 0.50: 40.8 % ± 0.3; ens 40.8 % |
| GS-A | YeRI A | global screen (unlabelled) | 6100–6199 | recovery at 0.50: 27.0 % ± 0.3 (all), 32.2 % ± 0.4 (noCAP16453) |
| GS-B | YeRI B | global screen (unlabelled) | 6200–6299 | recovery at 0.50: 34.1 % ± 0.4 (all), 36.4 % ± 0.5 (noCAP16453) |

Sources: `results/per_condition_aggregates/*/aggregated/per_seed_auc.csv`,
`results/xgb_shap_rerun_with_PAE_20260923/comparison_3way.csv` (`rerun_c_pae_*` columns),
`results/per_condition_aggregates/globalscreen_recovery_100seeds.csv` (also gives recovery at the Youden threshold).

### Conventions
- **AUC** is the pooled out-of-fold AUC per seed (each seed's 5 folds pooled before scoring). This is our convention.
  The repo script itself reports the mean of the 5 per-fold AUCs.
- **Ensemble** means each pair's probability averaged over the 100 seeds, then scored once.
- **17K and the global screen have no labels.** The result for them is the recovery rate (the share of pairs scoring
  ≥ 0.50) and the score distribution. The 0.50 threshold is used because a Youden threshold set on yeast does not
  transfer across species. Any ROC curve in those condition folders is the *training* CV, not a result on the
  target set.
- **Threshold label.** The repo's `summary.md` calls its threshold "F1-opt", but at `c2241ed` it is Youden's J (see
  `docs/xgb_audit_20260923__AUDIT.md`).
- **Seed 42 is used only for SHAP.** For YeRI B, seed 42's AUC is at about the 3rd percentile of the 100 seeds, but
  its feature-importance ranking is typical (Spearman ρ ≥ 0.98 in every condition; `results/per_condition_aggregates/stage1_seed42_check*.csv`).

## Run order

The scripts are copied **unchanged** from the analysis folders on the lab machine, so they contain the absolute paths
that were used there (`/share/work/sarah/...`). Each subfolder name is the original folder name. To re-run them, edit
the path variables at the top of each script.

1. **Extract features.** `scripts/01_extract/boltz_to_af3_summary.py <boltz_out_dir> -o summary.csv`
   (env `requirements-extract.txt`). Log of the YeRI run: `results/extraction_logs/YeRI_boltz_to_af3.log`.
2. **Build input tables.** `scripts/02_build_inputs/build_input_tables.py` (written 2026-11-04; the original step had no saved script).
   `assemble --out DIR` rebuilds the YeRI, MED4 PRS, MED4 2,168, 17K and global-screen tables from `data/upstream/`.
   `med4_rrs --summary S --out DIR` turns an extracted MED4 RRS summary into `MED4_RRS_train.csv`.
   `check --out DIR` compares the result byte for byte with `data/`.
   The rules are in the script's docstring. Verification result: see "Rebuild check" below.
3. **Train and predict, 100 seeds.** `scripts/03_runs/<folder>/run_hundred_seed_loop.sh` runs one repo-script call per seed,
   where only `--seed` and `--output_dir` change. `run_shap_runs.sh` runs one seed-42 `--shap` call per condition.
   - `xgb_shap_rerun_20260923/`: condition 01 (MED4).
   - `xgb_shap_rerun_with_PAE_20260923/`: conditions 04–10 (YeRI with PAE).
   - `xgb_globalscreen_20260924/`: global screen.
   These scripts also list conditions outside this repository's scope (QT 02/03/12, P95 07/11, MED4 → 17K 13,
   MED4 → global screen). Their outputs are not included here.
4. **Aggregate.** `scripts/04_aggregate/`: `aggregate_and_compare.py` and `aggregate_and_compare_3way.py` (per-seed and
   ensemble metrics, comparison with the earlier runs), and `aggregate_globalscreen.py` (global-screen recovery).
5. **Figures.** `scripts/05_figures/xgb_representative_figures_20260924/make_representative_figures.py --stage 1|2|3panel [--global_screen]`.

The per-seed run folders (100 per condition, about 37 GB with models) are **not included**. Their per-seed metrics are kept in
`results/per_condition_aggregates/`, and the seed-42 runs (including `model.joblib`) are kept in `results/<run folder>/<condition>/shap_seed42/`.

## Where the figures came from

All figures were made by `make_representative_figures.py` from the saved runs. Nothing was retrained for them.

| File in `figures/<condition>/aggregated/` | Stage | Content |
|---|---|---|
| `roc_mean_100seeds.{png,svg}` | 2 | per-seed ROC on a 501-point FPR grid, mean ± 1 SD. OOF for 01/04/08; true MED4 labels for 05/09; training CV for 06/10 |
| `score_distribution_mean_100seeds.*` | 2 | histogram of each pair's 100-seed mean score; positives vs negatives, or 0.50 / Youden lines for the unlabelled sets |
| `perm_importance_top15_100seeds.*` | 2 | mean ± SD over seeds of the repo's `feature_importance_perm.csv` |
| `shap_beeswarm_seed42.*`, `shap_mean_abs_top10_seed42.*` | 2 | SHAP recomputed from seed 42's saved model as the repo does it (matches its `shap_mean_abs.csv` to ≤ 1.4e-8) |
| `<condition>_3panel.*` | 3panel | ROC, score distribution and importance on one page |

The tables behind each figure (`per_seed_auc.csv`, `roc_mean_curve.csv`, `mean_score_per_pair.csv`,
`perm_importance_mean_sd_100seeds.csv`, `shap_mean_abs_seed42.csv`, `shap_seed42_values.npz`) are in
`results/per_condition_aggregates/<condition>/aggregated/`.

## Rebuild check

Run on 2026-11-04, writing to a scratch folder (the stored tables were not touched):

```
qt_env:          boltz_to_af3_summary.py <MED4 RRS structures, 1,084 pairs x 5 samples> -o MED4_RRS_summary.csv
xgb_env_repo_c:  build_input_tables.py med4_rrs --summary MED4_RRS_summary.csv --out OUT
                 build_input_tables.py assemble --out OUT
                 build_input_tables.py check --out OUT
```

**All 10 classifier input tables are byte-identical to `data/`**: YeRI_PRS, YeRI_RRS_OD, YeRI_RRS_train,
_dummy_pred, MED4_PRS_train, MED4_RRS_train (feature extraction from the structures), MED4_1084_pred_with_truth,
low_conf_17101, and both global-screen tables.

Re-extracting the MED4 **PRS** structures the same way reproduces `upstream/MED4_PRS_Boltz_summary_fresh.csv`
except for 29 of 1,084 pairs, which differ by exactly 0.0001 in a PAE column only. This is the 4th-decimal rounding of
the float32 PAE mean, which depends on the numpy build. The stored summary was made under a different numpy than
`qt_env`. The PRS table is therefore built from the stored summary.

Limits of the rebuild:
- The 17K and global-screen summaries cannot be re-extracted here. Only model_0 structures, or no structures at all,
  exist on this machine for those sets, so they are rebuilt from their stored summaries in `data/upstream/`.
- The YeRI PAE columns depend on the handover summary, because the PAE matrices are not on this machine.
- `overlap_flags_*.csv` are copied unchanged and not rebuilt.

## Layout

```
external/   classifier submodule (kouroshSA/AF3-QuantumTunneling-XGB @ c2241ed)
scripts/    01_extract, 02_build_inputs, 03_runs, 04_aggregate, 05_figures
data/       input feature tables (yeri, med4, global_screen) and upstream summaries
results/    seed-42 runs, logs, per-seed and ensemble aggregates, comparison tables
figures/    PNG / SVG figures (kept apart from data/ and results/)
docs/       provenance notes from the original analysis folders
```

## Environments

- `requirements.txt`: classifier and analysis (`xgb_env_repo_c`; Python 3.10.21, xgboost 1.7.6, scikit-learn 1.1.3,
  shap 0.49.1, pandas 2.3.3).
- `requirements-extract.txt`: feature extraction (`qt_env`; Python 3.11.16, numpy 2.2.6, gemmi 0.7.5).

The float32 PAE mean can differ in the last digit between numpy builds. Run the extraction under `requirements-extract.txt` to reproduce
the stored values exactly.

## Data status

The repository is private. The MED4 tables belong to a manuscript that is not yet published.
