# Audit: XGBoost / XGBoost+QT classification work vs. Kourosh's repo

**Scope:** every XGBoost or XGBoost+QT classification run on this machine (`/share/work/sarah/xgb_runs/`), checked against `https://github.com/kouroshSA/AF3-QuantumTunneling-XGB` (local clone: `/share/work/sarah/repos/AF3-QuantumTunneling-XGB`). Read-only audit — nothing was run, re-run, or modified to produce this report. All numbers and paths below were re-read from disk during this audit, not recalled from prior conversation.

**Audit date:** 2026-09-23.

---

## Plain-English summary (read this first)

**No classification run in this engagement used the exact script tracked in `AF3-QuantumTunneling-XGB` unmodified.** Every single one — the within-MED4 Boltz/QT-2D/QT-3D comparison, all three YeRI conditions and all four of their targets, and the two YeRI+QT-2D runs — used `af2-3_pair_classifier_w_shap_d.py`, a file that **is not committed to the repo at all** (`git status` shows it as untracked). It is a one-line-of-substance patch of the repo's own `af2-3_pair_classifier_w_shap_c.py`, made necessary because `c.py`'s `CalibratedClassifierCV(base_estimator=...)` call crashes under the scikit-learn version installed in this session's environment (≥1.9 renamed the argument to `estimator`). The patch is a `try/except` around that one line, identical in spirit to a fix Kourosh's own `af3_cross_validation_v3c.py` already has natively. Nothing else differs — same feature selection, same calibration scheme, same CV, same thresholding. This is a compatibility patch, not a modeling change, but strictly speaking it means **zero** of the classification runs audited here trace to a commit in the named repo for the actual training/scoring code.

**Every run used identical hyperparameters, all at the repo's own defaults**, passed through unchanged: 800 trees, depth 4, learning rate 0.05, subsample/colsample 0.9, 5-fold stratified CV, Youden threshold, sigmoid calibration (`cv=3`), `--feature_mode intersection`. No run ever passed `--shap` or `--early_stopping`. **Consequence: SHAP outputs (`shap_beeswarm.png`, `shap_mean_abs.csv`) were never produced anywhere in this engagement** — confirmed by a filesystem-wide search that returned zero matches. Feature-importance and ROC/PR figures **were** produced every time (they're unconditional in the script, not gated by a flag).

**The Boltz→AF3 conversion step (`boltz_to_af3_summary.py`) is not part of the audited repo either** — it lives in a *different* Kourosh repo (`https://github.com/kouroshSA/boltz`, at `/scratch/share/work/boltz`). It was used byte-identical to that repo's own tracked copy (confirmed with `git diff` — empty) every time it was run. So: Kourosh's own tool, unmodified, just not the repo named in this audit.

**The within-MED4 "0.711 / 0.698 / 0.698" comparison did not reproduce the original benchmark method.** The historical reference numbers (0.7107 / 0.6890 / 0.6878, seeds 42–141) were produced by a *different* repo script, `xgb_cv_crosstest/af3_cross_validation_v3c.py` via `af3_cv_multi_run.py` — found pre-computed on an external drive, not re-executed on this machine this session. The 0.711/0.698/0.698 numbers came from re-running the comparison with `_d.py` (untracked) at a different seed range (2000–2099), and — for the +QT rows specifically — using a *deliberately reconstructed* QT feature table, because the original QT tables in the external-drive package were found during this engagement to carry a different (and inconsistent) set of "Boltz" columns than the Boltz-only table. That reconstruction was a documented, flagged decision at the time, not a hidden change, but it does mean the QT-2D/QT-3D numbers here are **not** a reproduction of Kourosh's original QT comparison — they're a from-scratch redo with a bug fixed.

**The hub-depletion run does not exist anywhere on this machine.** A filesystem-wide search (repeated fresh for this audit) for anything matching `PRS_hub_test`, `RRS_hub_test`, `hub_deplet*`, or similar found nothing — no script, no data, no output, no log. It was referenced in conversation as prior precedent but was never actually run here, and I was never given its source data or methodology. This must be treated as **missing**, not as "ran but results not found."

**The multi-seed orchestration itself (`multiseed_wrapper.py`) is not Kourosh's** — it's a local script in `xgb_runs/`, not tracked in any repository. It doesn't alter modeling logic (it just loops the classifier script over seeds and aggregates), but it's worth knowing it exists outside version control. Its own docstring claims it calls `af2-3_pair_classifier_w_shap_c.py`; in every actual invocation found on disk it was passed `_d.py` instead — the docstring is stale, not a description of what ran.

**QT feature computation used the repo's own scripts unmodified** (`add_quantum_features_to_af3_qutipwindow.py`, `compute_qtunneling_qutip_simulation_v4.py`, `extract_af_multimer_atomic_info.py` — `git diff` against the repo is empty for all three). However, the *orchestration* across parallel workers did **not** use the repo's own `run_qt_2gpu.py` — that script isn't in this repo (or the `boltz` repo) at all; it only ever existed in a separately-packaged supplement, and it targets 2 GPUs, whereas this machine has 1. A different, locally-written 8-way parallel chunk launcher was used instead, calling the same unmodified `add_quantum_features_to_af3_qutipwindow.py` directly.

---

## STEP 1 — The repo(s) as reference

Two separate Kourosh repositories were involved; the audit request named only the first.

### `AF3-QuantumTunneling-XGB`
- Local clone: `/share/work/sarah/repos/AF3-QuantumTunneling-XGB`
- Remote: `https://github.com/kouroshSA/AF3-QuantumTunneling-XGB.git`
- **HEAD commit: `c2241ed1f133b0c3ee7ee2adeddccc19c4922f83`**, branch `main`, up to date with `origin/main`.
- Working tree: clean except one **untracked** file, `af2-3_pair_classifier_w_shap_d.py` (not part of the repo — see below).

Tracked files (`git ls-files`):
```
add_quantum_features_to_af3_qutipwindow.py
af2-3_pair_classifier_w_shap_c.py
AF3_alphafold_interaction_analyzer.py
AF3_and_quantum_feature_summaries.docx
CITATION.cff
compute_qtunneling_qutip_simulation_v4.py
extract_af_multimer_atomic_info.py
LICENSE / LICENSE.md
QT_METRICS.md
README.md
SUMMARY.md
xgb_cv_crosstest/af3_cross_validation_v3c.py
xgb_cv_crosstest/af3_cv_multi_run.py
xgb_cv_crosstest/README.md
xgb_cv_crosstest/xgb_cross_multiseed.py
```

#### `af2-3_pair_classifier_w_shap_c.py` — the classification script actually used everywhere (via its untracked `_d.py` copy)
Trains a calibrated XGBoost classifier on labeled PRS/RRS tables, 5-fold-CV-evaluates it, then scores an unlabeled prediction set with the final model trained on all rows.

- **Outputs (always, unconditional):** `metrics_oof.json`, `metrics_train.json`, `cv_predictions.csv` (RowID, Label, Fold, OOF_Prob, OOF_Threshold), `roc_oof.png`, `pr_oof.png`, `roc_train.png`, `pr_train.png`, `feature_importance_perm.csv` + `.png` (permutation importance), `predictions.csv` (scored pred-set + Pred_Prob/Pred_Label), `predictions_bar_graph.png`, `model.joblib`, `summary.md`.
- **Outputs only if `--shap` is passed:** `shap_beeswarm.png`, `shap_mean_abs.csv` (or `shap_error.txt`/`shap_plot_error.txt` on failure).
- **Default parameters** (from `add_argument` calls, `af2-3_pair_classifier_w_shap_c.py:368-389`): `--seed 42`, `--cv_splits 5`, `--threshold_strategy youden`, `--n_estimators 800`, `--learning_rate 0.05`, `--max_depth 4`, `--subsample 0.9`, `--colsample_bytree 0.9`, `--feature_mode intersection`, `--shap` off, `--early_stopping` off. Calibration: `CalibratedClassifierCV(..., method="sigmoid", cv=3)`, always on unless `--early_stopping` is used (which swaps to an uncalibrated pipeline).
- Feature set: numeric-column intersection (or union) of the PRS and RRS input tables, excluding `Label`.

#### `xgb_cv_crosstest/af3_cross_validation_v3c.py` — a *different* script, used only for the historical reference numbers (not re-run this session)
One stratified K-fold CV run with OOF metrics/plots/SHAP support.
- Code-level argparse default for `--threshold_strategy` is `"f1"` (`af3_cross_validation_v3c.py:637`) — but the repo's own `xgb_cv_crosstest/README.md` documents youden as the intended default and instructs `--threshold_strategy youden` be passed explicitly. The historical 0.7107/0.6890/0.6878 run's own recorded config confirms `youden` was used.
- Other defaults identical to `_c.py`: `n_folds=5`, `seed=42`, `n_estimators=800`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.9`, `colsample_bytree=0.9`, calibration on by default (`--no_calibration` to disable), `min_calibration_samples=200`.
- Its `build_pipeline()` (`af3_cross_validation_v3c.py:277-306`) **already contains** the same `try/except CalibratedClassifierCV(estimator=...) / except TypeError: base_estimator=...` fallback that `_d.py` had to add to `_c.py` — this script never needed patching for the sklearn version in use here.

#### `xgb_cv_crosstest/af3_cv_multi_run.py` — multi-seed wrapper around `v3c.py`
Loops `af3_cross_validation_v3c.py` over `--n_runs` seeds (**default 100**, starting at `--seed`, default 42), aggregates mean±std, writes `summary/aggregate_metrics.json`, `aggregate_summary.txt`, `command.md`, and several plots (bar/histogram/pie/metrics-comparison). This is the tool that produced the historical within-MED4 0.7107/0.6890/0.6878 numbers, seeds 42–141.

#### `xgb_cv_crosstest/xgb_cross_multiseed.py` — standalone cross-dataset multiseed tool (not used in this engagement)
A short, self-contained script (no imports from the other files): trains **N seeds** (default 100, `seed0` default 42) of a plain, **uncalibrated** `XGBClassifier(n_estimators=800, learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.9, n_jobs=8)` on a fixed (pos,neg) set, scores a fixed held-out (test_pos,test_neg) set every seed, reports per-seed ROC/PR-AUC mean±std plus the seed-ensemble AUC. **Outputs only** `xgb_<label>_multiseed_metrics.txt` and `_perseed.csv` — no ROC/PR plots, no feature importance, no SHAP, no model.joblib, no per-row prediction file. Not used for any analysis in this audit (confirmed: no output files matching its naming convention exist under `xgb_runs/`).

#### QT pipeline scripts (tracked, unmodified — `git diff` empty)
- `add_quantum_features_to_af3_qutipwindow.py` — orchestrates one pair's QT feature computation: locates its CIF, runs `extract_af_multimer_atomic_info.py` for interface contacts, runs the qubit simulator, merges QT features onto the AF3 summary. Reads exactly one structure per pair (`model_0`), no confidence JSON/npz.
- `compute_qtunneling_qutip_simulation_v4.py` — the sliding-window qubit simulator (charge-aware XXZ Hamiltonian, `--dimension 1D/2D/3D`).
- `extract_af_multimer_atomic_info.py` — cross-chain heavy-atom contact extraction from a CIF.

#### `AF3_alphafold_interaction_analyzer.py`
Present in the repo, not implicated in any classification run audited here (no output files traced to it) — not further audited.

### `boltz` (a *different* Kourosh repo — not the one named in the audit request)
- Local clone: `/scratch/share/work/boltz`
- Remote: `https://github.com/kouroshSA/boltz.git`
- **HEAD commit: `528a87a69e7be4344908435c5ba990c1c0ef84c7`** ("boltz_to_af3_summary: drop Category/N_Chains/Total_Length by default")
- Working tree clean except one untracked, unrelated `Claude-readme.md`.
- Contains `tools/boltz_to_af3_summary.py` — the Boltz-output → AF3-style-summary converter used for **every** Boltz→AF3 conversion in this engagement (MED4 PRS/RRS, YeRI PRS/RRS-OD/RRS-train, P95). `git diff` against this commit for that file is empty — used byte-identical to the repo.
- Converts Boltz `confidence_*_model_N.json` (+ optional `pae_*.npz`) into 25 AF3-style metric columns (`Best/Avg/SD/High/Low` × `ipTM/pTM/Ranking/pLDDT/PAE`); `Category`/`N_Chains`/`Total_Length` dropped by default per this commit.

### Not found in either repo
- `run_qt_2gpu.py` — the 2-GPU QT orchestration wrapper referenced in an external supplement package. Not tracked in `AF3-QuantumTunneling-XGB` or `boltz`. **Not used in this engagement** — QT computation used a locally-written 8-way parallel chunk launcher calling `add_quantum_features_to_af3_qutipwindow.py` directly (this machine has 1 GPU, not 2).
- Any hub-depletion script or data (`PRS_hub_test`/`RRS_hub_test` or similar). Searched fresh for this audit across the full filesystem — nothing found.

---

## STEP 2 — What was actually run

Evidence source for every row below: the `## Command` block inside each batch's `seed_<N>/summary.md` (auto-written by the classifier script itself, one per seed — spot-checked the first seed of every batch; command is identical across all seeds in a batch except `--seed`/`--output_dir`), cross-checked against `aggregate_summary.json`'s `n_seeds_succeeded` and the actual `seed_*` directory names on disk. All 19 multiseed batches below independently confirm **100/100 seeds succeeded, 0 logged errors**.

| # | Analysis | Batch dir(s) | Seeds (verified from disk) | `--prs_csv` / `--rrs_csv` | `--pred_csv` |
|---|---|---|---|---|---|
| 1 | within-MED4 Boltz-only CV (+score 17K) | `med4_cv_multiseed_100` | 2000–2099 | `med4_inputs/MED4_{PRS,RRS}_train.csv` | `med4_inputs/low_conf_17101.csv` |
| 2 | within-MED4 full-train → 17K | `med4_fulltrain_multiseed_100` | 2100–2199 | same as #1 | same as #1 |
| 3 | within-MED4 +QT-2D CV | `med4_cv_BoltzQT2D_multiseed_100` | 2000–2099 | `med4_inputs/MED4_{PRS,RRS}_BoltzQT2D_train.csv` | dummy (20-row; batch is CV-only) |
| 4 | within-MED4 +QT-3D CV | `med4_cv_BoltzQT3D_multiseed_100` | 2000–2099 | `med4_inputs/MED4_{PRS,RRS}_BoltzQT3D_train.csv` | dummy |
| 5 | YeRI Condition A internal CV | `yeri_condA_cv_multiseed_100` | 3000–3099 | `yeri_inputs/YeRI_PRS.csv` / `YeRI_RRS_OD.csv` | dummy |
| 6 | YeRI Condition A → MED4-1084 | `yeri_condA_to_MED4_multiseed_100` | 3100–3199 | same | `yeri_inputs/MED4_1084_pred_with_truth.csv` |
| 7 | YeRI Condition A → 17K | `yeri_condA_to_17K_multiseed_100` | 3200–3299 | same | `med4_inputs/low_conf_17101.csv` |
| 8 | YeRI Condition A → P95 | `yeri_condA_to_P95_multiseed_100` | 4000–4099 | same | `yeri_inputs/P95_Boltz25_summary.csv` |
| 9 | YeRI Condition B internal CV | `yeri_condB_cv_multiseed_100` | 3600–3699 | `YeRI_PRS.csv` / `YeRI_RRS_train.csv` | dummy |
| 10 | YeRI Condition B → MED4-1084 | `yeri_condB_to_MED4_multiseed_100` | 3700–3799 | same | `MED4_1084_pred_with_truth.csv` |
| 11 | YeRI Condition B → 17K | `yeri_condB_to_17K_multiseed_100` | 3800–3899 | same | `low_conf_17101.csv` |
| 12 | YeRI Condition B → P95 | `yeri_condB_to_P95_multiseed_100` | 4100–4199 | same | `P95_Boltz25_summary.csv` |
| 13 | YeRI Condition C (merged, archived) internal CV | `yeri_condC_merged_cv_multiseed_100` | 3300–3399 | `YeRI_PRS.csv` / `YeRI_RRS_B_combined.csv` | dummy |
| 14 | YeRI Condition C → MED4-1084 | `yeri_condC_merged_to_MED4_multiseed_100` | 3400–3499 | same | `MED4_1084_pred_with_truth.csv` |
| 15 | YeRI Condition C → 17K | `yeri_condC_merged_to_17K_multiseed_100` | 3500–3599 | same | `low_conf_17101.csv` |
| 16 | YeRI Condition A + QT-2D internal CV | `yeri_condA_QT2D_cv_multiseed_100` | 5000–5099 | `YeRI_PRS_BoltzQT2D.csv` / `YeRI_RRS_OD_BoltzQT2D.csv` | dummy |
| 17 | YeRI Condition A + QT-2D → MED4-1084 | `yeri_condA_QT2D_to_MED4_multiseed_100` | 5100–5199 | same | `MED4_1084_pred_with_truth_BoltzQT2D.csv` |
| 18 | YeRI Condition B + QT-2D internal CV | `yeri_condB_QT2D_cv_multiseed_100` | 5200–5299 | `YeRI_PRS_BoltzQT2D.csv` / `YeRI_RRS_train_BoltzQT2D.csv` | dummy |
| 19 | YeRI Condition B + QT-2D → MED4-1084 | `yeri_condB_QT2D_to_MED4_multiseed_100` | 5300–5399 | same | `MED4_1084_pred_with_truth_BoltzQT2D.csv` |

All 19 batches: every single `--seed`-varying command otherwise identical — `--classifier_script .../af2-3_pair_classifier_w_shap_d.py`, `--feature_mode intersection`, no `--shap`, no `--early_stopping`, no `--threshold_strategy` override (→ repo default `youden`), no hyperparameter overrides (→ repo defaults 800/0.05/4/0.9/0.9), launched via `python /share/work/sarah/xgb_runs/multiseed_wrapper.py` (not a repo file).

**One filesystem inconsistency found and explained:** the `summary.md` files inside `yeri_condC_merged_*` still show `--output_dir .../yeri_condB_...` in their embedded Command text (e.g. `yeri_condC_merged_cv_multiseed_100/seed_3300/summary.md` literally reads `--output_dir /share/work/sarah/xgb_runs/yeri_condB_cv_multiseed_100/seed_3300`). This is because those three batches were originally run under `condB_*` names and later **renamed on disk** (`mv`, no re-run) to `condC_merged_*` to make room for a redefined Condition B — the text baked into the old summary.md files wasn't rewritten by the rename. The data and results are unaffected; only the embedded provenance string is stale. Confirmed no other batch has this inconsistency.

### Predates the audited MED4/YeRI work (also XGBoost, also this machine, listed for completeness)
`multiseed_100` (seeds 42–141), `multiseed_100_fulltrain` (seeds 1000–1099), `test3seed` (seeds 42–44) — all `_d.py` via `multiseed_wrapper.py`, training on `prs_yeast_xval.csv`/`rrs_yeast_xval.csv` (14-feature ipSAE-based schema, unrelated to the 25/51-column Boltz/QT schema used everywhere else), predicting against `summary_ipsae.csv` (the original ipSAE-schema P95 file — distinct from `P95_Boltz25_summary.csv` used in rows 8/12 above).

### Boltz→AF3 conversions performed
Run via `python /scratch/share/work/boltz/tools/boltz_to_af3_summary.py <structures_dir> -o <out>.csv`, no flags beyond `-o` (so `--keep-legacy-cols` never used, matching every downstream feature table's 25-column-only schema). Applied to: `/share/work/sarah/Boltz/MED4_PRS` (1084/1084 pairs), `/share/work/sarah/Boltz/YeRi_full_set_structures` (5615/5640 pairs — 25 missing, pre-existing gap unrelated to the converter), and the P95 structures under `p95_full_structures_20260901_all` (2915/2915). **No separate invocation log file exists for these** (they were run interactively; provenance rests on the output files' verified schema/row-counts and on the converter's own deterministic, unmodified code — not on a saved shell-history entry). MED4_RRS was **not** re-converted from raw structures on this machine (188/1084 of its raw structure dirs are empty placeholders); the pre-existing `MED4_RRS_Boltz.csv` from a separate supplement package was used instead, spot-verified against 5 pairs' worth of local raw structures via this same converter (exact match).

### Hub-depletion
**Not found. Not run.** Confirmed by a fresh, full-filesystem search for this audit (`PRS_hub_test`, `RRS_hub_test`, `hub_deplet*`, `*hub*test*`) — zero matches other than unrelated substrings (`github`, `shub`, sklearn's Huber regressor). No script, table, or output exists anywhere on this machine or the connected HPC scratch space that was checked.

---

## STEP 3 — Comparison table

"Repo" = `AF3-QuantumTunneling-XGB` @ `c2241ed1`, the repo named in the audit request, unless noted. Boltz→AF3 conversions are checked against the separate `boltz` repo @ `528a87a`.

| Analysis | Repo script used? | Commit | Parameters vs. repo defaults | Boltz→AF3 conversion via repo's converter? | SHAP + figures produced? |
|---|---|---|---|---|---|
| within-MED4 Boltz-only CV/full-train (rows 1–2) | **Modified copy** (`_d.py`, untracked) | `c2241ed1` (repo state `_d.py` was copied from) | None differ — all repo defaults (800/0.05/4/0.9/0.9, 5-fold, youden, intersection) | Yes — `boltz` repo `528a87a`, unmodified, MED4_PRS only (MED4_RRS from a verified pre-existing table, see Step 2) | SHAP: **no** (`--shap` never passed). Figures: yes — `roc_oof.png`, `pr_oof.png`, `roc_train.png`, `pr_train.png`, `feature_importance_perm.png`, `predictions_bar_graph.png` in every `seed_*/`; custom 3-panel/score-distribution PNGs also built (non-repo aggregation scripts) |
| within-MED4 +QT-2D / +QT-3D CV (rows 3–4) | **Modified copy** (`_d.py`) | `c2241ed1` | Same as above. **Feature table differs from Kourosh's own QT comparison**: QT columns joined onto the verified Boltz-25 table rather than reusing the external-drive package's own BoltzQT table (that table's non-QT columns were found to mismatch the Boltz-only table during this engagement — documented at the time, not silently changed) | QT features via repo's `add_quantum_features_to_af3_qutipwindow.py` + `compute_qtunneling_qutip_simulation_v4.py`, unmodified — but **not Boltz→AF3 conversion** (that part reuses the already-converted Boltz-25 columns); QT itself was never in the `boltz` repo's converter to begin with | Same as above — no SHAP; standard figures + custom comparison figures produced |
| Historical reference (0.7107/0.6890/0.6878, seeds 42–141) | **Repo script, unmodified** (`xgb_cv_crosstest/af3_cross_validation_v3c.py` via `af3_cv_multi_run.py`) | Unknown — pre-computed result found on an external drive package, not re-executed this session; no commit hash recorded in that package's own output files | `--threshold_strategy youden` explicitly (per its own recorded config); other params match repo defaults | Yes, per that package's own documentation (not independently re-verified this session — drive not mounted during this audit) | Unknown — not present in the snapshot copy taken of that package; **not verifiable from files on this machine right now** |
| YeRI Condition A/B/C — internal CV, →MED4-1084, →17K, →P95 (rows 5–15) | **Modified copy** (`_d.py`) | `c2241ed1` | None differ from repo defaults | Yes — `boltz` repo `528a87a`, unmodified, on `YeRi_full_set_structures` (5615/5640 pairs; 25 pre-existing gaps, unrelated to converter) | SHAP: no. Figures: yes, same standard set per seed + custom cross-condition comparison figures |
| YeRI Condition A/B + QT-2D — internal CV, →MED4-1084 (rows 16–19) | **Modified copy** (`_d.py`) | `c2241ed1` | None differ from repo defaults. QT-2D features are a first-time computation for these pairs (never computed for YeRI before this engagement) | QT via repo's tracked, unmodified QT scripts; parallelized with a **locally-written** 8-way chunk launcher, not the (non-repo, 2-GPU-only) `run_qt_2gpu.py` | SHAP: no. Figures: yes, same standard set + custom comparison figures |
| MED4-trained → 17K, 50.2% (row 2, restated as the "recovery rate" framing) | Same as row 2 — identical run, re-reported with a different headline metric, not a separate run | `c2241ed1` | Same as row 2 | Same as row 2 | Same as row 2 |
| Hub-depletion | **N/A — never run** | N/A | N/A | N/A | N/A |

---

## Everything flagged (consolidated)

1. **The one script used for every classification run in this audit is not committed to the named repo.** `af2-3_pair_classifier_w_shap_d.py` is untracked. Its only functional difference from the repo's tracked `af2-3_pair_classifier_w_shap_c.py` is a `try/except` around `CalibratedClassifierCV(base_estimator=... )` → `estimator=...` for a scikit-learn API rename (verified via `diff`; the rest of the ~650-line file is byte-identical). Its `--shap` code path still references the old `.base_estimator` attribute and was never exercised (no run used `--shap`).
2. **The Boltz→AF3 converter is from a different Kourosh repo** (`kouroshSA/boltz`, not `kouroshSA/AF3-QuantumTunneling-XGB`), used unmodified.
3. **The within-MED4 QT comparison did not reuse Kourosh's original QT feature tables** — it rebuilt them by joining QT columns onto the independently-verified Boltz-25 table, because the original tables' non-QT columns were found to be inconsistent with the Boltz-only baseline. This was a deliberate, documented fix at the time, but means the 0.698/0.698 numbers are not a like-for-like reproduction of Kourosh's 0.6890/0.6878.
4. **The historical 0.7107/0.6890/0.6878 benchmark was never re-executed on this machine** — it's a pre-existing result found on external storage, produced by a different script (`af3_cross_validation_v3c.py`, not `_d.py`) at a different seed range (42–141, not 2000–2099). No commit hash or SHAP/figure inventory could be verified for it from files present on this machine at audit time (the external drive was not mounted during this audit).
5. **No SHAP output exists anywhere in this engagement** — confirmed by filesystem search. This is a real gap against the repo's advertised capability (`--shap`), not a bug; the flag was simply never passed.
6. **`run_qt_2gpu.py` (the repo family's documented 2-GPU QT orchestrator) was never used** — a local, unreviewed-by-Kourosh 8-way parallel launcher was written instead, calling the same underlying unmodified QT scripts directly. Functionally equivalent in principle; not the same code path.
7. **`multiseed_wrapper.py` (the seed-looping orchestrator used for all 19+ batches) is not part of any Kourosh repo** and its docstring is stale (says it calls `_c.py`; every real invocation used `_d.py`).
8. **Three result directories carry a stale embedded command string** (`yeri_condC_merged_*`) from a post-hoc directory rename — cosmetic, does not affect the underlying computation or data.
9. **Hub-depletion: not found, not run, unverifiable.** Treated as missing per instruction, not guessed at.
10. **QT feature computation (the scripts themselves) is unmodified and repo-tracked** for every QT run in this audit — this part matches the repo exactly.
11. **Every classification run's non-script parameters (CV folds, seed count per batch, n_estimators, depth, learning rate, subsample, colsample, calibration, threshold strategy, feature-selection mode) matched the repo's own defaults with zero manual overrides**, across all 19 audited batches.

---

*Report generated by read-only inspection on 2026-09-23. No files in `xgb_runs/`, the `AF3-QuantumTunneling-XGB` repo, or the `boltz` repo were modified, run, or re-run to produce this document. Nothing was committed or pushed.*

---

## Addendum (2026-09-23, same day) — `multiseed_wrapper.py` record, and the unmodified-repo rerun's environment work

### `multiseed_wrapper.py` — explicit record, as requested

Location: `/share/work/sarah/xgb_runs/multiseed_wrapper.py`. **Not part of any Kourosh repository** — not `AF3-QuantumTunneling-XGB`, not `boltz`, not under version control anywhere on this machine (`xgb_runs/` is not a git repository).

- **Its docstring says:** *"multiseed_wrapper.py -- run af2-3_pair_classifier_w_shap_c.py N times with different seeds..."* — i.e., it documents itself as calling the repo's tracked, unmodified `_c.py`.
- **What it actually did, every single time it was invoked (all 19 batches in the STEP 2 table above, plus the 3 pre-existing yeast-xval batches):** called `_d.py` — the untracked local patch — via its `--classifier_script` argument, which is caller-supplied, not hardcoded. The docstring was simply never updated after `_d.py` was created; it does not reflect what ran.
- It does not alter modeling logic itself — it is a thin subprocess loop (one `_c/d.py` invocation per seed) plus a post-hoc aggregation step (mean/std of each seed's own reported OOF AUC, plus a freshly-computed pooled-OOF AUC from each seed's `cv_predictions.csv`). All of the actual training/CV/calibration/thresholding happens inside whichever classifier script it's pointed at.

### Repo re-read for the SHAP/unmodified-script rerun (Stage 1 of that request)

- Re-pulled `AF3-QuantumTunneling-XGB`: already at `c2241ed1f133b0c3ee7ee2adeddccc19c4922f83` (no upstream changes).
- Confirmed the repo has **two unrelated wrapper/multi-seed stories that don't compose**: `af2-3_pair_classifier_w_shap_c.py` (single-seed, has `--shap` and `--pred_csv`) vs. `xgb_cv_crosstest/af3_cv_multi_run.py` → `af3_cross_validation_v3c.py` (100-seed loop, but **zero SHAP code** — grepped, no matches — and **no `--pred_csv` or any external-scoring argument at all**, CV-only against the training data). Confirmed via full argparse listing and full-file grep, not inferred.
- Confirmed **no script anywhere in the repo loads a saved `model.joblib`** (`grep -rl joblib.load` → empty) — SHAP only ever runs inline against the just-fit in-memory pipeline inside `_c.py`, gated by `--shap` at invocation time. There is no offline/from-saved-model SHAP path.
- Confirmed the scikit-learn version boundary directly from source comments: `_c.py` hardcodes `CalibratedClassifierCV(base_estimator=...)` with no fallback; the repo's own (separately-patched) `v3c.py` comment states *"Use base_estimator for sklearn < 1.2, estimator for >= 1.2"*; `_c.py`'s own SHAP-block comment says *"In sklearn 1.0.2, it's 'base_estimator'"*. → **scikit-learn < 1.2 required to run `_c.py` unmodified.**

### New environment: `/share/work/sarah/envs/xgb_env_repo_c`

Created specifically so `af2-3_pair_classifier_w_shap_c.py` runs **completely unmodified** — no `_d.py`, no code edits.

| package | version | why |
|---|---|---|
| python | 3.10 | — |
| scikit-learn | **1.1.3** | pinned `<1.2` per the source-code evidence above; 1.1.3 is the latest release still inside that window |
| numpy | 1.26.4 | sklearn 1.1.3's compiled extensions (`sklearn.utils.murmurhash`) are built against the pre-2.x numpy ABI — numpy 2.2.6 (pip's default resolve) raised `ValueError: numpy.dtype size changed, may indicate binary incompatibility` on `import sklearn`. Downgrading to `numpy<2` fixed it. |
| scipy | 1.10.1 | pinned alongside numpy for the same ABI-era reason |
| xgboost | **1.7.6** | see below — a **second, independent** compatibility issue, unrelated to scikit-learn |
| shap | 0.49.1 | latest available; not the source of the issue below |
| pandas, matplotlib, joblib, gemmi | latest resolved | no compatibility issues found |

**Second incompatibility found and fixed by version choice alone (no code touched):** with xgboost 3.2.0 (pip's default resolve), the smoke test's `--shap` run completed the CV/training/prediction stages correctly but **silently failed to produce `shap_beeswarm.png`/`shap_mean_abs.csv`**, writing `shap_error.txt` instead: `could not convert string to float: '[5E-1]'`. This is `shap.TreeExplainer` failing to parse XGBoost's internal `base_score` model-config string (XGBoost ≥2.x stores it as a bracketed scientific-notation string, e.g. `"[5E-1]"`, which this version of `shap` cannot parse) — an XGBoost↔SHAP version mismatch, nothing to do with scikit-learn or with `_c.py` itself. Re-installing **xgboost 1.7.6** (pre-dating that internal `base_score` format change) in the same environment fixed it: rerunning the identical unmodified command produced a real `shap_beeswarm.png` (247 KB) and a fully-populated `shap_mean_abs.csv` (all 25 features ranked by mean |SHAP|), confirmed by inspecting both files directly.

**Consequence flagged for the upcoming rerun:** this environment's XGBoost (1.7.6) is a materially older major version than the one used for every original run in `xgb_runs/` (`/share/work/sarah/envs/xgb_env`, xgboost 3.4.1 at the time of the original MED4/YeRI batches). XGBoost's histogram tree-construction internals have changed across that version gap. Reusing the *same* seed values as the original runs removes one variable, but **do not expect bit-identical AUCs even where everything else matches** — some numeric drift from the xgboost version alone is expected and will be visible in the Stage 5 comparison. This is called out here in advance so it isn't mistaken for a methodology error when it shows up.

Full end-to-end smoke test (30 PRS + 30 RRS rows, 20 pred rows, real MED4 data, `--seed 42 --shap`) confirmed: all 15 standard output files plus `shap_beeswarm.png` and `shap_mean_abs.csv` written correctly, unmodified script, no errors. Smoke-test scratch files removed after verification; nothing from it was kept.

*No files in either repo were modified by this environment work. Nothing committed or pushed.*

---

## Addendum 2 (2026-09-23, same day) — Category / N_Chains / Total_Length exclusion audit

**Read-only. Nothing run, re-run, or modified.** Scope: confirm, per condition, that all three of `Category`, `N_Chains`, `Total_Length` (not just length) were excluded from every XGBoost and XGBoost+QT run. Evidence pulled from output files (`feature_importance_perm.csv`, `metrics_oof.json`/`metrics_train.json`, `summary.md`, batch `.log` files) and from the actual input CSV headers on disk — not recalled from code, and not assumed from the earlier converter-commit note in Step 1 above.

### Bottom line

**All three columns are excluded, for every condition, at every stage checked.** They don't appear as trained features (verified directly in `feature_importance_perm.csv` for all 19 batches), and — one level upstream of that — they aren't even present in the CSV files handed to the classifier (`--prs_csv`/`--rrs_csv`/`--pred_csv`), verified by reading the header row of every file in `med4_inputs/` and `yeri_inputs/`. So the exclusion isn't something the classifier's own feature-selection logic has to do at run time in this engagement; the columns were removed one step earlier, by the Boltz→AF3 converter, before the classifier ever saw a file.

### Q1 — Actual trained feature list per condition (from output files, not code)

| Condition | Batch dir(s) checked | `feature_importance_perm.csv` feature count | `summary.md` "#Features used" (cross-check) | Category / N_Chains / Total_Length present? |
|---|---|---|---|---|
| within-MED4 Boltz-only (CV) | `med4_cv_multiseed_100` | 25 | 25 | **No** — 0 matches |
| within-MED4 Boltz-only (full-train → 17K) | `med4_fulltrain_multiseed_100` | 25 | 25 | **No** |
| within-MED4 +QT-2D (CV) | `med4_cv_BoltzQT2D_multiseed_100` | 51 | 51 | **No** |
| within-MED4 +QT-3D (CV) | `med4_cv_BoltzQT3D_multiseed_100` | 51 | 51 | **No** |
| YeRI Condition A — internal CV, →MED4-1084, →17K, →P95 | `yeri_condA_cv_*`, `yeri_condA_to_MED4_*`, `yeri_condA_to_17K_*`, `yeri_condA_to_P95_*` | 25 (same train CSVs across all 4) | 25 | **No** |
| YeRI Condition B — internal CV, →MED4-1084, →17K, →P95 | `yeri_condB_cv_*`, `yeri_condB_to_MED4_*`, `yeri_condB_to_17K_*`, `yeri_condB_to_P95_*` | 25 (same train CSVs across all 4) | 25 | **No** |
| YeRI Condition C (merged, archived) — internal CV, →MED4-1084, →17K | `yeri_condC_merged_cv_*`, `yeri_condC_merged_to_MED4_*`, `yeri_condC_merged_to_17K_*` | 25 (same train CSVs across all 3) | 25 | **No** |
| YeRI Condition A + QT-2D — internal CV, →MED4-1084 | `yeri_condA_QT2D_cv_*`, `yeri_condA_QT2D_to_MED4_*` | 51 | 51 | **No** |
| YeRI Condition B + QT-2D — internal CV, →MED4-1084 | `yeri_condB_QT2D_cv_*`, `yeri_condB_QT2D_to_MED4_*` | 51 | 51 | **No** |

Method: `grep -rl -iE "category|n_chains|total_length" /share/work/sarah/xgb_runs/*/seed_*/feature_importance_perm.csv` across **all** seed directories of **all 19** batches returned zero matches — not just spot-checked, every batch's every seed. Feature counts (25 for Boltz-only, 51 for Boltz+QT2D/QT3D) were pulled directly from a representative `feature_importance_perm.csv` per distinct train-CSV pairing and cross-checked against the "#Features used" line each `summary.md` writes at run time (identical in both places, every batch checked). `metrics_oof.json`/`metrics_train.json` do not themselves record a feature list (they're metrics-only); the batch-level `.log` files also don't print one — `feature_importance_perm.csv` + `summary.md` are the only output artifacts that carry this information, and both agree.

Two batches share every train CSV with a sibling in the table above but a different `--pred_csv` (e.g. YeRI Condition A's four rows, Condition B's four rows, Condition C's three rows) — the feature set is fixed by `--prs_csv`/`--rrs_csv` alone (`feature_mode intersection` of their numeric columns), so these rows are reported once per shared train-CSV pair rather than duplicated per cross-test target; each cross-test's own `feature_importance_perm.csv` was still individually checked and is identical within its group.

### Q2 — Were these columns in the input CSVs, and if not, who dropped them?

**Not present in any input CSV passed to the classifier.** Checked the header row of every file in `/share/work/sarah/xgb_runs/med4_inputs/*.csv` (11 files) and `/share/work/sarah/xgb_runs/yeri_inputs/*.csv` (13 files) — the full set of `--prs_csv`/`--rrs_csv`/`--pred_csv` arguments used across all 19 batches — for `Category`, `N_Chains`, `Total_Length` (case-insensitive). Zero matches in any of the 24 files.

**Dropped by the converter, before the classifier ever ran — not by the classifier's own preprocessing.** Exact code location: `/scratch/share/work/boltz/tools/boltz_to_af3_summary.py` (repo `kouroshSA/boltz` @ `528a87a69e7be4344908435c5ba990c1c0ef84c7`, commit message: *"boltz_to_af3_summary: drop Category/N_Chains/Total_Length by default"*):

- Lines 39–42: `COLS` (the CSV's actual output schema) no longer lists `Category`/`N_Chains`/`Total_Length`; they were moved into a separate `LEGACY_COLS = ["Category", "N_Chains", "Total_Length"]` list, only appended to the write schema if `--keep-legacy-cols` is passed.
- Lines 126–128: the converter still **computes** all three internally for every pair (`row["Category"] = category(...)`, `row["N_Chains"] = n_chains`, `row["Total_Length"] = total_len`) — they exist in memory.
- Line ~140: `csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")`, where `cols = COLS` unless `--keep-legacy-cols` was passed. `extrasaction="ignore"` silently drops any row key not in `fieldnames` — so `row["Category"]` etc. are computed, then discarded at write time.
- Confirmed via `git show 528a87a -- tools/boltz_to_af3_summary.py`: this is exactly what the diff does (`-` removes the 3 columns from `COLS`, `+` adds `LEGACY_COLS` and the opt-in flag).
- Per the original Step-2 audit above ("Boltz→AF3 conversions performed"), every conversion run in this engagement (`MED4_PRS`, `YeRi_full_set_structures`, P95 structures) was run with **no flags beyond `-o`** — `--keep-legacy-cols` was never passed. That's an independent confirmation of the same fact the empty-header-search in Q1 already established directly.
- `MED4_RRS_train.csv`'s upstream file, `MED4_RRS_Boltz.csv`, is the one exception noted in the original audit — it came from a pre-existing external-supplement package rather than being converted locally (188/1084 raw structure dirs are empty placeholders on this machine). Its header was checked directly above (`med4_inputs/MED4_RRS_train.csv`, which is built from it) — also clean, no match — so this doesn't change the answer, but it means that file's exclusion wasn't verified against this specific commit's code path, only against its own header content.

So: **the converter is the "by whom."** The classifier itself never had to exclude these columns in any run in this engagement, because they were never in its input.

### Q3 — How does `af2-3_pair_classifier_w_shap_c.py` (and the `_d.py` copy actually used) treat non-numeric columns like `Category`?

**Dropped by dtype, not one-hot encoded — and this matters for the exclusion logic, not just as a formality.** `grep -n "get_dummies|OneHot|one.hot"` against the full ~650-line script returns zero matches — no one-hot encoding path exists anywhere in this script.

The actual mechanism (`af2-3_pair_classifier_w_shap_c.py:74–78`):
```python
def numeric_cols(df, label_col="Label"):
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if label_col in cols:
        cols.remove(label_col)
    return cols
```
`compute_feature_cols()` (lines 81–95) builds the trained feature set as the intersection (or union) of `numeric_cols(prs_df)` and `numeric_cols(rrs_df)` — i.e., **dtype-based selection**, not a named-column blocklist.

This has a consequence worth flagging explicitly, since it means the three columns are not all excluded for the same reason:
- **`Category`** is a string/object-dtype column (values like `"Strong"`, `"Weak"`, etc. — confirmed from the manuscript table, see Q4). `select_dtypes(include=[np.number])` would auto-exclude it **even if the converter had included it** in the CSV — it would never reach `X` regardless of upstream behavior.
- **`N_Chains`** and **`Total_Length`** are numeric (integer/count) columns. `select_dtypes` would **not** auto-exclude them — if the converter had been run with `--keep-legacy-cols` (it never was, per Q2), these two would have silently become real trained features via the same intersection logic that picks up every other numeric column, with no separate check anywhere in `_c.py`/`_d.py` to stop them. Their exclusion in every actual run here is entirely attributable to the converter step in Q2, not to any safeguard in the classifier itself.
- Separately, `_c.py` also does a conditional, cosmetic copy of `Category` (and `Interaction`) into `cv_predictions.csv` purely as a display/ID column (`af2-3_pair_classifier_w_shap_c.py:432–437`, `for opt in ["Interaction", "Category"]: if opt in train_df.columns: ...`) — this runs *after* `feature_cols` is already fixed (line 409) and never touches `X`. It's moot here anyway: checked `cv_predictions.csv` headers for `med4_cv_multiseed_100` and `yeri_condA_cv_multiseed_100` directly — neither contains a `Category` column, confirming this conditional branch never fired in this engagement (consistent with Q2: `Category` was never in `train_df` to begin with).

The `_d.py` copy used in every actual run (see Step 1 above) is byte-identical to `_c.py` outside its one `CalibratedClassifierCV` compatibility patch, so all of the above applies unchanged to what was actually run.

### Q4 — Original manuscript AF3(+QT) feature table: did it include `Total_Length` / `N_Chains`?

**Yes — the repo's own tracked feature-documentation table lists `Category`, `N_Chains`, and `Total_Length` as named AF3-side features, alongside the 25 `{Best,Avg,SD,High,Low} × {ipTM,pTM,Ranking,pLDDT,PAE}` metric columns.** Source: `AF3_and_quantum_feature_summaries.docx`, tracked in `AF3-QuantumTunneling-XGB` (`git ls-files` confirms it's in the repo, not a loose file — same file present at both `/share/work/sarah/repos/...` and `/scratch/share/work/sarah/repos/...`, which are the same path: `/share/work/sarah` is a symlink to `/scratch/share/work/sarah`, confirmed via `readlink -f`, not two separate copies).

Extracted table text (first table in the document, AF3-feature section):
> Feature | Description | Quick Interpretation
> Label | Interaction or structure ID | Identifier only
> Best/Avg/SD/High/Low_ipTM, _pTM, _Ranking, _pLDDT, _PAE (25 columns) | [metric-specific] | [metric-specific]
> **Category** | Interaction classification (e.g., strong/weak) | Nominal
> **N_Chains** | Number of chains in complex | Higher → more complex assembly
> **Total_Length** | Total residue count | Larger → longer protein system

This directly corroborates two things already established independently above: (1) `Category` is documented as a **nominal/string** feature — consistent with the dtype-based auto-exclusion mechanism in Q3 — and (2) all three columns were part of the originally-documented AF3 feature schema on this machine, and were deliberately excluded from every actual run via the `boltz` repo's `528a87a` commit (Q2), not omitted by oversight or because they were never part of the intended feature set. No separate external-drive/manuscript feature table (distinct from this repo-tracked `.docx`) was found on this machine to cross-check against; this is the only copy of the original AF3(+QT) feature documentation present.

### Note on scope: pre-existing (non-MED4/YeRI) batches, checked for completeness

The three "predates the audited work" batches (`multiseed_100`, `multiseed_100_fulltrain`, `test3seed` — see Step 2 above, 14-feature ipSAE schema, not part of the conditions named for this check) were also grepped as a sanity pass, since they live in the same `xgb_runs/` tree. Their `predictions.csv` files do contain a lowercase `category` column (e.g. `multiseed_100/seed_42/predictions.csv`, values like `"Weak"`) — but this is a different, pre-existing passthrough column already present in that pipeline's own `summary_ipsae.csv`-style pred input, unrelated to the AF3/Boltz-schema `Category`/`N_Chains`/`Total_Length` audited above, and confirmed absent from that batch's own `feature_importance_perm.csv` (14 features, none named `category`) — i.e., not a trained feature there either. Flagged here only so a future keyword search for "category" in this tree isn't mistaken for a hit against the columns this audit was asked to check.

*Read-only inspection, 2026-09-23. No files modified, nothing run or re-run, nothing committed or pushed.*

---

## Addendum 2 (2026-09-23) — SHAP beeswarm labels are wrong in 11 of 13 conditions

Read-only investigation, requested after the "column check came back clean" and Stage-5 comparison. No files modified; `_c.py` was not patched.

### The bug, reproduced exactly from the repo's own code

`af2-3_pair_classifier_w_shap_c.py`'s SHAP block does:
```python
X_mat = pre.transform(X)              # post-imputation matrix -- may have FEWER columns than feature_cols
feature_names = feature_cols          # the ORIGINAL, pre-imputation name list
...
shap_values.feature_names = feature_names   # assigned unconditionally, no length check
shap.plots.beeswarm(shap_values, ...)       # zips names to values positionally
```
`SimpleImputer` (both the original sklearn 1.9.0 and this rerun's 1.1.3 — confirmed identical behavior in Addendum 1) silently **drops any column that is 100% NaN in the training data** from its output. When that happens, `feature_cols` (the name list) stays at its original length while `X_mat`'s column count shrinks — and the plot's positional name-to-value zip is never adjusted for the shift. I reproduced this by hand from each condition's saved `model.joblib` (loading the fitted pipeline, replaying the exact `pre.transform` → `TreeExplainer` → `feature_names` assignment sequence) rather than inferring it.

### Which conditions are affected, and by how much

| condition(s) | declared names | real columns after imputer | columns dropped | mislabeled positions |
|---|---|---|---|---|
| 01, 13 (MED4 Boltz-only) | 25 | 25 | none | **0/25 — correct** |
| 02, 03 (MED4 +QT-2D/+QT-3D) | 51 | 48 | `QT_PT_WKB_mean`, `QT_PT_split_12_meV`, `QT_PT_split_23_meV` (100% NaN — need ≥3 proton-transfer states, essentially never reached in this data, MED4 or YeRI alike) | **26/48**, starting at position 22 (the first ~22 raw-order slots are still correct by coincidence of alphabetical sort order; whether any specific *visible* top-20-by-importance bar is wrong depends on where in that order it falls — not verified bar-by-bar) |
| 04–11 (YeRI Boltz-only, both conditions A and B, all 4 targets each) | 25 | 20 | `Avg_PAE, Best_PAE, High_PAE, Low_PAE, SD_PAE` (100% NaN — see Addendum 3 for why) | **20/20 — every displayed label is wrong**; the 4 real `SD_*` columns' true SHAP values never get their correct name shown anywhere on the plot |
| 12 (YeRI +QT-2D → MED4-1084) | 51 | 43 | same 5 PAE + same 3 QT (8 total) | **43/43 — every displayed label is wrong** |

Full position-by-position mapping saved for each distinct pattern: `xgb_shap_rerun_20260923/shap_label_mapping_04_11_YeRI_Boltz25.csv`, `..._02_03_MED4_QT.csv`, `..._12_YeRI_QT2D.csv` (columns: `position`, `label_shown`, `actual_column`, `match`).

Example (25→20 pattern, identical across all of 04–11):
```
pos  label shown       actual real column
 0   Avg_PAE       →    Avg_Ranking
 1   Avg_Ranking   →    Avg_ipTM
 2   Avg_ipTM      →    Avg_pLDDT
 ...
19   Low_pTM       →    SD_pTM
```

### `shap_beeswarm.png` marked "not usable" for feature attribution
`README_added_by_us.md` (in `xgb_shap_rerun_20260923/`) now explicitly marks the `shap_beeswarm.png` in conditions 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 12 as not usable for reading off which feature does what — the plot's *shape* (spread, color gradient, relative bar lengths) still reflects real SHAP values, only the **names next to each bar are wrong**. `shap_beeswarm.png` for 01 and 13 is correct and usable. No plot was regenerated or fixed — this is a documentation-only flag, per instruction.

*Read-only inspection, 2026-09-23. `_c.py` not patched. Nothing run, re-run, committed, or pushed.*

---

## Addendum 3 (2026-09-23) — YeRI PAE recovered; 9 conditions rerun with 25 real features

A new metrics file with populated PAE (`YeRI_boltz_25feat_with_sets.csv`, 5,639 rows, same Boltz run as the existing YeRI inputs) was supplied, closing the gap identified in Addendum 2. This addendum records the matching, the new inputs, the rerun, and one confound found in the results.

### Matching the new file to the existing YeRI inputs

- The new file's `Interaction` column has a **doubling defect** (`pair_0001_pair_0001_YLR331C_YFL038C`), so it cannot be joined on directly — 0/1880 string overlap with the existing inputs. Matched on `(orf_a, orf_b)` tuples instead.
- **All 5,615 existing pairs matched exactly one new row** on the 20 non-PAE columns (`np.allclose`, NaN-aware): PRS 1,880/1,880, RRS_OD 1,869/1,869, RRS_train 1,866/1,866.
- **23 pairs are multi-run** (`n_runs_for_pair` 2–3, 47 rows). Each had **exactly one** candidate row matching the existing 20 columns — none ambiguous, none unmatched.
- **Set mapping confirmed empirically** (not assumed): every PRS pair's new row carries `set_name == "positives"`, every RRS_OD pair's `neg_heldout`, every RRS_train pair's `neg_train` — zero exceptions. So **`neg_heldout` = RRS_OD = Condition A**, **`neg_train` = RRS_train = Condition B**.

### QT provenance for the 23 multi-run pairs (condition 12 gate)

`pair_id` **cannot** disambiguate runs: all multi-run rows for a given ORF pair share one identical `pair_id` string (verified — 0/23 pairs have distinct `pair_id`s across their runs). Resolved by direct structural recomputation instead: the 23 pairs' CIF/JSON files were staged from `YeRi_full_set_structures/` (the exact files the QT pipeline consumed) and re-run through Kourosh's unmodified `boltz_to_af3_summary.py`.

- Recomputed 20 columns == the existing YeRI input's 20 columns: **23/23**.
- The run chosen by the 20-column match == the run whose CIFs are in the structures dir: **23/23**.

→ The QT-26 columns and the chosen with-PAE Boltz-25 columns describe the **same Boltz run** for every multi-run pair. Condition 12 was cleared to run on this evidence.

### New inputs (originals untouched)

`/share/work/sarah/xgb_runs/yeri_inputs_with_PAE/` — MED4 column order, `Interaction` + `Label` + 25 features:
`YeRI_PRS.csv` (1,880), `YeRI_RRS_OD.csv` (1,869), `YeRI_RRS_train.csv` (1,866), **0 NaNs**, 20 non-PAE columns bit-identical to the originals, PAE populated with real values. Plus `YeRI_PRS_BoltzQT2D.csv` / `YeRI_RRS_OD_BoltzQT2D.csv` (51 features) built by joining the pre-existing QT-26 columns onto the with-PAE Boltz-25. Original `yeri_inputs/` files verified unmodified (mtimes unchanged).

### Rerun: `/share/work/sarah/xgb_shap_rerun_with_PAE_20260923/` (5.4 GB)

9 conditions (04–12), unmodified `_c.py`, `xgb_env_repo_c`, same seed ranges as both prior runs, 100-seed plain shell loop + `--seed 42 --shap`. **900 runs, 0 errors.** Pre-flight feature check passed: 25 for 04–11, 51 for 12.

### Results: 3-way comparison (full table in `comparison_3way.csv`)

Δ = (with PAE) − (`_c.py` rerun, no PAE) — same script, same env, same seeds, only the data differs.

| condition | orig `_d.py` (no PAE) | `_c.py` rerun (no PAE) | `_c.py` with PAE | Δ |
|---|---|---|---|---|
| 04 yeriA internal CV | 0.6902 | 0.6905±0.0038 | **0.7037±0.0035** | **+0.0132** |
| 05 yeriA → MED4-1084 | 0.6600 | 0.6609±0.0017 | 0.6546±0.0016 | −0.0063 |
| 06 yeriA → 17K (recovery) | 39.72% | 39.36%±0.24 | 35.14%±0.30 | −4.22 pt |
| 07 yeriA → P95 (recovery) | 41.02% | 41.01%±0.45 | 34.11%±1.61 | −6.90 pt ⚠ |
| 08 yeriB internal CV | 0.6933 | 0.6938±0.0037 | **0.7060±0.0034** | **+0.0122** |
| 09 yeriB → MED4-1084 | 0.6547 | 0.6563±0.0013 | 0.6554±0.0014 | −0.0009 |
| 10 yeriB → 17K (recovery) | 42.41% | 42.57%±0.22 | 40.81%±0.26 | −1.76 pt |
| 11 yeriB → P95 (recovery) | 43.14% | 43.87%±0.37 | 33.41%±1.46 | −10.47 pt ⚠ |
| 12 yeriA+QT2D → MED4-1084 | 0.6651 | 0.6666±0.0017 | 0.6616±0.0021 | −0.0050 |

**⚠ Conditions 07 and 11 are confounded and their Δ must not be read as a PAE effect.** `P95_Boltz25_summary.csv` has **100% NaN PAE** (the P95 structure package shipped without PAE matrices — documented when that file was built). So these two conditions now train *with* real PAE but score a prediction set where all 5 PAE features are NaN and get imputed to a single training-median constant across all 2,915 rows. The per-seed SD also jumps ~4× (0.45→1.61, 0.37→1.46 pt), consistent with the model leaning on a feature that is constant at scoring time. This is a train/test feature mismatch, not a property of PAE. The other seven conditions have matched PAE availability on both sides (MED4-1084 and the 17K set both have 0% NaN PAE — verified).

**Interpretation of the seven clean conditions:** adding real PAE **improves within-YeRI discrimination** (+0.013 / +0.012 internal CV AUC, both far outside the ~0.0035 seed SD) but **does not improve cross-species transfer to MED4-1084** (−0.0063, −0.0009, −0.0050) and **lowers the low-confidence recovery rate** (−4.2 pt, −1.8 pt). PAE helps the model separate YeRI's own positives from its own negatives; it does not make the YeRI-trained model better at MED4.

### SHAP

- **`shap_mean_abs.csv` written for 8 of 9 conditions** (04–11). **Condition 12 still missing it** — as predicted before the run: it declares 51 features but only 48 survive the imputer (`QT_PT_WKB_mean`, `QT_PT_split_12_meV`, `QT_PT_split_23_meV` are universally NaN in this data, independent of PAE), so the Addendum-2 length-mismatch bug still fires and is still swallowed by `_c.py`'s bare `except Exception: pass`.
- **SHAP labels are now CORRECT for conditions 04–11** — verified by replaying the pipeline: 25 declared == 25 real, 0 mislabeled positions. With PAE populated, no column is all-NaN, so the imputer drops nothing and the name-to-value binding is sound. Their `shap_beeswarm.png` **are usable**, unlike the no-PAE rerun's.
- **Condition 12's labels remain shifted** (51 declared vs 48 real, 26/48 positions wrong) — its beeswarm is still not usable for feature attribution.
- **Where PAE ranks** (mean |SHAP|, of 25 features): Condition A (04–07) — `SD_PAE` #6, `Best_PAE` #7, `High_PAE` #10, `Avg_PAE` #14, `Low_PAE` #21. Condition B (08–11) — `SD_PAE` #5, `Best_PAE` #7, `Avg_PAE` #16, `High_PAE` #17, `Low_PAE` #21. So two PAE features land in the top 7 in both conditions (consistent with the internal-CV gain), while `Low_PAE` is near-bottom in both. Top feature overall in 04 is `Low_ipTM` (0.430), with `SD_PAE` at 0.215.

*Runs executed 2026-09-23 with unmodified `_c.py`. Existing `xgb_runs/` and `xgb_shap_rerun_20260923/` untouched (verified). Nothing committed or pushed.*

---

## OPEN ITEM (parked 2026-09-24) — P95 PAE not available

Conditions 07 and 11 (YeRI A/B → P95) remain **confounded** and their with-PAE numbers in Addendum 3 must not be read as a PAE effect: the models train with real PAE but score a P95 set whose 5 PAE columns are 100% NaN (imputed to a single training-median constant).

Investigated 2026-09-24, read-only. The P95 structures package (`/share/work/sarah/Boltz/p95_full_structures_20260901_all/p95_full_structures_20260901/structures`) is otherwise complete and clean — 2,915 unique pairs, every one with exactly 5 model CIFs and 5 `confidence_*.json`, 0 duplicate pair names, 0 zero-byte files — but contains **zero `pae_*.npz` files for all 2,915 pairs**. This is deliberate, not damage:
- `README_STRUCTURES.md`: "PAE matrices: **not included**."
- `CONTENTS.md` lists only CIF + confidence JSON under `structures/` (29,150 files — exactly the count present).
- The source tarball `p95_full_structures_20260901_all.tar.gz` contains 0 `.npz` entries — they were never transferred here.

Kourosh's converter derives PAE only from those npz (`boltz_to_af3_summary.py` line 74–75, unmodified): missing npz → `np.nan`. So re-running it cannot produce PAE, and would only regenerate the existing all-NaN `P95_Boltz25_summary.csv`. The raw Boltz output that would hold the PAE (`/share/work/akj4/boltz_runs/p95_full/04_out` per `MANIFEST.md`, on ADUAED16474WKLX) is **not reachable from this machine** — `/share/work/akj4/` here holds only `boltz_smoke/` and `dbcheck/`. A filesystem-wide search for `pae_pair_*.npz` across `/share` and `/scratch` returns 0 hits.

**Pending: P95 PAE from Ashish, or alternatively re-packaged from the HPC run with PAE included.** A third option if PAE proves unrecoverable for P95: run the reverse control — score P95 with YeRI models trained on the 20 non-PAE features, so train and test match (answers a different but uncontaminated question). Nothing written; existing `P95_Boltz25_summary.csv` untouched.

---

## Addendum 4 (2026-09-24) — Which threshold produced every reported number, and who chose it

Read-only. Nothing re-run; all numbers recomputed from `predictions.csv` files already on disk.

### 1. What the unmodified `af2-3_pair_classifier_w_shap_c.py` actually does

**Yes — it computes a threshold from the CV predictions, and yes, it applies that threshold to the `--pred_csv` rows.**

| step | line(s) | behavior |
|---|---|---|
| `choose_threshold(y_true, prob, strategy="youden")` | 109–127 | `youden` = `thr[argmax(TPR − FPR)]` from `roc_curve`; also supports `f1` and `fixed:<value>` |
| argparse default | **376** | `--threshold_strategy` default is **`"youden"`** (so every run in this project used Youden unless overridden — none overrode it) |
| computed **per fold, on that fold's validation rows** | **334** | `thr = choose_threshold(yva, prob_va, strategy=...)` — 5 thresholds per seed, one per CV fold |
| stored per training row | 338, **440** | `OOF_Threshold` column in `cv_predictions.csv` (each row gets its own fold's threshold) |
| OOF call column | **441** | `OOF_Label = (OOF_Prob >= OOF_Threshold)` |
| aggregated to one scalar | **354** | `thr_mean` = plain mean of the 5 fold thresholds |
| **applied to `--pred_csv`** | **476, 505–507** | `thr = metrics_oof["aggregate"]["thr_mean"]`; `Pred_Label = (pred_prob >= thr)`; the scalar is recorded in the `Decision_Threshold` column (identical on every row) |

So `predictions.csv` **does** carry a call column (`Pred_Label`) and the threshold used (`Decision_Threshold`) — both derived from the training-set CV, not from the prediction set.

**Two stale labels in the repo script** (cosmetic, but misleading when reading its output): line 476's inline comment says `# Keep F1-optimal CV threshold` and line 597 writes `- Mean CV threshold (F1-opt): ...` into `summary.md` — both say "F1" while the actual default and the value used is **Youden**. Every `summary.md` in this project therefore mislabels its own Youden threshold as "F1-opt". Not patched.

### 2. Which threshold produced each reported number

| reported number | threshold used | who set it |
|---|---|---|
| within-MED4 CV AUC (Boltz 0.711 / QT-2D 0.698 / QT-3D 0.698) | **none** — ROC-AUC is threshold-free | n/a |
| YeRI internal CV AUC (A, B, C) | **none** — threshold-free | n/a |
| → MED4-1084 AUC (all conditions) | **none** — threshold-free | n/a |
| → MED4-1084 panel-3 score histogram | fixed **0.50** | our `build_yeri_cross_med4_3panel.py` (`thr = 0.5`, "train-derived thresholds don't transfer cross-species") |
| within-MED4 CV panel-3 histogram | **mean per-seed Youden** | our `build_med4_cv_3panel.py` (reads each seed's `metrics_oof.json` `thr_mean`) |
| MED4-trained → 17K recovery (**50.2%**) | **mean per-seed Youden** (0.5031) | our `build_med4_lowconf_scoredist.py` |
| YeRI A/B/C → 17K recovery (39.7 / 42.5 / **11.6%**) | fixed **0.50** | our `build_yeri_cross_17k_scoredist.py` (`--threshold` default 0.5) |
| YeRI A/B → P95 recovery (40.9 / 43.1%) | fixed **0.50** | same script |
| 3-way with-PAE comparison (recovery rows) | fixed **0.50** | our `aggregate_and_compare_3way.py` (`threshold_mode="fixed_0.5"`) |
| global screen (running) | fixed **0.50** as requested | user instruction |

**None of these thresholds came from the repo.** The repo's own choice is the mean-per-seed-Youden scalar it writes into `Decision_Threshold`; where we reported at 0.50 instead, that was our decision, documented in `xgb_shap_rerun_20260923/README_added_by_us.md` §3. The only places the repo's own threshold was used are the MED4-trained→17K number and the within-MED4 CV histograms.

### 3. Recovery at BOTH thresholds (recomputed from existing predictions, nothing re-run)

Full table: `recovery_both_thresholds.csv` in this folder. Per-seed mean ± SD across 100 seeds, plus the ensemble (mean probability per pair, then thresholded).

| run | n | rec @ 0.50 (mean±SD) | ens | rec @ per-seed Youden | ens | Youden thr |
|---|---|---|---|---|---|---|
| 17K \| MED4-trained (orig) | 17,101 | 51.07±0.24% | 51.08% | 50.16±4.03% | 50.19% | 0.5031±0.0145 |
| 17K \| YeRI A (orig) | 17,101 | 39.72±0.25% | 39.73% | 39.20±3.44% | 39.23% | 0.5023±0.0150 |
| 17K \| YeRI B (orig) | 17,101 | 42.41±0.22% | 42.45% | 41.47±3.64% | 41.49% | 0.5050±0.0202 |
| **17K \| YeRI C-merged (orig)** | 17,101 | **11.86±0.19%** | **11.64%** | **38.71±3.14%** | **38.59%** | **0.3230±0.0135** |
| P95 \| YeRI A (orig) | 2,915 | 41.02±0.40% | 40.93% | 40.28±4.84% | 40.34% | 0.5026±0.0171 |
| P95 \| YeRI B (orig) | 2,915 | 43.14±0.37% | 43.12% | 42.75±4.73% | 42.61% | 0.5022±0.0206 |
| 17K \| YeRI A (_c.py withPAE) | 17,101 | 35.14±0.30% | 35.30% | 36.17±3.16% | 36.28% | 0.4950±0.0151 |
| 17K \| YeRI B (_c.py withPAE) | 17,101 | 40.81±0.26% | 40.81% | 39.88±3.10% | 39.95% | 0.5054±0.0180 |
| P95 \| YeRI A (_c.py withPAE) | 2,915 | 34.11±1.61% | 33.96% | 35.81±4.14% | 35.33% | 0.4931±0.0166 |
| P95 \| YeRI B (_c.py withPAE) | 2,915 | 33.41±1.46% | 33.48% | 32.26±3.73% | 32.28% | 0.5066±0.0180 |

(`_c.py` no-PAE rerun rows are in the CSV and track the originals closely; omitted here for length.)

### ⚠ This materially revises an earlier reported conclusion — Condition C

Condition C (merged negatives, 1:2 imbalance) was reported as recovering only **11.6%** of the 17K set, ~3.6× lower than A (39.7%) and B (42.5%), and that gap was presented as the headline evidence that training-set imbalance collapses recovery.

**At the model's own Youden threshold, Condition C recovers 38.71±3.14% — essentially the same as A (39.20%) and B (41.47%).** The entire apparent collapse was an artifact of scoring an imbalance-shifted probability scale at a fixed 0.50 cutoff: C's own calibrated operating point is **0.3230**, not ~0.50 like A's and B's. The imbalance shifts *where the decision boundary sits*, exactly as flagged before that run — but it does **not** degrade how many low-confidence pairs the model recovers once the boundary is placed by the model's own criterion. The ranking-quality metrics already said as much (C's AUC matched A and B throughout); the recovery-rate gap was the one number that appeared to disagree, and at a like-for-like threshold it no longer does.

Practical consequence: a fixed 0.50 cutoff is only comparable across models whose calibrated thresholds are themselves near 0.50. That holds for A and B (0.502–0.505) and for the MED4-trained model (0.503), so *their* mutual 0.50 comparisons stand. It does not hold for C (0.323), so C should not be compared to the others at 0.50.

*Read-only, 2026-09-24. `_c.py` not patched. Nothing run or re-run; all figures recomputed from existing `predictions.csv`. Nothing committed or pushed.*

## Addendum 5 (2026-09-24) — Threshold naming in the representative (100-seed) figures

Supplements Addendum 4 §1 ("Two stale labels"). Additional facts:

- **Git history confirms the switch.** At `c2241ed` (the commit every `_c.py` run in this project used), `choose_threshold` defaults to `"youden"`. The default was changed from `"f1"` to `"youden"` in commit `347ce39` ("classifier: implement Youden threshold and make it the default"). The `"F1-opt"` string written into `summary.md` and the `# Keep F1-optimal CV threshold` comment are leftovers from the initial commit `cdf3a88`, where F1 was the default.
- **Naming rule going forward.** The code is authoritative. `Decision_Threshold` / `OOF_Threshold` / `thr_mean` are labelled **"CV threshold (Youden's J)"** in all figures and tables under `/share/work/sarah/xgb_representative_figures_20260924/` (see its `AUDIT.md` and `README_added_by_us.md`). Nothing in the repo or in any run output was changed.

*Read-only, 2026-09-24. Nothing run or re-run. Nothing committed or pushed.*
