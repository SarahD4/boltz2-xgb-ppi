#!/bin/bash
set -e
BASE=/share/work/sarah/xgb_globalscreen_20260924
QP=/share/work/sarah/envs/xgb_env_repo_c/bin/python
CLS=/share/work/sarah/repos/AF3-QuantumTunneling-XGB/af2-3_pair_classifier_w_shap_c.py
MI=/share/work/sarah/xgb_runs/med4_inputs
YI=/share/work/sarah/xgb_runs/yeri_inputs_with_PAE
PRED="/share/work/sarah/Boltz/global screen/global_screen_boltz_all_25feat.csv"
run() {
  local name=$1 prs=$2 rrs=$3
  mkdir -p $BASE/$name
  echo "=== $name seed=42 --shap ==="
  $QP $CLS --prs_csv "$prs" --rrs_csv "$rrs" --pred_csv "$PRED" \
    --output_dir "$BASE/$name/shap_seed42" --feature_mode intersection --seed 42 --shap \
    > "$BASE/$name/shap_seed42.log" 2>&1
  ls "$BASE/$name/shap_seed42" | grep -i shap || echo "  NO SHAP FILES"
}
run MED4trained $MI/MED4_PRS_train.csv $MI/MED4_RRS_train.csv
run YeRI_condA  $YI/YeRI_PRS.csv       $YI/YeRI_RRS_OD.csv
run YeRI_condB  $YI/YeRI_PRS.csv       $YI/YeRI_RRS_train.csv
echo ALL_SHAP_DONE
