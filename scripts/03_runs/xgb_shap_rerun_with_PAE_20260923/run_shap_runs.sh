#!/bin/bash
set -e
BASE=/share/work/sarah/xgb_shap_rerun_with_PAE_20260923
QP=/share/work/sarah/envs/xgb_env_repo_c/bin/python
CLS=/share/work/sarah/repos/AF3-QuantumTunneling-XGB/af2-3_pair_classifier_w_shap_c.py
IN=/share/work/sarah/xgb_runs/yeri_inputs_with_PAE
OLDIN=/share/work/sarah/xgb_runs/yeri_inputs
MI=/share/work/sarah/xgb_runs/med4_inputs
run() {
  local name=$1 prs=$2 rrs=$3 pred=$4
  mkdir -p $BASE/$name
  echo "=== $name seed=42 --shap ==="
  $QP $CLS --prs_csv "$prs" --rrs_csv "$rrs" --pred_csv "$pred" \
    --output_dir "$BASE/$name/shap_seed42" --feature_mode intersection --seed 42 --shap \
    > "$BASE/$name/shap_seed42.log" 2>&1
  ls "$BASE/$name/shap_seed42" | grep -i shap || echo "  NO SHAP FILES"
}
run 04_yeriA_cv            $IN/YeRI_PRS.csv $IN/YeRI_RRS_OD.csv    $OLDIN/_dummy_pred.csv
run 05_yeriA_to_MED4       $IN/YeRI_PRS.csv $IN/YeRI_RRS_OD.csv    $OLDIN/MED4_1084_pred_with_truth.csv
run 06_yeriA_to_17K        $IN/YeRI_PRS.csv $IN/YeRI_RRS_OD.csv    $MI/low_conf_17101.csv
run 07_yeriA_to_P95        $IN/YeRI_PRS.csv $IN/YeRI_RRS_OD.csv    $OLDIN/P95_Boltz25_summary.csv
run 08_yeriB_cv            $IN/YeRI_PRS.csv $IN/YeRI_RRS_train.csv $OLDIN/_dummy_pred.csv
run 09_yeriB_to_MED4       $IN/YeRI_PRS.csv $IN/YeRI_RRS_train.csv $OLDIN/MED4_1084_pred_with_truth.csv
run 10_yeriB_to_17K        $IN/YeRI_PRS.csv $IN/YeRI_RRS_train.csv $MI/low_conf_17101.csv
run 11_yeriB_to_P95        $IN/YeRI_PRS.csv $IN/YeRI_RRS_train.csv $OLDIN/P95_Boltz25_summary.csv
run 12_yeriA_QT2D_to_MED4  $IN/YeRI_PRS_BoltzQT2D.csv $IN/YeRI_RRS_OD_BoltzQT2D.csv $OLDIN/MED4_1084_pred_with_truth_BoltzQT2D.csv
echo ALL_SHAP_DONE
