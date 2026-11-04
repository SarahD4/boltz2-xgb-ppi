#!/bin/bash
# Plain shell loop over --seed only. No wrapper script. No other arguments
# added or changed vs the original run for this condition.
set -e
NAME=$1
PRS=$2
RRS=$3
PRED=$4
SEED0=$5
OUTBASE=/share/work/sarah/xgb_shap_rerun_with_PAE_20260923/$NAME/hundred_seed_loop
QP=/share/work/sarah/envs/xgb_env_repo_c/bin/python
CLS=/share/work/sarah/repos/AF3-QuantumTunneling-XGB/af2-3_pair_classifier_w_shap_c.py
mkdir -p "$OUTBASE"
for i in $(seq 0 99); do
  s=$((SEED0 + i))
  $QP $CLS --prs_csv "$PRS" --rrs_csv "$RRS" --pred_csv "$PRED" \
    --output_dir "$OUTBASE/seed_$s" --feature_mode intersection --seed $s \
    > "$OUTBASE/seed_$s.log" 2>&1
  echo "seed $s done"
done
echo "ALL_100_DONE"
