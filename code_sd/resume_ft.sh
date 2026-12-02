#!/bin/bash
# TDE-in-loop fine-tune with sharper velocity reward; resumes from latest checkpoint.
cd "$(dirname "$0")"
export WALK_CTRL=nftsm VSIG=0.015 VW=3.0
OUT=walk_tdev; TOTAL=6000000
last=$(ls ${OUT}_ckpt/ppo_*_steps.zip 2>/dev/null | sed 's/.*ppo_\([0-9]*\)_steps.zip/\1/' | sort -n | tail -1)
if [ -z "$last" ]; then INIT=tde8m; REM=$TOTAL; else
  cp ${OUT}_ckpt/ppo_${last}_steps.zip resume_v.zip; cp ${OUT}_ckpt/ppo_vecnormalize_${last}_steps.pkl resume_v_vecnorm.pkl
  mkdir -p ${OUT}_ckpt_$last && mv ${OUT}_ckpt/* ${OUT}_ckpt_$last/; INIT=resume_v; REM=$((TOTAL-last)); echo "RESUME $last" >> train_${OUT}.log; fi
python3 train_walk.py $REM $OUT $INIT >> train_${OUT}.log 2>&1
