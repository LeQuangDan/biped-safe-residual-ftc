#!/bin/bash
# PD->TDE blending curriculum fine-tune from the PD walker; resumes from latest checkpoint.
cd "$(dirname "$0")"
export WALK_CTRL=nftsm WNHZ=15 BLEND_RAMP=6670000
OUT=walk_blend; TOTAL=6000000; B=0.4
last=$(ls ${OUT}_ckpt/ppo_*_steps.zip 2>/dev/null | sed 's/.*ppo_\([0-9]*\)_steps.zip/\1/' | sort -n | tail -1)
if [ -z "$last" ]; then INIT=walk_ppo2; REM=$TOTAL; DONE=0; else
  DONE=$(cat ${OUT}_done 2>/dev/null || echo 0); DONE=$((DONE+last))
  cp ${OUT}_ckpt/ppo_${last}_steps.zip resume_b.zip; cp ${OUT}_ckpt/ppo_vecnormalize_${last}_steps.pkl resume_b_vecnorm.pkl
  mkdir -p ${OUT}_ckpt_$DONE && mv ${OUT}_ckpt/* ${OUT}_ckpt_$DONE/; echo $DONE > ${OUT}_done
  INIT=resume_b; REM=$((TOTAL-DONE)); echo "RESUME at $DONE" >> train_${OUT}.log; fi
export BLEND_B0=$(python3 -c "print($B + $DONE/6670000)")
python3 train_walk.py $REM $OUT $INIT >> train_${OUT}.log 2>&1
