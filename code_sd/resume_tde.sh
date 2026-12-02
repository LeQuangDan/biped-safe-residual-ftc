#!/bin/bash
# Resume TDE-in-loop gait training from the latest checkpoint (or start fresh).
cd "$(dirname "$0")"
last=$(ls walk_tde_ckpt/ppo_*_steps.zip 2>/dev/null | sed 's/.*ppo_\([0-9]*\)_steps.zip/\1/' | sort -n | tail -1)
if [ -z "$last" ]; then
  WALK_CTRL=nftsm python3 train_walk.py 15e6 walk_tde >> train_walk_tde.log 2>&1
else
  cp walk_tde_ckpt/ppo_${last}_steps.zip resume_tde.zip
  cp walk_tde_ckpt/ppo_vecnormalize_${last}_steps.pkl resume_tde_vecnorm.pkl
  mkdir -p walk_tde_ckpt_$last && mv walk_tde_ckpt/* walk_tde_ckpt_$last/
  rem=$(python3 -c "print(max(1, 15000000-$last))")
  echo "RESUME from $last" >> train_walk_tde.log
  WALK_CTRL=nftsm python3 train_walk.py $rem walk_tde resume_tde >> train_walk_tde.log 2>&1
fi
