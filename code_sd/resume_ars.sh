#!/bin/bash
# ARS residual training on Dan's robot; resumes from policy_sd.json.
cd "$(dirname "$0")"
INIT=zero NOISE=0.03 STEP=0.02 NSC=12 python3 -u -W ignore train_sd.py 70 >> train_sd.log 2>&1 # > train_sd_raw.log; true
