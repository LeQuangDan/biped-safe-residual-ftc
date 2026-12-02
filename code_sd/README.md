# Fault-tolerant walking for the standup_v5 biped (code)

Everything runs on CPU. Tested with Python 3.13, mujoco, numpy, torch, stable-baselines3 2.x, gymnasium 1.x, matplotlib, pillow, ffmpeg.

    pip install mujoco numpy scipy torch stable-baselines3 gymnasium matplotlib pillow trimesh

Run every script from inside `code_sd/` (it reads `../robot/` and `../code/render_biped.py`).

## Files
| File | What it does |
|---|---|
| `build_model.py` | Builds `standup_v5.xml` (MuJoCo) from `../robot/standup_v5.urdf` + meshes; `check()` verifies FK/CoM against the URDF |
| `jointctrl.py` | Joint controllers at 500 Hz: PD, TDC, TDE-NFTSM, TDEC, and the proposed TDE-NFTSM + residual + safety filter. Faults (loss of effectiveness, bias, intermittent), encoder quantisation, filters |
| `rl_walk_env.py` | Gymnasium walking env (gait policy at 50 Hz, joint controller at 500 Hz) |
| `train_walk.py` | PPO training of the gait policy. `WALK_CTRL=nftsm` puts TDE-NFTSM in the loop; `BLEND_RAMP`/`BLEND_B0` give the PD-to-TDE homotopy |
| `resume_blend.sh` | The run that produced the final gait `walk_blend.zip` (starts from the PD gait `walk_ppo2`, resumes after a crash) |
| `eval_walk.py` | Walking test: `WNHZ=15 WALK_CTRL=nftsm python3 eval_walk.py walk_blend` |
| `run_sd.py` | One fault episode: `run_sd.run('RL', W=..., fault=dict(joint=3, kind='loe', rho=0.25, phi=0, t=3.0))` |
| `train_sd.py`, `resume_ars.sh` | ARS training of the residual policy -> `policy_sd.json` (iteration 40 kept, see `policy_sd_SELECTION.txt`) |
| `evaluate_sd.py` | Full comparison (8 controllers x 8 scenarios + random residual + gain sweep) -> `results_sd.json` (~40 min on 4 cores) |
| `make_tables_sd.py`, `figures_sd.py` | Paper tables and figures |
| `render_sd.py`, `render_walk_sd.py` | Robot renders and walking snapshots for the paper |
| `make_videos.py` | `walk_tde.mp4` and `knee_fault.mp4` (needs ffmpeg, `MUJOCO_GL=egl` on a headless machine) |

Joint order (per leg, right leg first): hip roll, hip yaw, hip pitch, knee, ankle pitch. Joint index 3 = right knee, 8 = left knee.

Assumptions to check on the real robot: DM-J10010 on hip pitch and knee (120 N m), DM-J4340 elsewhere (27 N m); joint friction 0.3-0.4 N m; armature 0.025-0.06 kg m^2.

Note: the project-files mount is noexec, so start shell scripts with `bash script.sh`.
