# Safety-filtered residual learning for fault-tolerant biped walking

Simulation code for the paper *"Model-Free Fault-Tolerant Walking of a Biped Robot via Safe Residual Learning with a Policy-Independent Tracking Guarantee"*.

The robot is a MuJoCo model of the physical biped (10 actuated joints, no ankle roll), built from its URDF and CAD meshes. Two foot versions are included:

| Version | Feet | Mass | Folder | Gait / residual / results |
|---|---|---|---|---|
| **v6 (default, used in the paper)** | 15 x 5 cm soles | 16.8 kg | `robot_v6/` | `walk_v6`, `policy_v6.json`, `results_v6.json` |
| v5 (earlier) | 10 x 1.7 cm blades | 17.8 kg | `robot/` | `walk_blend`, `policy_sd.json`, `results_sd.json` |

Every script uses v6 unless you set `ROBOT=v5`, for example `ROBOT=v5 python3 view_walk.py`. `GAIT`, `POLICY` and `RESULTS` override the file names. The control stack has three layers:

1. **Gait policy** (PPO, 50 Hz). It maps the robot state and a speed command to joint position targets. It is trained with a **PD-to-TDE curriculum**: the joint torque is blended as `beta*tau_TDE + (1-beta)*tau_PD`, with `beta` ramped from 0.4 to 1, so the gait learns to walk on the robust joint controller.
2. **Base joint controller** (500 Hz). It uses time-delay estimation (TDE) with a nonsingular fast terminal sliding mode (NFTSM). It is model-free and needs only a constant inertia gain per joint.
3. **Safe residual** (500 Hz). A 40-parameter linear policy, shared between the legs and trained with augmented random search (ARS), predicts and cancels the TDE error. A closed-form **safety filter** on the sliding variable, `s*u <= m*kappa*|s|^1.5`, keeps a finite-time tracking guarantee for *any* residual policy.

Faults: loss of effectiveness, torque bias, both, and intermittent faults on any joint.

Everything runs on a CPU; no GPU is needed.

---

## Quick start (Ubuntu 22.04 / 24.04)

```bash
git clone <this repository URL>
cd <repository folder>
bash setup_ubuntu.sh            # system packages + Python venv in ./venv (about 3 GB)
source venv/bin/activate
cd code_sd
python3 view_walk.py            # opens the MuJoCo viewer: the robot walking on TDE-NFTSM
```

To set things up by hand instead of using the script:

```bash
sudo apt install -y python3-venv python3-pip ffmpeg libgl1 libegl1 libosmesa6
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Run every script from inside `code_sd/`.** The scripts read `../robot/` and `../code/`.

---

## Watch the robot (needs a screen)

| Command | What you see |
|---|---|
| `python3 view_walk.py` | Walking on the base controller (TDE-NFTSM) |
| `python3 view_walk.py nftsm knee` | Knee fault (25% effectiveness) at t = 3 s: the base controller falls |
| `python3 view_walk.py pd knee` | The same fault with PD: falls |
| `python3 view_walk.py proposed knee` | The same fault with the proposed controller: keeps walking |

Drag with the mouse to rotate the view, and scroll to zoom.

## Reproduce the paper results

On a server without a screen, prefix the commands with `MUJOCO_GL=egl`.

| Step | Command | Time (4 CPU cores) |
|---|---|---|
| Walking test (18 episodes) | `WNHZ=15 WALK_CTRL=nftsm python3 eval_walk.py walk_v6` | ~3 min |
| Videos to `../videos/` | `python3 make_videos.py` (`ORBIT=30` adds a slow camera orbit) | ~5 min |
| Full fault comparison to `results_v6.json` | `python3 evaluate_sd.py` | ~40 min |
| Tables and figures | `python3 make_tables_sd.py && python3 figures_sd.py` | ~3 min |
| Robot figure and fall snapshots per controller | `python3 render_sd.py && python3 snapshots_fall_sd.py` | ~10 min |

## Retrain from scratch (optional)

| Step | Command | Time |
|---|---|---|
| 1. Gait policy on PD to `walk_ppo2` (v5) | `ROBOT=v5 python3 train_walk.py 8e6 walk_ppo2` | ~2 h |
| 2. PD-to-TDE curriculum to `walk_blend` (v5) | `ROBOT=v5 bash resume_blend.sh` | ~75 min |
| 3. Fine-tune on the v6 feet to `walk_v6` | `WALK_CTRL=nftsm WNHZ=15 BLEND_RAMP=0 python3 train_walk.py 2e6 walk_v6 walk_blend` | ~25 min |
| 4. Safe residual (ARS) to `policy_v6.json` | `INIT=zero NOISE=0.03 STEP=0.02 NSC=12 python3 train_sd.py 70` | ~35 min |
| 5. Pick the iteration with the fewest validation falls | `python3 select_sd.py policy_v6.json` | ~3 min |

The shell scripts resume from the last checkpoint if they are interrupted. Use `NENV=<cores>` to run more PPO environments in parallel. The trained models used in the paper are included.

## Run one fault episode from Python

```python
import run_sd, json, numpy as np
W5 = np.array(json.load(open('policy_v6.json'))['W'])   # 5 joints x 8 features
W = np.vstack([W5, W5])                                 # shared by the right and left legs
out = run_sd.run('RL', T=10.0, W=W,
                 fault=dict(joint=3, kind='loe', rho=0.25, phi=0.0, t=3.0),  # right knee at 25% effectiveness
                 payload=2.0, cmd=0.2, seed=0)
print(out['fell'], out['rms_post'])
```

The methods are `'PD'`, `'TDC'`, `'NFTSM'`, `'TDEC'` and `'RL'` (the proposed controller). The fault kinds are `'loe'`, `'bias'`, `'both'` and `'intermittent'`.

Joint order, right leg first and then the left: hip roll, hip yaw, hip pitch, knee, ankle pitch. Index 3 is the right knee and index 8 the left knee.

## Repository layout

```
code_sd/        main code (both robot versions)
  build_model.py     URDF + meshes -> MuJoCo model (standup_v6.xml; ROBOT=v5 -> standup_v5.xml)
  jointctrl.py       PD, TDC, TDE-NFTSM, TDEC, proposed controller + safety filter; fault models
  rl_walk_env.py     Gymnasium walking environment (policy 50 Hz, joint control 500 Hz)
  train_walk.py      PPO gait training (WALK_CTRL, BLEND_RAMP, BLEND_B0 env vars)
  train_sd.py        ARS training of the residual policy
  run_sd.py          one fault episode
  evaluate_sd.py     full comparison used in the paper
  view_walk.py       live viewer
  figures_sd.py      paper figures (fall rates per scenario, S1 fall rates, Pareto, time response)
  snapshots_fall_sd.py  snapshot strips of each controller falling under the knee fault
  make_videos.py     videos
code/           shared helpers (ZMP planner, renderer)
robot_v6/       URDF and simplified STL meshes, current feet (v6, used in the paper)
robot/          URDF and simplified STL meshes, earlier blade feet (v5)
```

## Troubleshooting

- `gladLoadGL error` on a server: set `MUJOCO_GL=egl` (or `osmesa`).
- The viewer needs a display. Over SSH, use `ssh -X` or run it on the desktop.
- `Intel oneMKL FATAL ERROR` when importing torch: run the command again.
- If you move the robot files, rebuild the model with `python3 build_model.py`. The mesh path in `standup_v6.xml` is relative (`../robot_v6/meshes_lr`).

## Assumptions about the real robot

- DM-J10010 actuators on hip pitch and knee (120 N m); DM-J4340 elsewhere (27 N m).
- Joint friction 0.3–0.4 N m; reflected inertia 0.025–0.06 kg m².
- Results are from simulation only.

## Citation

If you use this code, please cite the paper (reference to be added after publication).
