# Running the code on Ubuntu (22.04 / 24.04)

CPU only, no GPU needed. About 3 GB of disk for Python packages.

## 1. Install system packages and a Python environment
```bash
sudo apt update
sudo apt install -y python3-venv python3-pip ffmpeg unzip libgl1 libegl1 libosmesa6
git clone <this repository URL> && cd <repository folder>
python3 -m venv venv && source venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # if this fails: pip install torch
pip install -r requirements.txt
cd code_sd
```

Or do all of step 1 in one go: `bash setup_ubuntu.sh` (then `source venv/bin/activate && cd code_sd`).

Tested on Ubuntu 24.04 with its stock Python 3.12 in a fresh venv: walking test 21 s, both videos 5 min, results identical to the paper.

## 2. Watch the robot live (desktop with a screen)
```bash
python3 view_walk.py                  # walking on the TDE controller
python3 view_walk.py nftsm knee       # knee fault at t=3 s, base controller (falls)
python3 view_walk.py pd knee          # knee fault, PD (falls)
python3 view_walk.py proposed knee    # knee fault, proposed controller (keeps walking)
```

## 3. Reproduce the results (any machine; on a server without a screen add `MUJOCO_GL=egl`)
| Step | Command | Time on 4 cores |
|---|---|---|
| Walking test (18 runs) | `WNHZ=15 WALK_CTRL=nftsm python3 eval_walk.py walk_v6` | ~3 min |
| Videos (`../videos/*.mp4`) | `python3 make_videos.py` | ~5 min |
| Full fault comparison -> `results_sd.json` | `python3 evaluate_sd.py` | ~40 min |
| Paper tables and figures | `python3 make_tables_sd.py && python3 figures_sd.py` | ~3 min |

## 4. Retrain from scratch (optional)
| Step | Command | Time |
|---|---|---|
| PD walking policy (blade feet) | `ROBOT=v5 python3 train_walk.py 8e6 walk_ppo2` | ~2 h |
| PD-to-TDE curriculum -> `walk_blend` (blade feet) | `ROBOT=v5 bash resume_blend.sh` | ~75 min |
| Fine-tune on the current feet -> `walk_v6` | `WALK_CTRL=nftsm WNHZ=15 BLEND_RAMP=0 python3 train_walk.py 2e6 walk_v6 walk_blend` | ~25 min |
| Safe-RL residual -> `policy_v6.json` | `bash resume_ars.sh`, then `python3 select_sd.py policy_v6.json` | ~40 min |

The shell scripts resume from the last checkpoint if interrupted. See `README.md` for what each file does.

## Troubleshooting
- `mujoco.FatalError: gladLoadGL error` on a server: run with `MUJOCO_GL=egl` (or `MUJOCO_GL=osmesa`).
- The viewer needs a real display; over SSH use `ssh -X` or run it on the desktop.
- `Intel oneMKL FATAL ERROR` when importing torch: just run the command again.
