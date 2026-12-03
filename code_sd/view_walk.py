"""Watch the robot live in the MuJoCo viewer (needs a desktop, not headless).
  python3 view_walk.py                 # nominal walking on TDE-NFTSM, 0.2 m/s
  python3 view_walk.py proposed knee   # proposed controller, right knee keeps 25% torque from t=3 s
  python3 view_walk.py nftsm knee      # base controller with the same fault (it falls)
  python3 view_walk.py pd knee         # PD with the same fault
Keys in the viewer: space = pause, double-click a body = select, ctrl+right-drag = push it."""
import os, sys, time, json, numpy as np
os.environ.setdefault('WNHZ', '15')
import mujoco, mujoco.viewer
import rl_walk_env as E, run_sd

meth = (sys.argv[1] if len(sys.argv) > 1 else 'nftsm').lower()
fault = dict(joint=3, kind='loe', rho=0.25, phi=0.0, t=3.0) if (len(sys.argv) > 2 and sys.argv[2] == 'knee') else None
ctrl = dict(K1=10.0, k2=0.03, fault=fault)
if meth == 'proposed':
    W5 = np.array(json.load(open(__import__('build_model').POLICY))['W']); ctrl.update(method='RL', W=np.vstack([W5, W5]), kappa=('adaptive', 2.0, 8.0))
else:
    ctrl['method'] = {'nftsm': 'NFTSM', 'pd': 'PD'}[meth]
model, venv = run_sd.policy()
env = E.BipedWalk(seed=0, v_range=(0.2, 0.2), push=False, payload=(2.0, 2.0), ctrl=ctrl)
o, _ = env.reset(seed=0); env.cmd[:] = [0.2, 0, 0]
with mujoco.viewer.launch_passive(env.m, env.d) as v:
    # free camera that follows the robot smoothly at a fixed height (a tracking camera copies the torso's
    # bobbing and sway, which makes the floor appear to shake)
    v.cam.type = mujoco.mjtCamera.mjCAMERA_FREE; v.cam.distance = 2.0; v.cam.azimuth = 90; v.cam.elevation = -10
    look = np.array([env.d.qpos[0], env.d.qpos[1], 0.40])
    while v.is_running():
        t0 = time.time()
        a, _ = model.predict(venv.normalize_obs(env._obs()[None]), deterministic=True)
        o, r, term, tr, _ = env.step(a[0])
        look += 0.03 * (np.array([env.d.qpos[0], env.d.qpos[1], 0.40]) - look)   # slow, smooth follow
        with v.lock():
            v.cam.lookat[:] = look
        v.sync()
        if term:
            print(f'fell at t = {env.t:.2f} s'); time.sleep(2); o, _ = env.reset(seed=0); env.cmd[:] = [0.2, 0, 0]; look[:2] = env.d.qpos[:2]
        time.sleep(max(0.0, 0.02 - (time.time() - t0)))        # real time (policy step = 20 ms)
