"""Evaluate a walking-policy checkpoint: distance, speed tracking, falls, stepping pattern."""
import sys, glob, pickle, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import rl_walk_env as E, os
CTRL = dict(method="NFTSM", K1=10.0, k2=0.03) if os.environ.get("WALK_CTRL") == "nftsm" else None


def load(prefix):
    if prefix.endswith('.zip'):
        zipf = prefix; steps = prefix.split('_')[-2]; vn = glob.glob(prefix.rsplit('/', 1)[0] + f'/ppo_vecnormalize_{steps}_steps.pkl')[0]
    else:
        zipf, vn = prefix + '.zip', prefix + '_vecnorm.pkl'
    model = PPO.load(zipf, device='cpu')
    venv = VecNormalize.load(vn, DummyVecEnv([lambda: E.BipedWalk()])); venv.training = False
    return model, venv


def rollout(model, venv, cmd, seed, steps=750, payload=0.0, push=False):
    env = E.BipedWalk(seed=seed, v_range=(cmd, cmd), push=push, payload=(payload, payload), ctrl=CTRL)
    o, _ = env.reset(seed=seed); env.cmd[0] = cmd; o = env._obs()
    x0 = env.d.qpos[0]; cons = []
    for k in range(steps):
        a, _ = model.predict(venv.normalize_obs(o[None]), deterministic=True)
        o, r, term, tr, _ = env.step(a[0])
        if term:
            return dict(fell=True, t=k * 0.02, dist=env.d.qpos[0] - x0, y=env.d.qpos[1])
    return dict(fell=False, t=steps * 0.02, dist=env.d.qpos[0] - x0, y=env.d.qpos[1], v=(env.d.qpos[0] - x0) / (steps * 0.02))


if __name__ == '__main__':
    files = sorted(glob.glob('walk_ppo2_ckpt/ppo_*_steps.zip'), key=lambda f: int(f.split('_')[-2]))
    model, venv = load(files[-1] if len(sys.argv) < 2 else sys.argv[1])
    print('ckpt', files[-1] if len(sys.argv) < 2 else sys.argv[1])
    for cmd in [0.0, 0.2, 0.4]:
        for pl in [0.0, 4.0]:
            r = [rollout(model, venv, cmd, s, payload=pl) for s in range(3)]
            print(f'cmd {cmd} payload {pl}:', [(x['fell'], round(x['dist'], 2), round(x['y'], 2)) for x in r])
