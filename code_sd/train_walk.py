"""PPO training of the walking policy for standup_v5 (SB3, CPU)."""
import sys, os, numpy as np, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback, CallbackList
import rl_walk_env as E

torch.set_num_threads(1)


CTRL = None
if os.environ.get('WALK_CTRL') == 'nftsm':
    CTRL = dict(method='NFTSM', K1=10.0, k2=0.03)      # train the gait on the paper's base joint controller
elif os.environ.get('WALK_CTRL') == 'proposed':        # base controller + filtered residual (policy_sd.json)
    import json
    _W5 = np.array(json.load(open(__import__('build_model').POLICY))['W'])
    CTRL = dict(method='RL', K1=10.0, k2=0.03, W=np.vstack([_W5, _W5]), kappa=('adaptive', 2.0, 8.0))


def sample_fault(rng):
    """Training faults for the fault-aware gait: none (30%), else a random joint with LOE / bias / both."""
    if rng.uniform() < 0.3:
        return None
    kind = rng.choice(['loe', 'loe', 'loe', 'bias', 'both'])
    return dict(joint=int(rng.integers(0, 10)), kind=str(kind), rho=float(rng.uniform(0.15, 0.6)),
                phi=float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.3)), t=float(rng.uniform(1.0, 8.0)))


if CTRL is not None and os.environ.get('FAULT_TRAIN') == '1':
    CTRL['fault'] = sample_fault


RAMP = float(os.environ.get('BLEND_RAMP', 0))      # steps over which PD->TDE blend goes 0->1 (0 = off)
B0 = float(os.environ.get('BLEND_B0', 0))


class BlendCB(BaseCallback):
    def _on_rollout_start(self):
        b = min(1.0, B0 + self.num_timesteps / RAMP) if RAMP > 0 else 1.0
        self.training_env.set_attr('beta', b); self.logger.record('train/beta', b)

    def _on_step(self):
        return True


def make(i):
    def f():
        return E.BipedWalk(seed=i, ctrl=CTRL)
    return f


if __name__ == '__main__':
    steps = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10_000_000
    out = sys.argv[2] if len(sys.argv) > 2 else 'walk_ppo'
    init = sys.argv[3] if len(sys.argv) > 3 else None
    env = VecMonitor(SubprocVecEnv([make(i) for i in range(int(os.environ.get("NENV", 4)))]))
    if init:
        env = VecNormalize.load(init + '_vecnorm.pkl', env); env.training = True
        model = PPO.load(init + '.zip', env=env, device='cpu')
        cb = CheckpointCallback(save_freq=62_500, save_path=out + '_ckpt', name_prefix='ppo', save_vecnormalize=True)
        model.learn(total_timesteps=steps, callback=CallbackList([cb, BlendCB()]), progress_bar=False, reset_num_timesteps=True)
        model.save(out); env.save(out + '_vecnorm.pkl'); sys.exit()
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
    model = PPO('MlpPolicy', env, n_steps=2048, batch_size=4096, n_epochs=5, learning_rate=3e-4, gamma=0.99,
                gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=1.0,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-1.0,
                                   activation_fn=torch.nn.ELU), verbose=1, seed=0, device='cpu')
    cb = CheckpointCallback(save_freq=62_500, save_path=out + '_ckpt', name_prefix='ppo', save_vecnormalize=True)
    model.learn(total_timesteps=steps, callback=cb, progress_bar=False)
    model.save(out); env.save(out + '_vecnorm.pkl')
