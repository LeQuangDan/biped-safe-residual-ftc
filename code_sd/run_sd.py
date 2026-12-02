"""One fault episode on Dan's robot (standup_v5): learned gait policy (walk_blend) on top of a joint controller.
Returns the same metrics as code/walk.run so the paper's evaluation/ARS scripts can be reused."""
import os, numpy as np, torch
torch.set_num_threads(1)
os.environ.setdefault('WNHZ', '15')
import rl_walk_env as E
from eval_walk import load

_POL = {}
DT_POL = 0.02


def policy():
    if 'm' not in _POL:
        _POL['m'], _POL['v'] = load(os.environ.get('GAIT', 'walk_blend'))
    return _POL['m'], _POL['v']


def run(method, T=10.0, fault=None, payload=0.0, cmd=0.2, seed=0, K1=10.0, k2=0.03, W=None,
        kappa=('adaptive', 2.0, 8.0), filt=True, adversarial=False, log=False, **kw):
    model, venv = policy()
    ctrl = dict(method=method, K1=K1, k2=k2, W=W, kappa=kappa, filt=filt, adversarial=adversarial, fault=fault)
    env = E.BipedWalk(seed=seed, v_range=(cmd, cmd), push=False, payload=(payload, payload), ctrl=ctrl)
    o, _ = env.reset(seed=seed); env.cmd[:] = [cmd, 0, 0]; o = env._obs()
    env.elog = []; x0 = env.d.qpos[0]; LG = []
    n = int(round(T / DT_POL)); fell, t_fall = False, T
    for k in range(n):
        a, _ = model.predict(venv.normalize_obs(o[None]), deterministic=True)
        o, r, term, tr, _ = env.step(a[0])
        if log:
            LG.append((env.t, env.d.qpos[2], env.jc.ur.copy(), env.d.qpos[0] - x0, env.d.qpos.copy()))
        if term:
            fell, t_fall = True, (k + 1) * DT_POL; break
    e = np.abs(np.array(env.elog)); dt = env.m.opt.timestep
    tf = fault['t'] if fault else 3.0
    i0, i1 = int(1.0 / dt), int(tf / dt); i2 = min(len(e), i1 + int(0.5 / dt))   # skip 0.5 s transient? no: include
    pre = e[i0:i1] if len(e) > i1 else e[i0:]
    post = e[i1:] if len(e) > i1 + 10 else e[-10:]
    st = env.jc.stats; nn = max(st['n'], 1)
    return dict(fell=fell, t_fall=t_fall, rms_pre=np.sqrt((pre ** 2).mean(0)), rms_post=np.sqrt((post ** 2).mean(0)),
                peak_post=post.max(0), tv=st['tv'] / nn * 500, sat=st['sat'] / nn, filt=st['filt'] / nn,
                x_final=float(env.d.qpos[0] - x0),
                log=None if not log else dict(t=np.array([l[0] for l in LG]), z=np.array([l[1] for l in LG]),
                                              ur=np.array([l[2] for l in LG]), x=np.array([l[3] for l in LG]), qpos=np.array([l[4] for l in LG]),
                                              e=np.array(env.elog), te=np.arange(len(e)) * dt))
