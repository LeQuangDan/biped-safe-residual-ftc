"""Walking snapshots of Dan's biped (meshes) under the RL gait policy; adds row (d) to robot_hw figure."""
import os, sys, numpy as np
os.environ.setdefault("WNHZ", "15")
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import mujoco
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from render_biped import render_model, shot
import eval_walk as EW, rl_walk_env as E

HERE = os.path.dirname(os.path.abspath(__file__))
ck = sys.argv[1] if len(sys.argv) > 1 else __import__('build_model').GAIT
model, venv = EW.load(ck)
CTRL = dict(method='NFTSM', K1=10.0, k2=0.03) if os.environ.get('WALK_CTRL') == 'nftsm' else None
env = E.BipedWalk(seed=1, v_range=(0.2, 0.2), push=False, payload=(0, 0), ctrl=CTRL); o, _ = env.reset(seed=1)
Q = []
for k in range(400):
    a, _ = model.predict(venv.normalize_obs(o[None]), deterministic=True); o, r, t, tr, _ = env.step(a[0])
    Q.append(env.d.qpos.copy())
    if t: print('fell at', k); break
Q = np.array(Q)
m = render_model(__import__('build_model').XML_PATH)
for g in range(m.ngeom):
    if m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
        m.geom_rgba[g, 3] = 0.0
    elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
        m.geom_rgba[g] = [0.22, 0.40, 0.64, 1] if nm == 'base_link' else ([0.15, 0.16, 0.18, 1] if nm.endswith('HY') or nm.endswith('HR') else [0.78, 0.80, 0.84, 1])
ks = [150, 165, 180, 195, 210, 225, 240, 255]
imgs = [shot(m, Q[k], [Q[k][0], Q[k][1], 0.33], 1.15, 90, -6, 420, 560) for k in ks]
fig, axs = plt.subplots(1, len(ks), figsize=(7.16, 1.35), gridspec_kw=dict(wspace=0.02))
for ax, im, k in zip(axs, imgs, ks):
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel(f'{k * 0.02:.1f} s', fontsize=6.5)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.17)
out = os.path.join(HERE, '..', 'figures', 'robot_hw_walk')
fig.savefig(out + '.pdf', dpi=300); fig.savefig(out + '.png', dpi=200)
print('x travelled', Q[-1, 0] - Q[0, 0], 'y', Q[-1, 1] - Q[0, 1])
