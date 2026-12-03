"""Figure: Dan's biped (photo) and its MuJoCo model built from the URDF."""
import os, sys, numpy as np
os.environ.setdefault('MUJOCO_GL', 'egl')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import mujoco
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from render_biped import render_model, shot
import rl_walk_env as E

HERE = os.path.dirname(os.path.abspath(__file__))
m = render_model(__import__('build_model').XML_PATH)
for g in range(m.ngeom):
    if m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
        m.geom_rgba[g, 3] = 0.0                      # hide simplified foot collision boxes
    elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
        m.geom_rgba[g] = [0.22, 0.40, 0.64, 1] if nm == 'base_link' else ([0.15, 0.16, 0.18, 1] if nm.endswith('HY') or nm.endswith('HR') else [0.78, 0.80, 0.84, 1])
env = E.BipedWalk(push=False, payload=(0, 0)); env.reset(seed=0)
q = env.d.qpos.copy(); q[:2] = 0
d = mujoco.MjData(m); d.qpos[:] = q; mujoco.mj_forward(m, d)
q[2] -= min(d.site('l_sole_site').xpos[2], d.site('r_sole_site').xpos[2])
front = shot(m, q, [0.02, 0, 0.36], 1.35, 155, -12, 600, 760)
side = shot(m, q, [0.02, 0, 0.36], 1.35, 90, -6, 600, 760)
photo = plt.imread(os.path.join(HERE, '..', 'figures', 'robot_photo.jpg'))
fig, axs = plt.subplots(1, 3, figsize=(7.16, 3.0), gridspec_kw=dict(width_ratios=[photo.shape[1] / photo.shape[0] * 760, 600, 600], wspace=0.03))
for ax, im, lab in zip(axs, [photo, front, side], ['(a) hardware (earlier blade feet), in a gantry', '(b) MuJoCo model from the URDF and STL meshes', '(c) side view']):
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel(lab, fontsize=7)
fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.09)
fig.savefig(os.path.join(HERE, '..', 'figures', 'robot_hw.pdf'), dpi=300)
fig.savefig(os.path.join(HERE, '..', 'figures', 'robot_hw.png'), dpi=200)
