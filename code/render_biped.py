"""Renders of the simulated 10-DOF biped for the paper (MuJoCo, EGL offscreen)."""
import os, re, json, numpy as np
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import walk

ASSET = '''<asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.97 0.97 0.97" rgb2="0.90 0.91 0.92" width="512" height="512"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.88 0.90 0.93" rgb2="1 1 1" width="64" height="64"/>
    <material name="grid" texture="grid" texrepeat="10 10" reflectance="0.0"/>
    <material name="body" rgba="0.20 0.38 0.62 1" specular="0.4" shininess="0.5"/>
    <material name="link" rgba="0.75 0.78 0.84 1" specular="0.4" shininess="0.5"/>
    <material name="foot" rgba="0.25 0.27 0.30 1"/>
  </asset>
  <visual><global offwidth="1600" offheight="1200"/><quality shadowsize="4096"/><headlight ambient="0.35 0.35 0.35" diffuse="0.6 0.6 0.6"/></visual>
'''


def render_model(xml_path):
    x = open(xml_path).read()
    base = os.path.dirname(os.path.abspath(xml_path))      # make a relative meshdir independent of the working directory
    x = re.sub(r'meshdir="([^"/][^"]*)"', lambda mm: 'meshdir="%s"' % os.path.join(base, mm.group(1)), x)
    x = x.replace('<worldbody>', ASSET + '  <worldbody>', 1)
    x = re.sub(r'(<geom name="floor"[^>]*?)rgba="[^"]*"', r'\1material="grid"', x)
    x = x.replace('<light pos="0 0 3" dir="0 0 -1"/>', '<light pos="1 -1 3" dir="-0.3 0.3 -1" castshadow="true" diffuse="0.7 0.7 0.7"/>')
    m = mujoco.MjModel.from_xml_string(x)
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            m.geom_rgba[g] = [0.22, 0.40, 0.64, 1] if m.geom_bodyid[g] == 1 else [0.78, 0.80, 0.85, 1]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
            m.geom_rgba[g] = [1, 1, 1, 1]
        else:
            m.geom_rgba[g] = [0.22, 0.24, 0.27, 1]
    return m


def shot(m, qpos, lookat, dist, az, el, w=800, h=1000):
    d = mujoco.MjData(m); d.qpos[:] = qpos; mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera(); cam.lookat[:] = lookat; cam.distance = dist; cam.azimuth = az; cam.elevation = el
    r.update_scene(d, cam); img = r.render(); r.close()
    return img


if __name__ == '__main__':
    m = render_model(os.path.join(walk.HERE, 'biped10.xml'))
    # (a) standing pose
    g = walk.get_gait((0.10, 0.70))
    q0 = np.zeros(m.nq); q0[:3] = g['pel'][0]; q0[3:7] = [1, 0, 0, 0]; q0[7:] = g['q'][0]
    d = mujoco.MjData(m); d.qpos[:] = q0; mujoco.mj_forward(m, d)
    q0[2] -= min(d.site('l_sole_site').xpos[2], d.site('r_sole_site').xpos[2])
    img_a = shot(m, q0, [0, 0, 0.48], 2.3, 135, -14, 600, 760)
    # (b) walking with a knee fault (proposed controller), snapshots
    POL = json.load(open('policy_biped.json')); W = np.vstack([np.array(POL['W'])] * 2)
    o = walk.run('RL', W=W, kappa=('adaptive', 2.0, 8.0), fault=dict(joint=2, kind='loe', rho=0.3, phi=0.0, t=3.0),
                 payload=2.0, T=8.0, log=True)
    L = o['log']; t = L['t']
    times = [2.6, 3.3, 4.0, 4.7, 5.4, 6.1]
    imgs = [shot(m, L['qpos'][np.searchsorted(t, tt)], [L['qpos'][np.searchsorted(t, tt)][0], 0, 0.48], 2.5, 90, -10, 360, 760)
            for tt in times]
    fig, axs = plt.subplots(1, 7, figsize=(7.16, 2.25), gridspec_kw=dict(width_ratios=[600] + [360] * 6, wspace=0.03))
    for ax, im in zip(axs, [img_a] + imgs):
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    axs[0].set_xlabel('(a) standing', fontsize=7)
    for ax, tt in zip(axs[1:], times):
        ax.set_xlabel(f'{tt:.1f} s', fontsize=6.5)
    fig.text(0.62, 0.015, '(b) walking with the proposed controller; the left knee keeps 30% of its torque from $t=3$ s', fontsize=7, ha='center')
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.17)
    fig.savefig('../figures/robot.pdf', dpi=300); fig.savefig('../figures/robot.png', dpi=200)
    print('fell', o['fell'])
