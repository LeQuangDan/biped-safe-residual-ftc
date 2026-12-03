"""Build a MuJoCo model (standup_v5.xml) of Dan's biped from its URDF (kinematics + inertia),
with primitive collision geometry, a floating base, motor limits and reflected rotor inertia.
Body frames are world-aligned at the URDF zero pose; every pitch axis is +y (joint signs vs URDF in SIGN)."""
import re, os, numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT = os.environ.get('ROBOT', 'v6')            # 'v6' = standup_v6_new_foot (paper), 'v5' = original blade foot
NAME = 'standup_' + ROBOT
RDIR = 'robot' if ROBOT == 'v5' else 'robot_' + ROBOT
URDF = os.path.join(HERE, '..', RDIR, NAME + '.urdf')
XML_PATH = os.path.join(HERE, NAME + '.xml')
URDF_NAME = {'v5': 'standup_v5', 'v6': 'standup_v6_new_foot'}[ROBOT]
# trained policies and results for each robot variant (override with GAIT / POLICY / RESULTS env vars)
GAIT = os.environ.get('GAIT', {'v5': 'walk_blend', 'v6': 'walk_v6'}[ROBOT])
POLICY = os.environ.get('POLICY', {'v5': 'policy_sd.json', 'v6': 'policy_v6.json'}[ROBOT])
RESULTS = os.environ.get('RESULTS', {'v5': 'results_sd.json', 'v6': 'results_v6.json'}[ROBOT])
LEG = ['HR', 'HY', 'HP', 'K', 'FOOT']
NAMES = {'HR': 'hip_roll', 'HY': 'hip_yaw', 'HP': 'hip_pitch', 'K': 'knee', 'FOOT': 'ankle_pitch'}
AXIS = {'HR': '1 0 0', 'HY': '0 0 1', 'HP': '0 1 0', 'K': '0 1 0', 'FOOT': '0 1 0'}
# ASSUMPTIONS (to confirm with Dan): J10010 on hip pitch + knee, J4340 on hip roll, hip yaw, ankle
TAU = {'HR': 27.0, 'HY': 27.0, 'HP': 120.0, 'K': 120.0, 'FOOT': 27.0}
ARM = {'HR': 0.025, 'HY': 0.025, 'HP': 0.06, 'K': 0.06, 'FOOT': 0.025}
FRIC = {'HR': 0.4, 'HY': 0.4, 'HP': 0.3, 'K': 0.3, 'FOOT': 0.4}
RANGE = {'HR': '-0.5 0.5', 'HY': '-0.5 0.5', 'HP': '-0.3 2.6', 'K': '-1.6 0.75', 'FOOT': '-1.2 1.2'}
# URDF limits (+-1 rad, effort 30, velocity 10 on every joint) look like exporter placeholders; these are assumed
# mechanical ranges: thigh from 90 deg forward to 60 deg back, knee 0-135 deg (straight leg = -pi/2 here).
if ROBOT == 'v5':
    FOOT_L, FOOT_W, ANKLE_H, FOOT_DX, FOOT_DY = 0.100, 0.017, 0.0274, 0.015, 0.012   # from the foot STL: 10 x 1.7 cm blade
else:
    FOOT_L, FOOT_W, ANKLE_H, FOOT_DX, FOOT_DY = 0.150, 0.050, 0.0382, 0.0235, 0.012  # v6 foot STL: 15 x 5 cm sole


def urdf_model():
    x = open(URDF).read()
    x = re.sub(r'<visual>.*?</visual>', '', x, flags=re.S); x = re.sub(r'<collision>.*?</collision>', '', x, flags=re.S)
    x = re.sub(r'<robot\s+name="%s">' % URDF_NAME, '<robot name="%s"><mujoco><compiler fusestatic="false"/></mujoco>' % URDF_NAME, x)
    m = mujoco.MjModel.from_xml_string(x); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    return m, d


def sign_map(m, d):
    """sign s_j such that q_mjcf = s_j * q_urdf (world axis of URDF joint vs +axis used here)."""
    S = {}
    for j in range(m.njnt):
        n = m.joint(j).name.replace('Joint_', '')
        key = n.split('_', 1)[1]
        ax = np.array([float(v) for v in AXIS[key].split()])
        S[n] = float(np.sign(d.xaxis[j] @ ax))
    return S


MESHDIR = os.path.join(HERE, '..', RDIR, 'meshes_lr')
MESH = os.path.isdir(MESHDIR) and len(os.listdir(MESHDIR)) >= 11
ASSETS = '<asset>' + ''.join(f'<mesh name="{n}" file="{n}.STL"/>' for n in
                             ['base_link'] + [f'{s}_{k}' for s in 'LR' for k in LEG]) + '</asset>'


def build():
    m, d = urdf_model()
    S = sign_map(m, d)
    def body(name):
        b = m.body(name).id
        R = d.ximat[b].reshape(3, 3); I = R @ np.diag(m.body_inertia[b]) @ R.T
        return d.xpos[b].copy(), d.xipos[b] - d.xpos[b], m.body_mass[b], I
    def inert(c, mass, I):
        return (f'<inertial pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" mass="{mass}" fullinertia="{I[0,0]:.4e} {I[1,1]:.4e} '
                f'{I[2,2]:.4e} {I[0,1]:.4e} {I[0,2]:.4e} {I[1,2]:.4e}"/>')
    p0, c0, m0, I0 = body('base_link')
    xml = []
    for side in ['L', 'R']:
        s = side.lower()
        parent = p0; ind = '      '; close = []
        pos = {}
        for k in LEG:
            p, c, mass, I = body(f'{side}_{k}'); pos[k] = p
        for k in LEG:
            p, c, mass, I = body(f'{side}_{k}')
            mq = np.zeros(4); mujoco.mju_mat2Quat(mq, d.xmat[m.body(f'{side}_{k}').id]); mq = ' '.join(f'{v:.7f}' for v in mq)
            rel = p - parent
            xml.append(f'{ind}<body name="{s}_{NAMES[k]}_link" pos="{rel[0]:.5f} {rel[1]:.5f} {rel[2]:.5f}">')
            xml.append(f'{ind}  <joint name="{s}_{NAMES[k]}" axis="{AXIS[k]}" range="{RANGE[k]}" armature="{ARM[k]}" frictionloss="{FRIC[k]}"/>')
            xml.append(f'{ind}  {inert(c, mass, I)}')
            if MESH:
                xml.append(f'{ind}  <geom type="mesh" mesh="{side}_{k}" quat="{mq}" class="vis"/>')
            if k == 'HR' and not MESH:        # visual only (explicit inertials): roll motor and bracket to the yaw joint
                v = pos['HY'] - p
                xml.append(f'{ind}  <geom type="cylinder" fromto="-0.03 0 0 0.03 0 0" size="0.045"/>')
                xml.append(f'{ind}  <geom type="capsule" fromto="0 0 0 {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" size="0.02"/>')
            if k == 'HY' and not MESH:
                v = pos['HP'] - p
                xml.append(f'{ind}  <geom type="capsule" fromto="0 0 0 0 0 {v[2]:.4f}" size="0.025"/>')
                xml.append(f'{ind}  <geom type="capsule" fromto="0 0 {v[2]:.4f} {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" size="0.025"/>')
            if k == 'HP' and not MESH:        # hip-pitch motor (J10010-size cylinder along the pitch axis)
                xml.append(f'{ind}  <geom type="cylinder" fromto="0 -0.03 0 0 0.03 0" size="0.056"/>')
            if k == 'HP' and not MESH:
                v = pos['K'] - p; xml.append(f'{ind}  <geom type="capsule" fromto="0 0 0 {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" size="0.03"/>')
            if k == 'K' and not MESH:
                v = pos['FOOT'] - p; xml.append(f'{ind}  <geom type="capsule" fromto="0 0 0 {v[0]:.4f} {v[1]:.4f} {v[2]:.4f}" size="0.025"/>')
            if k == 'FOOT':
                fy = -FOOT_DY if side == 'L' else FOOT_DY
                xml.append(f'{ind}  <geom class="foot" name="{s}_sole" type="box" size="{FOOT_L/2} {FOOT_W/2} 0.006" pos="{FOOT_DX} {fy} {-ANKLE_H+0.006}" rgba="0 0 0 0"/>')
                xml.append(f'{ind}  <site name="{s}_sole_site" pos="0 0 {-ANKLE_H}"/>')
                xml.append(f'{ind}  <site name="{s}_ankle_site" pos="0 0 0"/>')
            parent = p; ind += '  '; close.append(ind[:-2] + '</body>')
        xml += close[::-1]
    acts = [f'    <motor name="{s}_{NAMES[k]}" joint="{s}_{NAMES[k]}" ctrlrange="{-TAU[k]} {TAU[k]}"/>' for s in 'lr' for k in LEG]
    out = f'''<mujoco model="{NAME}">
  <!-- Generated by build_model.py from {NAME}.urdf. Kinematics and inertia from the URDF; collision
       geometry, foot size, rotor inertia, friction and torque limits are assumptions (see build_model.py). -->
  <compiler angle="radian" autolimits="true" meshdir="../{RDIR}/meshes_lr"/>
  {ASSETS if MESH else ''}
  <option timestep="0.001" integrator="RK4" gravity="0 0 -9.81"/>
  <default>
    <joint damping="0.1" limited="true"/>
    <geom contype="0" conaffinity="0" rgba="0.6 0.65 0.75 1"/>
    <motor ctrllimited="true"/>
    <default class="vis"><geom contype="0" conaffinity="0" group="1" rgba="0.80 0.82 0.86 1"/></default>
    <default class="foot">
      <geom contype="1" conaffinity="1" friction="1.0 0.02 0.001" solref="0.004 1" solimp="0.95 0.99 0.001" rgba="0.3 0.3 0.35 1"/>
    </default>
  </default>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="20 5 0.1" contype="1" conaffinity="1" friction="1.0 0.02 0.001" rgba="0.9 0.9 0.9 1"/>
    <body name="base" pos="0 0 0.75">
      <freejoint name="root"/>
      {inert(c0, m0, I0)}
      {'<geom type="mesh" mesh="base_link" class="vis"/>' if MESH else '<geom type="box" size="0.07 0.14 0.06" pos="-0.03 0 -0.02"/>'}
      <site name="imu" pos="0 0 0"/>
{chr(10).join(xml)}
    </body>
  </worldbody>
  <actuator>
{chr(10).join(acts)}
  </actuator>
</mujoco>
'''
    open(XML_PATH, 'w').write(out)
    return S


def check(S):
    """Forward kinematics of the generated model must match the URDF for random joint angles."""
    mu, du = urdf_model()
    mm = mujoco.MjModel.from_xml_path(XML_PATH); dm = mujoco.MjData(mm)
    rng = np.random.default_rng(0); err = 0
    for _ in range(20):
        qu = rng.uniform(-1, 1, mu.nq); du.qpos[:] = qu; mujoco.mj_forward(mu, du)
        dm.qpos[:3] = [0, 0, 0]; dm.qpos[3:7] = [1, 0, 0, 0]
        for j in range(mu.njnt):
            n = mu.joint(j).name.replace('Joint_', ''); side, key = n.split('_', 1)
            dm.qpos[mm.joint(f'{side.lower()}_{NAMES[key]}').qposadr[0]] = S[n] * qu[j]
        mujoco.mj_forward(mm, dm)
        for side in 'LR':
            for k in LEG:
                a = du.xpos[mu.body(f'{side}_{k}').id]; b = dm.xpos[mm.body(f'{side.lower()}_{NAMES[k]}_link').id]
                err = max(err, np.abs(a - b).max())
                a = du.xipos[mu.body(f'{side}_{k}').id]; b = dm.xipos[mm.body(f'{side.lower()}_{NAMES[k]}_link').id]
                err = max(err, np.abs(a - b).max())
    print('max FK/COM mismatch vs URDF (m):', err, ' mass', mm.body_mass.sum())


if __name__ == '__main__':
    S = build(); print(S); check(S)
