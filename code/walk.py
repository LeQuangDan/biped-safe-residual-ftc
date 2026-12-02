"""Single-episode runner for the 10-DOF biped (MuJoCo) with the joint-level controllers:
PD, TDC, TDE-NFTSM, TDEC and the proposed TDE-NFTSM + residual policy + safety filter."""
import os
import numpy as np
import mujoco
import gait as G

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 1e-3
NJ = 10
MBAR = np.tile([0.30, 0.50, 0.30, 0.15, 0.08], 2)        # constant TDE gains (per joint)
TAU_MAX = np.tile([120.0, 150.0, 180.0, 100.0, 80.0], 2)
U_MAX = 0.3 * TAU_MAX
E_SCALE = 0.005                                          # rad, feature / cost scale
EPS_SCALE = MBAR * 20.0
NF = 8
FALL_Z, FALL_TILT = 0.45, 0.6

_GAIT_CACHE = {}


def refine_com(g, iters=4):
    """Shift the pelvis plan so that the multibody CoM (from MuJoCo kinematics) follows the LIPM CoM."""
    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, 'biped10.xml')); d = mujoco.MjData(m)
    hy = np.array([0, G.HIP_Y, G.HIP_Z]); hyr = np.array([0, -G.HIP_Y, G.HIP_Z]); a = np.array([0, 0, G.ANKLE_TO_SOLE])
    pel = g['pel'].copy()
    for _ in range(iters):
        ql = G.leg_ik(g['lfoot'] + a - (pel + hy)); qr = G.leg_ik(g['rfoot'] + a - (pel + hyr))
        q = np.hstack([ql, qr])
        com = np.zeros((len(pel), 2))
        for k in range(len(pel)):
            d.qpos[:3] = pel[k]; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = q[k]
            mujoco.mj_comPos(m, d) if False else mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            com[k] = d.subtree_com[1][:2]
        pel[:, :2] += g['com'] - com
    ql = G.leg_ik(g['lfoot'] + a - (pel + hy)); qr = G.leg_ik(g['rfoot'] + a - (pel + hyr))
    q = np.hstack([ql, qr]); dt = g['t'][1] - g['t'][0]
    qd = np.gradient(q, dt, axis=0); qdd = np.gradient(qd, dt, axis=0)
    k = 21; ker = np.ones(k) / k
    qdd = np.stack([np.convolve(np.pad(qdd[:, j], k // 2, mode='edge'), ker, 'valid') for j in range(10)], 1)
    g.update(pel=pel, q=q, qd=qd, qdd=qdd)
    return g


def get_gait(key=(0.10, 0.70)):
    if key not in _GAIT_CACHE:
        cache = os.path.join(HERE, f'gait_{key[0]:.3f}_{key[1]:.3f}.npz')
        if os.path.exists(cache):
            z = np.load(cache, allow_pickle=True); g = {k: z[k] for k in z.files}
            g['T'] = float(g['T'])
        else:
            g = refine_com(G.make_gait(step_len=key[0], t_step=key[1], z_hip=0.68, zc=0.61, com_dx=0.0))
            g.pop('feet', None)
            np.savez(cache, **g)
        _GAIT_CACHE[key] = g
    return _GAIT_CACHE[key]


def sig(x, a):
    return np.sign(x) * np.abs(x) ** a


class LPF:
    def __init__(self, fc, n):
        self.a = DT / (DT + 1.0 / (2 * np.pi * fc)); self.y = np.zeros(n)

    def __call__(self, x):
        self.y = self.y + self.a * (x - self.y); return self.y


def safety_filter(u, s, kappa):
    lim = MBAR * kappa * np.sqrt(np.abs(s))
    u = np.where(s > 0, np.minimum(u, lim), np.maximum(u, -lim))
    return np.clip(u, -U_MAX, U_MAX)


def features(s, ed, e, eps1, eps2, epsf, uprev, tauprev):
    return np.stack([np.tanh(s / E_SCALE), np.tanh(ed / (20 * E_SCALE)), np.tanh(e / E_SCALE),
                     eps1 / EPS_SCALE, (eps1 - eps2) / EPS_SCALE, epsf / EPS_SCALE,
                     uprev / U_MAX, tauprev / TAU_MAX], axis=-1)            # (10, NF)


def run(method, fault=None, W=None, payload=0.0, gait_key=(0.10, 0.70), K1=10.0, K2=50.0, k1=1.0, k2=0.02,
        kappa=('adaptive', 2.0, 8.0), filt=True, adversarial=False, seed=0, T=None, log=False, Kp=900.0, Kd=60.0,
        stab=(0.0, 0.0)):
    """fault: dict(joint=int, kind='loe'|'bias'|'both'|'intermittent', rho=float, phi=float (fraction of TAU_MAX), t=float)."""
    rng = np.random.default_rng(seed)
    g = get_gait(gait_key)
    T = g['T'] if T is None else T
    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, 'biped10.xml'))
    m.body_mass[1] += payload                       # payload on the pelvis/torso
    d = mujoco.MjData(m)
    d.qpos[:3] = g['pel'][0]; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = g['q'][0]
    mujoco.mj_forward(m, d)
    d.qpos[2] -= min(d.site('l_sole_site').xpos[2], d.site('r_sole_site').xpos[2]) - 0.0005
    mujoco.mj_forward(m, d)
    res = 2 * np.pi / 2 ** 18
    qp = np.round(d.qpos[7:] / res) * res
    vf, af = LPF(150.0, NJ), LPF(40.0, NJ)
    tf1, tf2 = LPF(150.0, NJ), LPF(40.0, NJ)
    epsf_lp = LPF(20.0, NJ)
    vp = np.zeros(NJ)
    tau = np.zeros(NJ); tau_f = np.zeros(NJ); ur = np.zeros(NJ); v_prev = np.zeros(NJ)
    eps1 = np.zeros(NJ); eps2 = np.zeros(NJ)
    steps = int(T / DT)
    t_f = fault['t'] if fault else np.inf
    se_pre = np.zeros(NJ); n_pre = 0; se_post = np.zeros(NJ); n_post = 0; peak = np.zeros(NJ)
    tv = np.zeros(NJ); sat = np.zeros(NJ); filt_on = np.zeros(NJ)
    fell, t_fall = False, np.nan
    L = {k: [] for k in ('t', 'e', 'tau', 'ur', 'kappa', 'pel', 'com', 'qpos')} if log else None
    nT = len(g['t'])
    for k in range(steps):
        t = k * DT
        i = min(k, nT - 1)
        qr, qdr, qddr = g['q'][i].copy(), g['qd'][i], g['qdd'][i]
        # posture stabiliser (IMU on the pelvis): shift ankle references against body pitch/roll
        R = d.xmat[1].reshape(3, 3)
        pitch, roll = np.arctan2(R[0, 2], R[2, 2]), np.arctan2(-R[1, 2], R[2, 2])
        w = d.qvel[3:6]
        dp = stab[0] * pitch + stab[1] * w[1]
        dr = stab[0] * roll + stab[1] * w[0]
        qr[[3, 8]] += dp
        qr[[4, 9]] += dr
        # sensing
        qm = np.round(d.qpos[7:] / res) * res
        vm = vf((qm - qp) / DT); am = af((vm - vp) / DT); qp, vp = qm, vm
        e, ed = qm - qr, vm - qdr
        kap = np.zeros(NJ)
        if method == 'PD':
            tau_c = -Kp * e - Kd * ed
            s = e
        else:
            Hhat = tau_f - MBAR * am
            if method == 'TDC':
                v = -Kd * ed - Kp * e; s = ed + 10 * e
            else:
                s = e + k1 * sig(e, 2.0) + k2 * sig(ed, 1.5)
                veq = -(1.0 / (k2 * 1.5)) * sig(ed, 0.5) * (1 + k1 * 2.0 * np.abs(e))
                v = veq - K1 * sig(s, 0.5) - K2 * s
            eps_now = ur + MBAR * v_prev - MBAR * (am - qddr)
            eps2, eps1 = eps1, eps_now
            epsf = epsf_lp(eps_now)
            if method == 'TDEC':
                ur_raw = epsf
            elif method == 'RL':
                if adversarial:
                    ur_raw = rng.uniform(-1, 1, NJ) * U_MAX
                else:
                    ur_raw = U_MAX * np.tanh((features(s, ed, e, eps1, eps2, epsf, ur, tau) * W).sum(1))
            else:
                ur_raw = np.zeros(NJ)
            if method in ('RL', 'TDEC') and filt:
                if kappa[0] == 'fixed':
                    kap = np.full(NJ, kappa[1])
                else:
                    kap = kappa[1] + (kappa[2] - kappa[1]) * np.tanh(np.abs(epsf) / EPS_SCALE)
                ur = safety_filter(ur_raw, s, kap)
                filt_on += np.abs(ur - np.clip(ur_raw, -U_MAX, U_MAX)) > 1e-9
            else:
                ur = np.clip(ur_raw, -U_MAX, U_MAX)
            v_prev = v
            tau_c = Hhat + MBAR * (qddr + v) + ur
        tau_new = np.clip(tau_c, -TAU_MAX, TAU_MAX)
        sat += np.abs(tau_c) >= TAU_MAX
        tv += np.abs(tau_new - tau) / TAU_MAX
        tau = tau_new
        tau_f = tf2(tf1(tau))
        # actuator faults
        tau_a = tau.copy()
        if fault and t >= t_f:
            j = fault['joint']; kind = fault['kind']
            on = True
            if kind == 'intermittent':
                on = (np.floor((t - t_f) / (fault.get('period', 2.0) / 2)) % 2) == 0
            if kind in ('loe', 'both') or (kind == 'intermittent' and on):
                tau_a[j] *= fault['rho']
            if kind in ('bias', 'both'):
                tau_a[j] += fault['phi'] * TAU_MAX[j]
        d.ctrl[:] = np.clip(tau_a, -TAU_MAX, TAU_MAX)
        mujoco.mj_step(m, d)
        # metrics (true joint error)
        etrue = d.qpos[7:] - qr
        if t >= t_f:
            se_post += etrue ** 2; n_post += 1; peak = np.maximum(peak, np.abs(etrue))
        elif t >= 1.0:
            se_pre += etrue ** 2; n_pre += 1
        z = d.qpos[2]
        R = d.xmat[1].reshape(3, 3)
        tilt = np.arccos(np.clip(R[2, 2], -1, 1))
        if z < FALL_Z or tilt > FALL_TILT or not np.isfinite(d.qpos).all():
            fell, t_fall = True, t
            break
        if log and k % 5 == 0:
            L['t'].append(t); L['e'].append(etrue.copy()); L['tau'].append(tau.copy()); L['ur'].append(ur.copy())
            L['kappa'].append(kap.copy()); L['pel'].append(d.qpos[:3].copy()); L['com'].append(d.subtree_com[1].copy()); L['qpos'].append(d.qpos.copy())
    out = dict(fell=fell, t_fall=t_fall,
               rms_pre=np.sqrt(se_pre / max(n_pre, 1)), rms_post=np.sqrt(se_post / max(n_post, 1)), peak_post=peak,
               tv=tv / max(k * DT, 1e-3), sat=sat / max(k, 1), filt=filt_on / max(k, 1),
               x_final=float(d.qpos[0]), x_plan=float(g['pel'][min(k, nT - 1), 0]),
               y_drift=float(d.qpos[1] - g['pel'][min(k, nT - 1), 1]), steps_done=k)
    if log:
        out['log'] = {kk: np.array(vv) for kk, vv in L.items()}
    return out
