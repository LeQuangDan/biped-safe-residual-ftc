"""Single-episode runner for Dan's standup_v5 biped (MuJoCo) with the joint-level controllers:
PD, TDC, TDE-NFTSM, TDEC and the proposed TDE-NFTSM + residual policy + safety filter."""
import os
import numpy as np
import mujoco
import gait_sd as G

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 1e-3
NJ = 10
MBAR = np.tile([0.15, 0.02, 0.08, 0.045, 0.012], 2)        # constant TDE gains (per joint)
TAU_MAX = np.tile([27.0, 27.0, 120.0, 120.0, 27.0], 2)   # J4340 / J10010 peak (assumed mapping)
U_MAX = 0.3 * TAU_MAX
E_SCALE = 0.005                                          # rad, feature / cost scale
EPS_SCALE = MBAR * 20.0
NF = 8
FALL_Z, FALL_TILT = 0.45, 0.6
Z_BASE = 0.63
FF_ACC = 1.0
ENC_BITS = 14

_GAIT_CACHE = {}


GAIT_ZMP_Y = 0.1085


def get_gait(key=(0.08, 0.60)):
    key = tuple(key) if len(key) == 3 else (key[0], key[1], GAIT_ZMP_Y)
    if key not in _GAIT_CACHE:
        cache = os.path.join(HERE, f'gait_{key[0]:.3f}_{key[1]:.3f}_{key[2]:.3f}.npz')
        if os.path.exists(cache):
            z = np.load(cache); g = {k: z[k] for k in z.files}; g['T'] = float(g['T'])
        else:
            g = G.make_gait(step_len=key[0], t_step=key[1], z_base=Z_BASE, zmp_y=key[2])
            np.savez(cache, **g)
        _GAIT_CACHE[key] = g
    return _GAIT_CACHE[key]


_POL = {}


def _load_policy(prefix):
    if prefix not in _POL:
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
        import rl_walk_env as E, torch
        torch.set_num_threads(1)
        env = E.BipedWalk()
        model = PPO.load(prefix + '.zip', device='cpu')
        venv = VecNormalize.load(prefix + '_vecnorm.pkl', DummyVecEnv([lambda: E.BipedWalk()])); venv.training = False
        _POL[prefix] = dict(model=model, venv=venv, q0=env.q0.copy(), period=env.period)
    return _POL[prefix]


def _policy_obs(d, t, cmd, a_prev, q0p, period=0.6):
    R = d.xmat[1].reshape(3, 3); g = R.T @ np.array([0, 0, -1.0]); w = d.qvel[3:6]
    ph = 2 * np.pi * t / period
    return np.concatenate([w * 0.25, g, np.array([cmd, 0.0, 0.0]) * np.array([2.0, 2.0, 0.25]), d.qpos[7:] - q0p,
                           d.qvel[6:] * 0.05, a_prev, [np.sin(ph), np.cos(ph)]]).astype(np.float32)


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


def run(method, fault=None, W=None, payload=0.0, gait_key=(0.08, 0.60), K1=10.0, K2=50.0, k1=1.0, k2=0.02,
        kappa=('adaptive', 2.0, 8.0), filt=True, adversarial=False, seed=0, T=None, log=False, Kp=300.0, Kd=10.0,
        stab=(0.0, 0.0), fp=(0.0, 0.0), walker=None, gait_policy=None, cmd=0.2):
    """fp=(ky, kvy): lateral foot-placement balance. During swing, the swing hip-roll reference is offset by
    w(phase)*(ky*dy + kvy*dvy)/LEG, where dy, dvy are the base position/velocity errors from the plan
    (base state from IMU + leg kinematics on hardware). fault: dict(joint=int, kind='loe'|'bias'|'both'|'intermittent', rho=float, phi=float (fraction of TAU_MAX), t=float)."""
    rng = np.random.default_rng(seed)
    g = get_gait(gait_key)
    T = g['T'] if T is None else T
    if gait_policy is not None:                  # RL walking policy (50 Hz) -> joint references
        GP = _load_policy(gait_policy)
        q0p = GP['q0']; a_prev = np.zeros(NJ); tgt = q0p.copy(); tgt_f = q0p.copy(); tgt_fd = np.zeros(NJ)
        tgt_lp = LPF(15.0, NJ); tgt_lp.y = q0p.copy(); qd_lp2 = LPF(30.0, NJ); qdd_lp2 = LPF(15.0, NJ)
    if walker is not None:                       # online foot-placement walking (dict of Walker kwargs)
        import alip
        WK = alip.Walker(**walker)
        qd_lp, qdd_lp = LPF(30.0, NJ), LPF(15.0, NJ)
        q_last = None
    m = mujoco.MjModel.from_xml_path(G.XML)
    m.body_mass[1] += payload                       # payload on the pelvis/torso
    d = mujoco.MjData(m)
    d.qpos[:3] = g['pel'][0]; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = g['q'][0]
    if gait_policy is not None:
        d.qpos[7:] = q0p
    mujoco.mj_forward(m, d)
    d.qpos[2] -= min(d.site('l_sole_site').xpos[2], d.site('r_sole_site').xpos[2]) - 0.0005
    mujoco.mj_forward(m, d)
    res = 2 * np.pi / 2 ** ENC_BITS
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
    L = {k: [] for k in ('t', 'e', 'tau', 'ur', 'kappa', 'pel', 'com')} if log else None
    nT = len(g['t'])
    vplan = np.gradient(g['pel'][:, 1], DT)
    swing = np.stack([g['lfoot'][:, 2] > 1e-5, g['rfoot'][:, 2] > 1e-5], 1)
    sw_w = np.zeros((nT, 2))
    for s in range(2):                                   # weight: ramps up over each swing, decays during stance
        wv = 0.0
        for kk in range(nT):
            wv = min(1.0, wv + DT / 0.15) if swing[kk, s] else max(0.0, wv - DT / 0.6)
            sw_w[kk, s] = wv
    for k in range(steps):
        t = k * DT
        i = min(k, nT - 1)
        if gait_policy is not None:
            if k % 20 == 0:
                obs = _policy_obs(d, t, cmd, a_prev, q0p)
                a = np.clip(GP['model'].predict(GP['venv'].normalize_obs(obs[None]), deterministic=True)[0][0], -1, 1)
                a_prev = a; tgt = q0p + 0.3 * a
            q_new = tgt_lp(tgt)
            qdr_new = qd_lp2((q_new - (qr if k else q_new)) / DT) if k else np.zeros(NJ)
            qddr = FF_ACC * qdd_lp2((qdr_new - (qdr if k else 0)) / DT); qdr = qdr_new; qr = q_new.copy()
        elif walker is None:
            qr, qdr, qddr = g['q'][i].copy(), g['qd'][i], g['qdd'][i]
        else:
            qr, _ph = WK(t, d, m)
            q_last = qr.copy() if q_last is None else q_last
            qdr_new = qd_lp((qr - q_last) / DT); qddr = qdd_lp((qdr_new - (qdr if k else 0)) / DT); qdr = qdr_new
            q_last = qr.copy()
        # posture stabiliser (IMU on the pelvis): shift ankle references against body pitch/roll
        R = d.xmat[1].reshape(3, 3)
        pitch, roll = np.arctan2(R[0, 2], R[2, 2]), np.arctan2(-R[1, 2], R[2, 2])
        w = d.qvel[3:6]
        dp = stab[0] * pitch + stab[1] * w[1]
        dr = stab[0] * roll + stab[1] * w[0]
        qr[[4, 9]] += dp
        qr[[0, 5]] -= dr
        if fp[0] or fp[1]:
            dyo = (fp[0] * (d.qpos[1] - g['pel'][i, 1]) + fp[1] * (d.qvel[1] - vplan[i])) / 0.5
            qr[0] += sw_w[i, 0] * dyo; qr[5] += sw_w[i, 1] * dyo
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
            L['kappa'].append(kap.copy()); L['pel'].append(d.qpos[:3].copy()); L['com'].append(d.subtree_com[1].copy())
    out = dict(fell=fell, t_fall=t_fall,
               rms_pre=np.sqrt(se_pre / max(n_pre, 1)), rms_post=np.sqrt(se_post / max(n_post, 1)), peak_post=peak,
               tv=tv / max(k * DT, 1e-3), sat=sat / max(k, 1), filt=filt_on / max(k, 1),
               x_final=float(d.qpos[0]), x_plan=float(g['pel'][min(k, nT - 1), 0]),
               y_drift=float(d.qpos[1] - g['pel'][min(k, nT - 1), 1]), steps_done=k)
    if log:
        out['log'] = {kk: np.array(vv) for kk, vv in L.items()}
    return out
