"""Walking reference for the 10-DOF biped: ZMP preview control on a linear inverted pendulum,
swing-foot trajectories, and analytic leg inverse kinematics -> joint references q_d, qd_d, qdd_d."""
import numpy as np
from scipy.linalg import solve_discrete_are

L1 = L2 = 0.35            # thigh, shank
ANKLE_TO_SOLE = 0.055
HIP_Y, HIP_Z = 0.09, -0.06
JOINTS = ['l_hip_roll', 'l_hip_pitch', 'l_knee', 'l_ankle_pitch', 'l_ankle_roll',
          'r_hip_roll', 'r_hip_pitch', 'r_knee', 'r_ankle_pitch', 'r_ankle_roll']


def leg_ik(p):
    """p: (T,3) ankle position relative to the hip joint, pelvis frame. Returns (T,5) joint angles
    [hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll] with the foot kept flat."""
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    r = np.arctan2(py, -pz)
    pzr = -np.sqrt(py ** 2 + pz ** 2)
    Lsq = px ** 2 + pzr ** 2
    c = np.clip((L1 ** 2 + L2 ** 2 - Lsq) / (2 * L1 * L2), -1, 1)
    k = np.pi - np.arccos(c)
    phi = np.arctan2(-px, -pzr)
    beta = np.arctan2(L2 * np.sin(k), L1 + L2 * np.cos(k))
    hp = phi - beta
    return np.stack([r, hp, k, -(hp + k), -r], 1)


def preview_gains(zc, dt, n_prev):
    g = 9.81
    A = np.array([[1, dt, dt ** 2 / 2], [0, 1, dt], [0, 0, 1]])
    B = np.array([[dt ** 3 / 6], [dt ** 2 / 2], [dt]])
    C = np.array([[1, 0, -zc / g]])
    # augmented system with integrated ZMP error (Katayama form)
    A1 = np.block([[np.eye(1), C @ A], [np.zeros((3, 1)), A]])
    B1 = np.vstack([C @ B, B])
    Q = np.diag([1.0, 0, 0, 0]); R = np.array([[1e-6]])
    P = solve_discrete_are(A1, B1, Q, R)
    K = np.linalg.solve(R + B1.T @ P @ B1, B1.T @ P @ A1)
    Ac = A1 - B1 @ K
    I1 = np.array([[1, 0, 0, 0]]).T
    Gd = [-K[0, 0]]
    X = -Ac.T @ P @ I1
    for _ in range(1, n_prev):
        Gd.append((np.linalg.solve(R + B1.T @ P @ B1, B1.T @ X)).item())
        X = Ac.T @ X
    return A, B, C, K, np.array(Gd)


def make_gait(step_len=0.10, t_step=0.70, t_ds=0.15, n_steps=14, z_hip=0.66, zc=0.60, com_dx=0.0, swing_h=0.05,
              dt=1e-3, t_start=1.0, t_end_pad=1.5, zmp_y=None):
    """Returns dict with time t, joint refs q/qd/qdd (T,10), pelvis and foot plans."""
    # footsteps: start in double support, left foot first to swing (right foot stance)
    feet = []                                    # (time_start_SS, swing_side, target_x, target_y)
    lx, rx = 0.0, 0.0
    t = t_start
    side = 'l'
    for i in range(n_steps):
        sl = step_len if 0 < i < n_steps - 1 else step_len / 2
        if side == 'l':
            feet.append((t, 'l', lx, lx + sl if i < n_steps - 1 else rx)); lx = lx + sl if i < n_steps - 1 else rx
        else:
            feet.append((t, 'r', rx, rx + sl if i < n_steps - 1 else lx)); rx = rx + sl if i < n_steps - 1 else lx
        t += t_step
        side = 'r' if side == 'l' else 'l'
    T_total = t + t_end_pad
    tt = np.arange(0, T_total, dt)
    nT = len(tt)
    # ZMP reference (xy) at fine dt
    zmp = np.zeros((nT, 2))
    lpos = np.zeros((nT, 3)); rpos = np.zeros((nT, 3))
    lpos[:, 1], rpos[:, 1] = HIP_Y, -HIP_Y
    lcur, rcur = 0.0, 0.0
    zmp[:] = [0.0, 0.0]
    ZY = HIP_Y if zmp_y is None else zmp_y           # lateral ZMP target (default: under the ankle)
    for (ts, s, x0, x1) in feet:
        t_ss = t_step - t_ds
        # during SS of this step, ZMP under stance foot; swing foot moves x0->x1
        stance_x = rcur if s == 'l' else lcur
        stance_y = -ZY if s == 'l' else ZY
        m_ss = (tt >= ts) & (tt < ts + t_ss)
        ph = np.clip((tt[m_ss] - ts) / t_ss, 0, 1)
        sm = ph ** 3 * (10 - 15 * ph + 6 * ph ** 2)
        zmp[m_ss] = [stance_x, stance_y]
        pos = lpos if s == 'l' else rpos
        pos[m_ss, 0] = x0 + (x1 - x0) * sm
        pos[m_ss, 2] = swing_h * np.sin(np.pi * ph)
        after = tt >= ts + t_ss
        pos[after, 0] = x1
        if s == 'l':
            lcur = x1
        else:
            rcur = x1
        # double support afterwards: ZMP moves to the new stance foot (the one that just landed)
        m_ds = (tt >= ts + t_ss) & (tt < ts + t_step)
        ph = (tt[m_ds] - ts - t_ss) / t_ds
        new_y = ZY if s == 'l' else -ZY
        zmp[m_ds, 0] = stance_x + (x1 - stance_x) * ph
        zmp[m_ds, 1] = stance_y + (new_y - stance_y) * ph
        later = tt >= ts + t_step
        zmp[later] = [x1, new_y]
    # final: ZMP back to centre
    t_last = feets_end = feet[-1][0] + t_step
    m = tt >= t_last
    ph = np.clip((tt[m] - t_last) / 0.5, 0, 1)
    zmp[m, 1] = zmp[m, 1][0] * (1 - ph)
    # initial: ZMP centre then shift to right foot before first swing (left)
    m0 = tt < t_start
    ph = np.clip((tt[m0] - (t_start - 0.6)) / 0.6, 0, 1)
    zmp[m0, 0] = 0.0
    zmp[m0, 1] = -ZY * ph
    # preview control at dt_p = 10 ms
    dtp = 0.01
    stride = int(round(dtp / dt))
    zp = zmp[::stride]
    n_prev = 160
    A, B, C, K, Gd = preview_gains(zc, dtp, n_prev)
    zpad = np.vstack([zp, np.repeat(zp[-1:], n_prev, 0)])
    com = np.zeros((len(zp), 2))
    for ax in range(2):
        x = np.zeros(3); x[0] = zp[0, ax]; e_int = 0.0
        for k in range(len(zp)):
            y = (C @ x).item()
            e_int += y - zp[k, ax]
            u = -K[0, 0] * e_int - K[0, 1:] @ x - Gd[1:] @ zpad[k + 1:k + n_prev, ax]
            com[k, ax] = x[0]
            x = A @ x + B[:, 0] * u
    comf = np.stack([np.interp(tt, tt[::stride], com[:, a]) for a in range(2)], 1)
    # pelvis = CoM in xy (approximation), constant height
    pel = np.zeros((nT, 3)); pel[:, :2] = comf; pel[:, 0] -= com_dx; pel[:, 2] = z_hip - HIP_Z
    # ankle targets relative to hip joints (pelvis upright, no yaw)
    def rel(footpos, hy):
        ankle = footpos + np.array([0, 0, ANKLE_TO_SOLE])
        hipj = pel + np.array([0, hy, HIP_Z])
        return ankle - hipj
    ql = leg_ik(rel(lpos, HIP_Y))
    qr = leg_ik(rel(rpos, -HIP_Y))
    q = np.hstack([ql, qr])
    # smooth derivatives
    qd = np.gradient(q, dt, axis=0)
    qdd = np.gradient(qd, dt, axis=0)
    k = 21
    ker = np.ones(k) / k
    qdd = np.stack([np.convolve(np.pad(qdd[:, j], k // 2, mode='edge'), ker, 'valid') for j in range(10)], 1)
    return dict(t=tt, q=q, qd=qd, qdd=qdd, pel=pel, lfoot=lpos, rfoot=rpos, zmp=zmp, com=comf, feet=feet,
                t_step=t_step, t_ds=t_ds, t_start=t_start, T=T_total)

