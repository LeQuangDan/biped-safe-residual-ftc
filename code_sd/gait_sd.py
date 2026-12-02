"""Walking reference for Dan's standup_v5 biped: ZMP preview (LIPM) plan from ../code/gait.py, numerical leg IK
on the MuJoCo model (hip yaw held at 0, ankle pitch keeps the sole level in pitch), CoM correction of the base."""
import os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import gait as G
from build_model import ANKLE_H

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, 'standup_v5.xml')
FOOT_Y = 0.1085                       # lateral ankle position at zero roll
NJ = 10


class IK:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(XML); self.d = mujoco.MjData(self.m)
        self.site = [self.m.site('l_ankle_site').id, self.m.site('r_ankle_site').id]
        self.q = np.array([0, 0, 0.95, -0.35, -0.6] * 2)   # initial guess (bent knees)

    def solve(self, base, lankle, rankle, iters=8):
        m, d = self.m, self.d
        q = self.q.copy()
        jacp = np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:3] = base; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            done = True
            for leg, tgt in enumerate([lankle, rankle]):
                o = 5 * leg
                err = tgt - d.site_xpos[self.site[leg]]
                if np.abs(err).max() > 1e-7:
                    done = False
                mujoco.mj_jacSite(m, d, jacp, None, self.site[leg])
                J = jacp[:, 6 + o + np.array([0, 2, 3])]          # roll, pitch, knee
                dq = np.linalg.solve(J + 1e-9 * np.eye(3), err)
                q[o + np.array([0, 2, 3])] += dq
                q[o + 1] = 0.0
                q[o + 4] = -(q[o + 2] + q[o + 3])                 # sole level in pitch
            if done:
                break
        self.q = q
        return q


def com_of(base, q, ik):
    d = ik.d; d.qpos[:3] = base; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = q
    mujoco.mj_kinematics(ik.m, d); mujoco.mj_comPos(ik.m, d)
    return d.subtree_com[1].copy()


def make_gait(step_len=0.08, t_step=0.60, t_ds=0.12, n_steps=16, z_base=0.70, swing_h=0.04, t_start=1.0, sub=5,
              refine=4, zmp_y=FOOT_Y, t_ds_frac=0.2):
    G.HIP_Y = FOOT_Y
    ik = IK()
    zc = com_of(np.array([0, 0, z_base]), ik.solve(np.array([0, 0, z_base]), np.array([0.005, FOOT_Y, ANKLE_H]),
                                                    np.array([0.005, -FOOT_Y, ANKLE_H])), ik)[2]
    g = G.make_gait(step_len=step_len, t_step=t_step, t_ds=t_ds_frac * t_step, n_steps=n_steps, z_hip=0.0, zc=zc,
                    swing_h=swing_h, t_start=t_start, zmp_y=zmp_y)
    tt = g['t']; dt = tt[1] - tt[0]; idx = np.arange(0, len(tt), sub)
    la = g['lfoot'][idx] + [0.005, 0, ANKLE_H]; ra = g['rfoot'][idx] + [0.005, 0, ANKLE_H]
    base = np.zeros((len(idx), 3)); base[:, :2] = g['com'][idx]; base[:, 2] = z_base
    target = g['com'][idx]
    for it in range(refine + 1):
        ik.q = np.array([0, 0, 0.95, -0.35, -0.6] * 2)
        Q = np.array([ik.solve(base[k], la[k], ra[k]) for k in range(len(idx))])
        if it == refine:
            break
        C = np.array([com_of(base[k], Q[k], ik)[:2] for k in range(len(idx))])
        base[:, :2] += target - C
    q = np.stack([np.interp(tt, tt[idx], Q[:, j]) for j in range(NJ)], 1)
    pel = np.stack([np.interp(tt, tt[idx], base[:, a]) for a in range(3)], 1)
    qd = np.gradient(q, dt, axis=0); qdd = np.gradient(qd, dt, axis=0)
    k = 21; ker = np.ones(k) / k
    qdd = np.stack([np.convolve(np.pad(qdd[:, j], k // 2, mode='edge'), ker, 'valid') for j in range(NJ)], 1)
    return dict(t=tt, q=q, qd=qd, qdd=qdd, pel=pel, lfoot=g['lfoot'], rfoot=g['rfoot'], zmp=g['zmp'], com=g['com'],
                T=float(g['T']), zc=zc)


if __name__ == '__main__':
    import time; t0 = time.time()
    g = make_gait()
    print('time', time.time() - t0, 'zc', g['zc'], 'T', g['T'])
    print('q range', g['q'].min(0).round(2), g['q'].max(0).round(2))
    print('max |qd|', np.abs(g['qd']).max(0).round(2))
