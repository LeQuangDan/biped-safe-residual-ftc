"""Online walking reference for the standup_v5 biped (no ankle roll): LIP/ALIP-style foot placement in both
directions (Gong & Grizzle 2022 style, velocity form), fixed step period, no double support.
Stance leg: IK keeps the base level at a constant height above the stance ankle, at its measured horizontal
position (horizontal CoM motion is left to the pendulum). Swing leg: IK to a smooth swing-foot trajectory whose
landing point is updated every tick. Output: joint references q_d (10,) for the joint-level controller."""
import numpy as np, mujoco
from gait_sd import XML
from build_model import ANKLE_H

G0 = 9.81


class LegIK:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_path(XML); self.d = mujoco.MjData(self.m)
        self.site = [self.m.site('l_ankle_site').id, self.m.site('r_ankle_site').id]
        self.q = np.array([0, 0, 0.95, -0.35, -0.6] * 2, dtype=float)
        self.J = np.zeros((3, self.m.nv))
        self.lo, self.hi = self.m.jnt_range[1:, 0], self.m.jnt_range[1:, 1]

    def solve(self, base, ankles, iters=3):
        m, d, q = self.m, self.d, self.q
        for _ in range(iters):
            d.qpos[:3] = base; d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            for leg in range(2):
                o = 5 * leg; cols = o + np.array([0, 2, 3])
                err = ankles[leg] - d.site_xpos[self.site[leg]]
                mujoco.mj_jacSite(m, d, self.J, None, self.site[leg])
                q[cols] += np.linalg.lstsq(self.J[:, 6 + cols], err, rcond=None)[0]
                q[o + 1] = 0.0
                q[o + 4] = -(q[o + 2] + q[o + 3])
        np.clip(q, self.lo, self.hi, out=q)
        self.q = q
        return q.copy()


class Walker:
    def __init__(self, T_step=0.36, v_des=0.15, width=0.20, h_base=0.63, swing_h=0.05, t_start=0.5,
                 w_min=0.14, w_max=0.34, s_max=0.20, gain_y=1.0, gain_x=1.0, shift=0.03, t_shift=0.25, freeze=0.75, tc=0.03, ki=0.0):
        self.T, self.v_des, self.W, self.hb, self.sh, self.t0 = T_step, v_des, width, h_base, swing_h, t_start
        self.w_min, self.w_max, self.s_max, self.gy, self.gx = w_min, w_max, s_max, gain_y, gain_x
        self.ik = LegIK()
        self.shift, self.t_shift = shift, t_shift
        self.freeze, self.tc, self.new_step = freeze, tc, True
        self.ki, self.bias = ki, np.zeros(2)
        self.started = False
        self.stance = 1                     # 0 = left, 1 = right stance first (left swings first)
        self.t_sw = 0.0
        self.feet = None                     # (2,3) ankle positions of the current stance/swing-start feet
        self.lift = None
        self.target = None

    def _place(self, com, vcom, H, t_rem):
        """Landing point (xy) of the swing foot so that the next step ends with the desired velocities."""
        l = np.sqrt(G0 / H); T = self.T
        st = self.feet[self.stance][:2]
        xc = com[:2] - st
        c, s = np.cosh(l * t_rem), np.sinh(l * t_rem)
        x_end = xc * c + vcom[:2] / l * s            # CoM rel. stance foot at touchdown
        v_end = xc * l * s + vcom[:2] * c
        com_end = st + x_end
        side_next = 1 - self.stance                   # swing leg becomes stance; 0=left(+y)
        sgn = 1.0 if side_next == 0 else -1.0
        vdes = np.array([l * self.v_des * T / 2 / np.tanh(l * T / 2) if self.v_des else 0.0,
                         -sgn * l * self.W / 2 * np.tanh(l * T / 2)])
        cT, sT = np.cosh(l * T), np.sinh(l * T)
        xc_plus = (vdes - v_end * cT) / (l * sT)
        xc_plus = np.array([self.gx, self.gy]) * xc_plus + (1 - np.array([self.gx, self.gy])) * np.array([-self.v_des * T / 2, -sgn * self.W / 2])
        p = com_end - xc_plus - self.bias
        # kinematic limits relative to stance foot
        dy = sgn * (p[1] - st[1]); dy = np.clip(dy, self.w_min, self.w_max); p[1] = st[1] + sgn * dy
        p[0] = np.clip(p[0], st[0] - self.s_max, st[0] + self.s_max)
        return p

    def __call__(self, t, d, m):
        mujoco.mj_subtreeVel(m, d)
        com = d.subtree_com[1].copy(); vcom = d.subtree_linvel[1].copy()
        if self.feet is None:
            self.feet = np.stack([d.site('l_ankle_site').xpos.copy(), d.site('r_ankle_site').xpos.copy()])
            self.zg = self.feet[:, 2].mean()
            self.dz = d.qpos[2] - self.zg                     # base height above ankles at start
            self.xy0 = d.qpos[:2].copy()
        base = np.array([d.qpos[0], d.qpos[1], self.zg + self.hb - ANKLE_H])
        if t < self.t0:
            # stand: ramp base height to the walking height
            a = t / self.t0
            base[:2] = self.xy0
            tau_s = np.clip((t - (self.t0 - self.t_shift)) / self.t_shift, 0, 1)
            base[1] -= self.shift * tau_s ** 2            # push the CoM toward the first stance foot (right)
            base[2] = self.zg + (1 - a) * self.dz + a * (self.hb - ANKLE_H)
            return self.ik.solve(base, self.feet), 0
        if not self.started or t - self.t_sw >= self.T:
            if self.started:                                   # touchdown: update velocity-error integral
                vd_now = np.array([self.v_des, 0.0])
                self.bias += self.ki * (vcom[:2] - vd_now) * self.T * np.array([1.0, 0.0])
                self.bias = np.clip(self.bias, -0.08, 0.08)
            if self.started:                                   # touchdown: swing foot becomes stance
                sw = 1 - self.stance
                pa = d.site('l_ankle_site' if sw == 0 else 'r_ankle_site').xpos.copy()
                self.feet[sw] = np.array([pa[0], pa[1], self.zg])        # measured touchdown point
                self.stance = 1 - self.stance
            self.started = True; self.t_sw = t if not hasattr(self, 't_next') else self.t_next
            self.t_next = self.t_sw + self.T
            self.lift = self.feet[1 - self.stance].copy(); self.new_step = True
        ph = np.clip((t - self.t_sw) / self.T, 0, 1)
        H = max(com[2] - self.zg, 0.3)
        raw = self._place(com, vcom, H, max(self.T - (t - self.t_sw), 0.0))
        if ph < 1e-9 or not hasattr(self, 'tgt_f') or self.new_step:
            self.tgt_f = raw.copy(); self.new_step = False
        if ph < self.freeze:
            self.tgt_f += (raw - self.tgt_f) * min(1.0, 1e-3 / self.tc)   # low-pass the landing point
        tgt = self.tgt_f
        self.target_full = np.array([tgt[0], tgt[1], self.zg])
        sw = 1 - self.stance
        smo = ph ** 3 * (10 - 15 * ph + 6 * ph ** 2)
        ph2 = np.clip((ph - 0.1) / 0.7, 0, 1)
        horiz = ph2 ** 3 * (10 - 15 * ph2 + 6 * ph2 ** 2)      # start after lift-off, reach landing xy at 80%
        p = self.lift.copy()
        p[:2] = self.lift[:2] + (tgt - self.lift[:2]) * horiz
        p[2] = self.zg + self.sh * np.sin(np.pi * ph) - 0.004 * ph
        ank = self.feet.copy(); ank[sw] = p
        return self.ik.solve(base, ank), 1 + sw
