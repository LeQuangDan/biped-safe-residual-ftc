"""Gymnasium env: walking policy for the standup_v5 biped (gait level). The policy outputs joint position
targets at 50 Hz; a stiff joint PD (torque-limited, 500 Hz) tracks them in training. At evaluation the same targets
are tracked by the model-free fault-tolerant joint controllers of the paper (walk_sd.run)."""
import os
FOBS = os.environ.get("FAULT_OBS", "0") == "1"   # append TDE-based fault signals to the observation
FLP = 0.002 / 0.3                                  # 0.3 s low-pass of the fault signals
VSIG = float(os.environ.get("VSIG", 0.05)); VW = float(os.environ.get("VW", 2.0))
import os, numpy as np, mujoco, gymnasium as gym
from gymnasium import spaces
from build_model import ANKLE_H, XML_PATH

HERE = os.path.dirname(os.path.abspath(__file__))
XML = XML_PATH
DZ = ANKLE_H - 0.0274          # extra sole height of the robot variant vs v5 (0 for v5): same joint posture
NJ = 10
TAU_MAX = np.tile([27.0, 27.0, 120.0, 120.0, 27.0], 2)
KP = np.tile([1080.0, 144.0, 612.0, 306.0, 90.0], 2)     # stiff tracking (~60 rad/s), like the TDE loop
KD = np.tile([25.0, 3.4, 14.0, 7.0, 2.1], 2)
ALPHA = 0.002 / (0.002 + 1.0 / (2 * np.pi * 15.0))     # 15 Hz smoothing of the 50 Hz targets (same as deployment)
ACT_SCALE = 0.3
REF2 = True
ADM = os.environ.get('ADM', '0') == '1'   # PD-emulating admittance reference: r = tgt - tau_lp/KP
ADM_A = 2 * np.pi * 30.0
WN = 2 * np.pi * float(os.environ.get('WNHZ', 8.0))      # reference filter bandwidth (rad/s)
SUB = 10                 # 10 x 2 ms = 20 ms (50 Hz)


class BipedWalk(gym.Env):
    def __init__(self, seed=0, v_range=(0.1, 0.4), push=True, payload=(0.0, 5.0), ep_len=1000, tau_max=None, ctrl=None):
        """ctrl: None (stiff PD, as first trained) or dict of jointctrl.JointCtrl kwargs (e.g. method='NFTSM')."""
        self.ctrl_kw = ctrl
        self.m = mujoco.MjModel.from_xml_path(XML); self.m.opt.timestep = 0.002
        self.m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.d = mujoco.MjData(self.m)
        self.base_mass = self.m.body_mass[1]
        self.rng = np.random.default_rng(seed)
        self.v_range, self.push, self.payload, self.ep_len = v_range, push, payload, ep_len
        self.tau_max = TAU_MAX if tau_max is None else tau_max
        # default (standing) pose from the gait IK
        import gait_sd
        ik = gait_sd.IK(); bx = 0.0
        for _ in range(6):        # shift the base so that the CoM is above the middle of the feet
            self.q0 = ik.solve(np.array([bx, 0, 0.64 + DZ]), np.array([0.005, 0.1085, ANKLE_H]), np.array([0.005, -0.1085, ANKLE_H]))
            bx += 0.02 - gait_sd.com_of(np.array([bx, 0, 0.64 + DZ]), self.q0, ik)[0]
        self.observation_space = spaces.Box(-np.inf, np.inf, (3 + 3 + 3 + NJ * 3 + 2 + (2 * NJ if FOBS else 0),), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (NJ,), np.float32)
        self.lsite, self.rsite = self.m.site('l_sole_site').id, self.m.site('r_sole_site').id
        self.lgeom, self.rgeom = self.m.geom('l_sole').id, self.m.geom('r_sole').id
        self.period = 0.6

    def _obs(self):
        d = self.d
        R = d.xmat[1].reshape(3, 3)
        g = R.T @ np.array([0, 0, -1.0])
        w = d.qvel[3:6]                                   # free joint angular velocity (local frame)
        ph = 2 * np.pi * self.t / self.period
        return np.concatenate([w * 0.25, g, self.cmd * np.array([2.0, 2.0, 0.25]), (d.qpos[7:] - self.q0),
                               d.qvel[6:] * 0.05, self.a_prev, [np.sin(ph), np.cos(ph)]]
                              + ([self.f_eps * 10.0, self.f_tau * 3.0] if FOBS else [])).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        m.body_mass[1] = self.base_mass + self.rng.uniform(*self.payload)
        for gid in (self.lgeom, self.rgeom):
            m.geom_friction[gid, 0] = self.rng.uniform(0.6, 1.2)
        d.qpos[3:7] = [1, 0, 0, 0]; d.qpos[7:] = self.q0 + self.rng.normal(0, 0.02, NJ)
        d.qpos[2] = 0.64 + DZ
        mujoco.mj_forward(m, d)
        d.qpos[2] -= min(d.site_xpos[self.lsite][2], d.site_xpos[self.rsite][2]) - 0.001
        mujoco.mj_forward(m, d)
        self.t, self.k = 0.0, 0
        self.cmd = np.array([self.rng.uniform(*self.v_range), 0.0, 0.0])
        if self.rng.uniform() < 0.05:
            self.cmd[0] = 0.0
        self.a_prev = np.zeros(NJ); self.air = np.zeros(2); self.tgt_f = d.qpos[7:].copy(); self.tdot_prev = np.zeros(NJ)
        self.err2 = np.zeros(NJ); self.nerr = 0; self.r_pos = d.qpos[7:].copy(); self.r_vel = np.zeros(NJ); self.tau_lp = np.zeros(NJ); self.tau_last = np.zeros(NJ)
        self.f_eps = np.zeros(NJ); self.f_tau = np.zeros(NJ)
        if self.ctrl_kw is not None:
            import jointctrl as JC
            kw = dict(self.ctrl_kw)
            if callable(kw.get('fault')):
                kw['fault'] = kw['fault'](self.rng)
            self.jc = JC.JointCtrl(m.opt.timestep, seed=int(self.rng.integers(1 << 30)), **kw)
            self.jc.reset(d.qpos[7:].copy())
            self.jc.blend, self.jc.Kp_b, self.jc.Kd_b = getattr(self, 'beta', float(os.environ.get('BETA', 1.0))), KP, KD
            for _ in range(150):                 # let the TDE loop settle while standing (0.3 s)
                d.ctrl[:] = self.jc(0.0, d.qpos[7:].copy(), self.q0, np.zeros(NJ), np.zeros(NJ)); mujoco.mj_step(m, d)
        return self._obs(), {}

    def step(self, a):
        m, d = self.m, self.d
        a = np.clip(a, -1, 1)
        target = self.q0 + ACT_SCALE * a
        tau_sum = 0.0
        for _ in range(SUB):
            tf_prev = self.tgt_f.copy()
            self.tgt_f += ALPHA * (target - self.tgt_f)
            tdot = (self.tgt_f - tf_prev) / m.opt.timestep
            if self.ctrl_kw is not None and REF2:
                # 2nd-order critically damped reference filter (smooth velocity, bounded acceleration)
                acc = WN ** 2 * (target - self.r_pos) - 2 * WN * self.r_vel
                self.r_vel = self.r_vel + acc * m.opt.timestep; self.r_pos = self.r_pos + self.r_vel * m.opt.timestep
                self.tgt_f, tdot, tdd_ref = self.r_pos.copy(), self.r_vel.copy(), acc
            if self.ctrl_kw is None:
                tau = np.clip(KP * (self.tgt_f - d.qpos[7:]) + KD * (tdot - d.qvel[6:]), -self.tau_max, self.tau_max)
            else:
                tdd = tdd_ref if REF2 else (tdot - self.tdot_prev) / m.opt.timestep
                if ADM:
                    self.tau_lp += ADM_A * m.opt.timestep * (self.tau_last - self.tau_lp)
                    self.tgt_f = self.tgt_f - self.tau_lp / KP
                tau = self.jc(self.t + _ * m.opt.timestep, d.qpos[7:].copy(), self.tgt_f, tdot, tdd)
                self.tau_last = tau.copy()
                if FOBS:      # model-free fault signals from the joint layer: TDE error and commanded torque
                    self.f_eps += FLP * (np.abs(self.jc.eps1) / self.tau_max - self.f_eps)
                    self.f_tau += FLP * (np.abs(self.jc.tau) / self.tau_max - self.f_tau)
                if ADM:
                    self.tgt_f = self.tgt_f + self.tau_lp / KP
                if self.t >= 1.0:
                    self.err2 += (d.qpos[7:] - self.tgt_f) ** 2; self.nerr += 1
                if getattr(self, 'elog', None) is not None:
                    self.elog.append(d.qpos[7:] - self.tgt_f)
            self.tdot_prev = tdot
            d.ctrl[:] = tau; mujoco.mj_step(m, d); tau_sum += np.sum((tau / self.tau_max) ** 2)
        self.t += SUB * m.opt.timestep; self.k += 1
        if self.push and self.rng.uniform() < 0.004:
            d.qvel[0:2] += self.rng.uniform(-0.4, 0.4, 2)
        # rewards
        R = d.xmat[1].reshape(3, 3)
        v = R.T @ d.qvel[:3]
        w = d.qvel[3:6]
        up = R[2, 2]
        # foot contact
        con = np.zeros(2)
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if self.lgeom in (g1, g2): con[0] = 1
            if self.rgeom in (g1, g2): con[1] = 1
        ph = (self.t / self.period) % 1.0
        want_stance = np.array([ph < 0.5, ph >= 0.5]).astype(float)     # left stance first half
        if self.cmd[0] == 0.0 and False:
            want_stance[:] = 1
        r_v = np.exp(-((v[0] - self.cmd[0]) ** 2 + v[1] ** 2) / VSIG)
        r_w = np.exp(-(w[2] ** 2) / 0.1)
        r_gait = np.mean(np.where(con == want_stance, 1.0, -1.0))
        fz = np.array([d.site_xpos[self.lsite][2], d.site_xpos[self.rsite][2]])
        r_clear = np.sum((1 - want_stance) * np.clip(fz / 0.04, 0, 1))      # lift the swing foot
        h = d.qpos[2]
        r_h = np.exp(-((h - 0.62 - DZ) ** 2) / 0.002)
        r_up = up
        p_act = np.sum((a - self.a_prev) ** 2)
        p_tau = tau_sum / SUB / NJ
        p_ang = w[0] ** 2 + w[1] ** 2
        # foot slip
        slip = 0.0
        for s, sid in enumerate((self.lsite, self.rsite)):
            if con[s]:
                vel = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, sid, vel, 0)
                slip += np.sum(vel[3:5] ** 2)
        p_track = np.mean((self.tgt_f - d.qpos[7:]) ** 2) / 0.003     # keep references trackable
        rew = (VW * r_v + 0.5 * r_clear - 0.2 * p_track + 0.5 * r_w + 1.0 * r_gait + 0.3 * r_h + 0.3 * r_up - 0.02 * p_act - 0.2 * p_tau
               - 0.05 * p_ang - 0.5 * slip + 0.2)
        self.a_prev = a.copy()
        fell = h < 0.42 + DZ or up < 0.6 or not np.isfinite(d.qpos).all()
        trunc = self.k >= self.ep_len
        if fell:
            rew -= 5.0
        return self._obs(), float(rew), bool(fell), bool(trunc), {}


if __name__ == '__main__':
    import time
    e = BipedWalk(); o, _ = e.reset(seed=0); t0 = time.time(); n = 0
    for i in range(2000):
        o, r, term, tr, _ = e.step(e.action_space.sample() * 0.0); n += 1
        if term or tr:
            print('ended at', i, 'term', term); o, _ = e.reset()
    print('steps/s', n / (time.time() - t0), 'obs dim', o.shape)
