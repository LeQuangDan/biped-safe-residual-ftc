"""Joint-level controllers for the standup_v5 biped, stepped at the simulation rate (500 Hz):
PD, TDC, TDE-NFTSM, TDEC and TDE-NFTSM + residual policy + safety filter (the paper's method).
Includes 14-bit encoder quantisation, filtered differentiation, torque limits and actuator faults."""
import numpy as np

NJ = 10
MBAR = np.tile([0.15, 0.02, 0.08, 0.045, 0.012], 2)
TAU_MAX = np.tile([27.0, 27.0, 120.0, 120.0, 27.0], 2)
U_MAX = 0.3 * TAU_MAX
E_SCALE = 0.15
EPS_SCALE = MBAR * 400.0      # rescaled for this robot (impact-dominated TDE error)
NF = 8


def sig(x, a):
    return np.sign(x) * np.abs(x) ** a


class LPF:
    def __init__(self, fc, dt, y0=None):
        self.a = dt / (dt + 1.0 / (2 * np.pi * fc)); self.y = np.zeros(NJ) if y0 is None else np.array(y0, float)

    def __call__(self, x):
        self.y = self.y + self.a * (x - self.y); return self.y


class JointCtrl:
    def __init__(self, dt, method='NFTSM', K1=10.0, K2=50.0, k1=1.0, k2=0.03, W=None, kappa=('adaptive', 2.0, 8.0),
                 filt=True, adversarial=False, fault=None, enc_bits=14, Kp=None, Kd=None, seed=0, tau_max=None):
        self.dt, self.method, self.K1, self.K2, self.k1, self.k2 = dt, method, K1, K2, k1, k2
        self.W, self.kappa, self.filt, self.adv, self.fault = W, kappa, filt, adversarial, fault
        self.res = 2 * np.pi / 2 ** enc_bits
        self.Kp = np.tile([1080.0, 144.0, 612.0, 306.0, 90.0], 2) if Kp is None else Kp
        self.Kd = np.tile([25.0, 3.4, 14.0, 7.0, 2.1], 2) if Kd is None else Kd
        self.tau_max = TAU_MAX if tau_max is None else tau_max
        self.u_max = 0.3 * self.tau_max
        self.rng = np.random.default_rng(seed)
        self.started = False
        self.stats = dict(tv=np.zeros(NJ), sat=np.zeros(NJ), filt=np.zeros(NJ), n=0)

    def reset(self, q):
        dt = self.dt
        self.qp = np.round(q / self.res) * self.res
        self.vf, self.af = LPF(100.0, dt), LPF(40.0, dt)
        self.tf1, self.tf2 = LPF(100.0, dt), LPF(40.0, dt)
        self.epsf_lp = LPF(20.0, dt)
        self.vp = np.zeros(NJ); self.tau = np.zeros(NJ); self.tau_f = np.zeros(NJ); self.ur = np.zeros(NJ)
        self.v_prev = np.zeros(NJ); self.eps1 = np.zeros(NJ); self.eps2 = np.zeros(NJ); self.kap = np.zeros(NJ)

    def features(self, s, ed, e, epsf):
        return np.stack([np.tanh(s / E_SCALE), np.tanh(ed / (20 * E_SCALE)), np.tanh(e / E_SCALE),
                         self.eps1 / EPS_SCALE, (self.eps1 - self.eps2) / EPS_SCALE, epsf / EPS_SCALE,
                         self.ur / self.u_max, self.tau / self.tau_max], axis=-1)

    def __call__(self, t, q_true, qr, qdr, qddr):
        """Returns the torque applied by the motors (after faults)."""
        dt = self.dt
        qm = np.round(q_true / self.res) * self.res
        vm = self.vf((qm - self.qp) / dt); am = self.af((vm - self.vp) / dt); self.qp, self.vp = qm, vm
        e, ed = qm - qr, vm - qdr
        meth = self.method
        if meth == 'PD':
            tau_c = self.Kp * (qr - qm) + self.Kd * (qdr - vm)
        else:
            Hhat = self.tau_f - MBAR * am
            if meth == 'TDC':
                v = -2 * 40.0 * ed - 40.0 ** 2 * e; s = ed + 40 * e
            else:
                s = e + self.k1 * sig(e, 2.0) + self.k2 * sig(ed, 1.5)
                veq = -(1.0 / (self.k2 * 1.5)) * sig(ed, 0.5) * (1 + self.k1 * 2.0 * np.abs(e))
                v = veq - self.K1 * sig(s, 0.5) - self.K2 * s
            eps_now = self.ur + MBAR * self.v_prev - MBAR * (am - qddr)
            self.eps2, self.eps1 = self.eps1, eps_now
            epsf = self.epsf_lp(eps_now)
            if meth == 'TDEC':
                ur_raw = epsf
            elif meth == 'RL':
                ur_raw = (self.rng.uniform(-1, 1, NJ) * self.u_max if self.adv else
                          self.u_max * np.tanh((self.features(s, ed, e, epsf) * self.W).sum(1)))
            else:
                ur_raw = np.zeros(NJ)
            if meth in ('RL', 'TDEC') and self.filt:
                kap = (np.full(NJ, self.kappa[1]) if self.kappa[0] == 'fixed' else
                       self.kappa[1] + (self.kappa[2] - self.kappa[1]) * np.tanh(np.abs(epsf) / EPS_SCALE))
                lim = MBAR * kap * np.sqrt(np.abs(s))
                ur = np.where(s > 0, np.minimum(ur_raw, lim), np.maximum(ur_raw, -lim))
                ur = np.clip(ur, -self.u_max, self.u_max)
                self.stats['filt'] += np.abs(ur - np.clip(ur_raw, -self.u_max, self.u_max)) > 1e-9
                self.kap = kap
            else:
                ur = np.clip(ur_raw, -self.u_max, self.u_max)
            self.ur = ur; self.v_prev = v
            tau_c = Hhat + MBAR * (qddr + v) + ur
            if getattr(self, 'blend', 1.0) < 1.0:      # training curriculum: PD -> TDE homotopy
                tau_c = self.blend * tau_c + (1 - self.blend) * (self.Kp_b * (qr - qm) + self.Kd_b * (qdr - vm))
        tau_new = np.clip(tau_c, -self.tau_max, self.tau_max)
        self.stats['sat'] += np.abs(tau_c) >= self.tau_max
        self.stats['tv'] += np.abs(tau_new - self.tau) / self.tau_max
        self.stats['n'] += 1
        self.tau = tau_new
        self.tau_f = self.tf2(self.tf1(self.tau))
        tau_a = self.tau.copy()
        f = self.fault
        if f and t >= f['t']:
            j, kind = f['joint'], f['kind']
            on = True
            if kind == 'intermittent':
                on = (np.floor((t - f['t']) / (f.get('period', 2.0) / 2)) % 2) == 0
            if kind in ('loe', 'both') or (kind == 'intermittent' and on):
                tau_a[j] *= f['rho']
            if kind in ('bias', 'both'):
                tau_a[j] += f['phi'] * self.tau_max[j]
        return np.clip(tau_a, -self.tau_max, self.tau_max)
