"""ARS training of the residual policy on Dan's robot (standup_v5) walking with the learned gait (walk_blend)
on the TDE-NFTSM base. Weights shared between legs (5 joints x 8 features). Resumable."""
import sys, os, json, time, numpy as np
from multiprocessing import Pool
import run_sd
from jointctrl import NF

T_EP = 7.0
BASE = dict(K1=10.0)
KAPPA = ('adaptive', 2.0, 8.0)
HARD = [0, 3, 4]          # hip roll, knee, ankle pitch (per leg)
HARD_FRAC = 0.6


def sample_scenario(rng):
    leg = 5 * int(rng.integers(0, 2))
    if rng.uniform() < HARD_FRAC:
        f = dict(joint=leg + int(rng.choice(HARD)), kind='loe', rho=float(rng.uniform(0.2, 0.35)), phi=0.0,
                 t=float(rng.uniform(2.5, 3.5)))
    else:
        kind = ['loe', 'bias', 'both'][int(rng.integers(0, 3))]
        f = dict(joint=leg + int(rng.integers(0, 5)), kind=kind, rho=float(rng.uniform(0.25, 0.6)),
                 phi=float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.2)), t=float(rng.uniform(2.5, 3.5)))
    return dict(fault=f, payload=float(rng.uniform(0, 4)), cmd=float(rng.uniform(0.15, 0.3)),
                seed=int(rng.integers(1 << 30)))


def episode_cost(o, T=T_EP):
    if o['fell']:
        return 40.0 + 20.0 * (1 - o['t_fall'] / T)
    return float((np.degrees(o['rms_post']) / 3.0).mean() * 3 + (np.degrees(o['peak_post']) / 15.0).mean() * 3
                 + 2.0 * (o['tv'] / 6.0).mean() + 2.0 * o['filt'].mean())


def _eval(args):
    W5, sc = args
    o = run_sd.run('RL', W=np.vstack([W5, W5]), T=T_EP, kappa=KAPPA, **BASE, **sc)
    return episode_cost(o)


def generic_init():
    g = np.array(json.load(open('../code/policy_biped.json'))['W'])      # rows: HR, HP, K, AP, AR
    return np.vstack([g[0], np.zeros(NF), g[1], g[2], g[3]])


def main(iters=30, n_dir=8, top=4, n_sc=6, step=0.02, noise=0.1, out='policy_sd.json'):
    if os.path.exists(out):
        P = json.load(open(out)); W = np.array(P['W']); hist = P['hist']
    else:
        W = generic_init() if os.environ.get('INIT', 'generic') == 'generic' else np.zeros((5, NF)); hist = []
    rng = np.random.default_rng(len(hist) + 7)
    pass                     # do not load torch in the parent: fork + torch threads deadlock
    with Pool(4) as pool:
        while len(hist) < iters:
            t0 = time.time()
            scs = [sample_scenario(rng) for _ in range(n_sc)]
            d = rng.standard_normal((n_dir, 5, NF))
            Ws = np.concatenate([W + noise * d, W - noise * d])
            jobs = [(Ws[p], sc) for p in range(2 * n_dir) for sc in scs]
            c = np.array(pool.map(_eval, jobs)).reshape(2 * n_dir, n_sc).mean(1)
            cp, cm = c[:n_dir], c[n_dir:]
            order = np.argsort(np.minimum(cp, cm))[:top]
            sd = np.concatenate([cp[order], cm[order]]).std() + 1e-8
            W = W - step / (top * sd) * np.einsum('k,kif->if', cp[order] - cm[order], d[order])
            hist.append(dict(it=len(hist), cost_mean=float(c.mean()), cost_best=float(c.min()), sec=time.time() - t0, W=W.tolist()))
            print(f"it {len(hist)-1:3d} mean {c.mean():.2f} best {c.min():.2f} ({time.time()-t0:.0f}s)", flush=True)
            json.dump(dict(W=W.tolist(), hist=hist, base=BASE, kappa=KAPPA), open(out, 'w'))


if __name__ == '__main__':
    main(iters=int(sys.argv[1]) if len(sys.argv) > 1 else 30, noise=float(os.environ.get('NOISE', 0.01)),
         step=float(os.environ.get('STEP', 0.01)), n_sc=int(os.environ.get('NSC', 8)),
         out=os.environ.get('POLICY_OUT', __import__('build_model').POLICY))
