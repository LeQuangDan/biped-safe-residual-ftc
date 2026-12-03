"""Evaluation of all controllers on Dan's robot (standup_v5) walking with the learned gait; writes results_sd.json."""
import json, sys, os, numpy as np
from multiprocessing import Pool
import run_sd

import build_model as BM
POL = json.load(open(BM.POLICY))
W5 = np.array(POL['W']); W = np.vstack([W5, W5])
KAP = ('adaptive', 2.0, 8.0)
NEP = 24
T = 10.0
TF = 3.0
HR, HY, HP, KN, AP = [0, 5], [1, 6], [2, 7], [3, 8], [4, 9]

METHODS = {
    'PD': ('PD', {}),
    'TDC': ('TDC', {}),
    'TDE-NFTSM, K1=10': ('NFTSM', dict(K1=10.0)),
    'TDE-NFTSM, K1=40': ('NFTSM', dict(K1=40.0)),
    'TDEC, K1=10': ('TDEC', dict(K1=10.0, kappa=KAP)),
    'Proposed, K1=10': ('RL', dict(K1=10.0, W=W, kappa=KAP)),
    'Proposed, no filter': ('RL', dict(K1=10.0, W=W, filt=False)),
    'Proposed, fixed kappa=8': ('RL', dict(K1=10.0, W=W, kappa=('fixed', 8.0))),
}


def common(rng):
    return dict(payload=float(rng.uniform(0, 4)), cmd=float(rng.uniform(0.15, 0.3)), seed=int(rng.integers(1 << 30)))


def scenarios(rng):
    S = {}
    def mk(name, joints, kind, rho=1.0, phi=0.0, n=NEP):
        S[name] = [dict(fault=None if kind is None else dict(joint=int(rng.choice(joints)), kind=kind, rho=rho,
                                                              phi=float(rng.choice([-1, 1]) * phi), t=TF),
                        **common(rng)) for _ in range(n)]
    mk('Nominal', None, None)
    mk('S1', KN, 'loe', rho=0.25)
    mk('S2', HR, 'loe', rho=0.2)
    mk('S3', HP, 'both', rho=0.4, phi=0.1)
    mk('S4a', KN, 'loe', rho=0.15)
    mk('S4b', AP, 'bias', phi=0.3)
    mk('S5', KN, 'intermittent', rho=0.25)
    lst = []
    for i in range(2 * NEP):
        j = int(rng.integers(0, 10)); kind = ['loe', 'bias', 'both'][int(rng.integers(0, 3))]
        lst.append(dict(fault=dict(joint=j, kind=kind, rho=float(rng.uniform(0.25, 0.6)),
                                   phi=float(rng.choice([-1, 1]) * rng.uniform(0.05, 0.2)), t=TF), **common(rng)))
    S['Mixed'] = lst
    return S


def _job(a):
    method, kw, sc = a
    o = run_sd.run(method, T=T, **kw, **sc)
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in o.items()}


def summarize(outs):
    fell = np.array([o['fell'] for o in outs]); ok = ~fell
    def med(key, red):
        v = [red(np.array(o[key])) for o, k in zip(outs, ok) if k]
        return float(np.median(v)) if v else float('nan')
    return dict(fall=float(fell.mean() * 100), n=len(outs),
                rms_post=med('rms_post', lambda a: np.degrees(np.sqrt((a ** 2).mean()))),
                rms_pre=med('rms_pre', lambda a: np.degrees(np.sqrt((a ** 2).mean()))),
                peak=med('peak_post', lambda a: np.degrees(a.max())),
                tv=med('tv', np.mean), filt=med('filt', lambda a: 100 * a.mean()),
                sat=med('sat', lambda a: 100 * a.mean()),
                dist=float(np.median([o['x_final'] for o in outs])),
                t_fall=float(np.median([o['t_fall'] for o in outs])))


def main():
    S = scenarios(np.random.default_rng(2026))
    jobs, keys = [], []
    for sn, lst in S.items():
        for mn, (m, kw) in METHODS.items():
            for sc in lst:
                jobs.append((m, kw, sc)); keys.append((sn, mn))
    for mn, kw in [('Random residual, filtered', dict(kappa=KAP)), ('Random residual, unfiltered', dict(filt=False))]:
        for sc in S['S3']:
            jobs.append(('RL', dict(K1=10.0, W=W, adversarial=True, **kw), sc)); keys.append(('S6', mn))
    for K1 in [5, 10, 20, 40, 80, 160]:
        for sc in S['Mixed']:
            jobs.append(('NFTSM', dict(K1=float(K1)), sc)); keys.append(('Pareto', f'NFTSM K1={K1}'))
    with Pool(4) as p:
        outs = p.map(_job, jobs, chunksize=4)
    grouped = {}
    for k, o in zip(keys, outs):
        grouped.setdefault(k, []).append(o)
    res = {}
    for (sn, mn), lst in grouped.items():
        res.setdefault(sn, {})[mn] = summarize(lst)
    json.dump(res, open(os.environ.get('OUT', BM.RESULTS), 'w'), indent=1)
    for sn, dct in res.items():
        print('==', sn)
        for mn, r in dct.items():
            print(f"  {mn:30s} fall {r['fall']:5.1f}%  rms {r['rms_post']:.3f}  peak {r['peak']:.2f}  pre {r['rms_pre']:.3f}  tv {r['tv']:.2f}  filt {r['filt']:.1f}%  dist {r['dist']:.2f}")


if __name__ == '__main__':
    main()
