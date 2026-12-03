"""Pick the ARS iteration with the fewest falls on validation episodes drawn separately from training and test.
Usage: python3 select_sd.py <policy.json> [iterations...]  (writes <policy>_SELECTION.txt and the chosen W into <policy>)"""
import sys, json, numpy as np
from multiprocessing import Pool
import train_sd, run_sd

NVAL = 64


def _job(a):
    W5, sc = a
    W = None if W5 is None else np.vstack([W5, W5])
    if W is None:
        o = run_sd.run('NFTSM', T=train_sd.T_EP, **train_sd.BASE, **sc)
    else:
        o = run_sd.run('RL', W=W, T=train_sd.T_EP, kappa=train_sd.KAPPA, **train_sd.BASE, **sc)
    return o['fell'], train_sd.episode_cost(o)


if __name__ == '__main__':
    path = sys.argv[1]; P = json.load(open(path)); H = P['hist']
    its = [int(i) for i in sys.argv[2:]] or list(range(9, len(H), 10))
    rng = np.random.default_rng(424242); val = [train_sd.sample_scenario(rng) for _ in range(NVAL)]
    cands = [('base', None)] + [(f'it{i+1}', np.array(H[i]['W'])) for i in its]
    with Pool(4) as p:
        res = {n: p.map(_job, [(W, sc) for sc in val]) for n, W in cands}
    lines = []
    for n, r in res.items():
        f = 100 * np.mean([x[0] for x in r]); c = np.mean([x[1] for x in r])
        lines.append((n, f, c)); print(f'{n:6s} falls {f:5.1f}%  cost {c:.2f}', flush=True)
    best = min([l for l in lines if l[0] != 'base'], key=lambda l: (l[1], l[2]))
    W = np.array(H[int(best[0][2:]) - 1]['W']); P['W'] = W.tolist(); P['selected'] = best[0]
    json.dump(P, open(path, 'w'))
    txt = f'selected {best[0]} (validation {NVAL} eps: ' + ', '.join(f'{n} falls {f:.1f}%' for n, f, c in lines) + ')'
    open(path.replace('.json', '_SELECTION.txt'), 'w').write(txt + '\n'); print(txt)
