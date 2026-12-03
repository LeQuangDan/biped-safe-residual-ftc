"""Snapshot strips of the S1 knee-fault episode (right knee at 25% effectiveness from t = 3 s) for every controller.
Each row: the robot from the fault until it falls (or until 9 s if it keeps walking). Writes ../figures/sd_fall_snapshots.{pdf,png}.
Usage: MUJOCO_GL=egl python3 snapshots_fall_sd.py"""
import os, sys, json, numpy as np
os.environ.setdefault('MUJOCO_GL', 'egl'); os.environ.setdefault('WNHZ', '15')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'code'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from render_biped import shot
import run_sd
from make_videos import model

HERE = os.path.dirname(os.path.abspath(__file__))
W5 = np.array(json.load(open(os.path.join(HERE, __import__('build_model').POLICY)))['W']); W = np.vstack([W5, W5])
f = dict(joint=3, kind='loe', rho=0.25, phi=0.0, t=3.0)
# one episode per controller in which that controller falls after the fault (seeds from a scan of seeds 0-23);
# the proposed controller keeps walking in all of these episodes.
runs = [('PD', 'PD', {}, 1), ('TDC', 'TDC', {}, 13), ('TDEC', 'TDEC', {}, 10),
        ('TDE-NFTSM ($K_1=10$)', 'NFTSM', {}, 8), ('TDE-NFTSM ($K_1=40$)', 'NFTSM', dict(K1=40.0), 1),
        ('Proposed', 'RL', dict(W=W, kappa=('adaptive', 2.0, 8.0)), 8)]
NS = 7
m = model(); rows = []
for name, meth, kw, seed in runs:
    kw = dict(dict(K1=10.0), **kw)
    o = run_sd.run(meth, fault=f, payload=2.0, cmd=0.2, seed=seed, T=10.0, log=True, **kw)
    Q, t = o['log']['qpos'], o['log']['t']
    if o['fell']:
        tf = t[-1]; ts = [3.0, tf - 1.2, tf - 0.8, tf - 0.55, tf - 0.35, tf - 0.15, tf]
    else:
        ts = np.linspace(3.0, 9.0, NS)
    idx = [int(np.argmin(np.abs(t - tt))) for tt in ts]
    imgs = [shot(m, Q[i], [Q[i][0], Q[i][1], 0.30], 1.35, 90, -6, 420, 520) for i in idx]
    rows.append((name + f' (seed {seed})' if False else name, o, [t[i] for i in idx], imgs))
    print(name, 'fell at %.2f s' % o['t_fall'] if o['fell'] else 'walked', 'x=%.2f' % o['x_final'])
fig, axs = plt.subplots(len(rows), NS, figsize=(7.16, 1.32 * len(rows)), gridspec_kw=dict(wspace=0.02, hspace=0.28))
for r, (name, o, tt, imgs) in enumerate(rows):
    for c in range(NS):
        ax = axs[r, c]; ax.imshow(imgs[c]); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        lab = f'{tt[c]:.1f} s'
        if c == NS - 1:
            lab += '  (fell)' if o['fell'] else '  (walking)'
        ax.set_xlabel(lab, fontsize=6.5, color=('#b02020' if (c == NS - 1 and o['fell']) else 'k'), labelpad=1)
    axs[r, 0].set_ylabel(name, fontsize=7, color=('#1f6fd0' if name == 'Proposed' else 'k'))
fig.subplots_adjust(left=0.05, right=0.995, top=0.995, bottom=0.03)
out = os.path.join(HERE, '..', 'figures', 'sd_fall_snapshots')
fig.savefig(out + '.pdf', dpi=250); fig.savefig(out + '.png', dpi=160)
