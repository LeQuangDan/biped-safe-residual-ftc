"""Figures for the paper, from Dan's robot (standup_v5) fault study."""
import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_sd

import build_model as BM
POL = json.load(open(BM.POLICY)); W5 = np.array(POL['W']); W = np.vstack([W5, W5])
KAP = ('adaptive', 2.0, 8.0)
C = {'Proposed': '#257de0', 'N10': '#f47230', 'N40': '#00b894', 'TDEC': '#f2a600', 'PD': '#ee7fac', 'TDC': '#8a6fd1'}
LS = {'Proposed': '-', 'N10': '--', 'N40': '-.', 'TDEC': ':', 'PD': (0, (3, 1, 1, 1)), 'TDC': ':'}
LAB = {'Proposed': 'Proposed ($K_1$=10)', 'N10': 'TDE-NFTSM ($K_1$=10)', 'N40': 'TDE-NFTSM ($K_1$=40)',
       'TDEC': 'TDEC ($K_1$=10)', 'PD': 'PD', 'TDC': 'TDC'}
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5, 'lines.linewidth': 1.1})
OUT = '../figures/sd_'
RES = json.load(open(BM.RESULTS))
KNEE = 3


def fig_time_response(seed=8, rho=0.25, payload=2.0):
    f = dict(joint=KNEE, kind='loe', rho=rho, phi=0.0, t=3.0)
    runs = {'N10': ('NFTSM', dict(K1=10.0)), 'N40': ('NFTSM', dict(K1=40.0)), 'PD': ('PD', {}),
            'Proposed': ('RL', dict(K1=10.0, W=W, kappa=KAP))}
    outs = {k: run_sd.run(m, fault=f, payload=payload, cmd=0.2, seed=seed, T=10.0, log=True, **kw) for k, (m, kw) in runs.items()}
    fig, ax = plt.subplots(3, 1, figsize=(3.5, 4.4), sharex=True)
    for k, o in outs.items():
        L = o['log']
        ax[0].plot(L['te'], np.degrees(L['e'][:, KNEE]), color=C[k], ls=LS[k], lw=0.7, label=LAB[k])
        ax[1].plot(L['t'], L['z'], color=C[k], ls=LS[k], lw=1.0)
        if o['fell']:
            ax[1].plot(L['t'][-1], L['z'][-1], 'x', color=C[k], ms=5)
    L = outs['Proposed']['log']
    ax[2].plot(L['t'], L['ur'][:, KNEE], color=C['Proposed'], lw=0.8, label='filtered residual $u_s$ (knee)')
    for a in ax:
        a.axvline(3.0, color='#9c9c9c', lw=0.6)
    ax[0].set_ylabel('knee error (deg)'); ax[1].set_ylabel('base height (m)'); ax[2].set_ylabel('$u_s$ (N m)')
    ax[2].set_xlabel('time (s)'); ax[0].set_ylim(-30, 30)
    ax[0].text(3.1, -27, 'fault', fontsize=7, color='#6b6b6b')
    ax[2].legend(loc='upper left', fontsize=6.5)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6.5, ncol=2, loc='upper center', bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT + 'time_response.pdf'); plt.close(fig)
    return {k: (o['fell'], o['t_fall'], o['x_final']) for k, o in outs.items()}


def fig_falls():
    scen = ['Nominal', 'S1', 'S2', 'S3', 'S4a', 'S4b', 'S5', 'Mixed']
    meth = [('PD', 'PD'), ('N10', 'TDE-NFTSM, K1=10'), ('N40', 'TDE-NFTSM, K1=40'), ('TDEC', 'TDEC, K1=10'),
            ('Proposed', 'Proposed, K1=10')]
    fig, ax = plt.subplots(figsize=(7.16, 2.1))
    x = np.arange(len(scen)); w = 0.16
    for i, (k, mn) in enumerate(meth):
        v = [RES[s][mn]['fall'] for s in scen]
        ax.bar(x + (i - 2) * w, v, w * 0.92, color=C[k], label=LAB[k])
    ax.set_xticks(x); ax.set_xticklabels(scen); ax.set_ylabel('falls (%)'); ax.set_ylim(0, 105)
    ax.grid(axis='x', visible=False)
    ax.legend(ncol=5, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, 1.2))
    fig.tight_layout(); fig.savefig(OUT + 'falls.pdf'); plt.close(fig)


def fig_pareto():
    P = RES['Pareto']; M = RES['Mixed']
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.2))
    ks = [5, 10, 20, 40, 80, 160]
    fall = [P[f'NFTSM K1={k}']['fall'] for k in ks]; rms = [P[f'NFTSM K1={k}']['rms_post'] for k in ks]
    ax[0].plot(ks, fall, 'o--', color=C['N10'], ms=3, label='TDE-NFTSM')
    ax[0].axhline(M['Proposed, K1=10']['fall'], color=C['Proposed'], lw=1.5, label='Proposed ($K_1$=10)')
    ax[0].axhline(M['PD']['fall'], color=C['PD'], lw=1.0, ls=LS['PD'], label='PD')
    ax[1].plot(ks, rms, 'o--', color=C['N10'], ms=3)
    ax[1].axhline(M['Proposed, K1=10']['rms_post'], color=C['Proposed'], lw=1.5)
    ax[1].axhline(M['PD']['rms_post'], color=C['PD'], lw=1.0, ls=LS['PD'])
    for a in ax:
        a.set_xscale('log', base=2); a.set_xticks(ks); a.set_xticklabels([str(k) for k in ks], fontsize=6.5)
        a.set_xlabel('$K_1$ (TDE-NFTSM)'); a.minorticks_off()
    ax[0].set_ylabel('falls (%)'); ax[1].set_ylabel('RMS error, walkers (deg)'); ax[0].set_ylim(0, 30)
    ax[0].legend(fontsize=6, loc='lower left')
    fig.tight_layout(); fig.savefig(OUT + 'pareto.pdf'); plt.close(fig)


def fig_adversarial(joint=2, seed=3):
    f = dict(joint=joint, kind='both', rho=0.4, phi=0.1, t=3.0)
    runs = {'base': ('NFTSM', dict(K1=10.0)),
            'filt': ('RL', dict(K1=10.0, W=W, adversarial=True, kappa=KAP)),
            'nofilt': ('RL', dict(K1=10.0, W=W, adversarial=True, filt=False))}
    style = {'base': (C['N10'], '--', 'TDE-NFTSM, no residual'), 'filt': (C['Proposed'], '-', 'random residual, filtered'),
             'nofilt': ('#6b6b6b', ':', 'random residual, unfiltered')}
    fig, ax = plt.subplots(figsize=(3.5, 1.9)); res = {}
    for k, (m, kw) in runs.items():
        o = run_sd.run(m, fault=f, payload=2.0, cmd=0.2, seed=seed, T=10.0, log=True, **kw); L = o['log']
        c, ls, lab = style[k]
        mx = np.degrees(np.abs(L['e']).max(1)); n = 25          # 50 ms running max for legibility
        mx = np.array([mx[max(0, i - n):i + 1].max() for i in range(0, len(mx), 5)])
        ax.plot(L['te'][::5][:len(mx)], mx, color=c, ls=ls, lw=0.9, label=lab + (' (falls)' if o['fell'] else ''))
        res[k] = (o['fell'], o['t_fall'])
    ax.axvline(3.0, color='#9c9c9c', lw=0.6); ax.set_ylim(0, 45)
    ax.set_xlabel('time (s)'); ax.set_ylabel('max joint error (deg)'); ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(OUT + 'adversarial.pdf'); plt.close(fig)
    return res


if __name__ == '__main__':
    fig_falls(); fig_pareto()
    print('time', fig_time_response())
    print('adv', fig_adversarial())
