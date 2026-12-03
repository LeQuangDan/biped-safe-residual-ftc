"""LaTeX table for the fault study on Dan's robot (results_sd.json -> ../paper/tables_sd.tex)."""
import json, math
import build_model as BM
R = json.load(open(BM.RESULTS))
M = [('PD', 'PD'), ('TDC', 'TDC'), ('TDE-NFTSM, K1=10', 'NFTSM-10'), ('TDE-NFTSM, K1=40', 'NFTSM-40'),
     ('TDEC, K1=10', 'TDEC'), ('Proposed, K1=10', 'Proposed')]
S = ['Nominal', 'S1', 'S2', 'S3', 'S4a', 'S4b', 'S5', 'Mixed']
f = lambda x: '--' if (x is None or (isinstance(x, float) and math.isnan(x))) else f'{x:.2f}'
L = [r'\begin{table*}[t]', r'\centering',
     r'\caption{Fall rate (\%) and median post-fault RMS joint error (deg, over episodes that did not fall). S1: knee $\rho=0.25$; S2: hip roll $\rho=0.2$; S3: hip pitch $\rho=0.4$, $\phi=\pm0.1$; S4a: knee $\rho=0.15$; S4b: ankle pitch bias $\phi=\pm0.3$; S5: intermittent knee $\rho=0.25$; Mixed: random joint and fault type. Faults at $t=3$~s, 10~s episodes, commanded speed 0.15--0.3~m/s, payload 0--4~kg; 24 episodes per scenario (48 for Mixed), identical across methods.}',
     r'\label{tab:main}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l' + 'rr' * len(M) + '}', r'\toprule',
     ' & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{n}}}' for _, n in M) + r' \\',
     'Scenario & ' + ' & '.join(['fall & RMS'] * len(M)) + r' \\', r'\midrule']
for s in S:
    row = [s]
    for k, _ in M:
        r = R[s][k]; row += [f"{r['fall']:.0f}", f(r['rms_post'])]
    L.append(' & '.join(row) + r' \\')
L += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}', '']
MX = R['Mixed']
MM = M + [('Proposed, no filter', 'Proposed, no filter'), ('Proposed, fixed kappa=8', r'Proposed, fixed $\kappa$=8')]
pct = lambda x: '--' if math.isnan(x) else f'{x:.1f}'
L += [r'\begin{table}[t]', r'\centering',
      r'\caption{Mixed set (48 episodes): fall rate (\%), median post-fault RMS and peak joint error (deg), torque variation TV (s$^{-1}$), filter activity and saturation (\%), and median distance walked in 10~s (m).}',
      r'\label{tab:mixed}', r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{lrrrrrrr}', r'\toprule',
      r'Method & fall & RMS & peak & TV & filt & sat & dist \\', r'\midrule']
for k, n in MM:
    r = MX[k]; isrl = k.startswith('Proposed') or k.startswith('TDEC')
    L.append(' & '.join([n, f"{r['fall']:.0f}", f(r['rms_post']), f(r['peak']),
                         '--' if math.isnan(r['tv']) else f"{r['tv']:.1f}",
                         pct(r['filt']) if isrl else '--', pct(r['sat']), f"{r['dist']:.2f}"]) + r' \\')
L += [r'\bottomrule', r'\end{tabular}}', r'\end{table}', '']
A = R['S6']; B = R['S3']['TDE-NFTSM, K1=10']
L += [r'\begin{table}[t]', r'\centering',
      r'\caption{Random residual of full authority $\bar u$ in place of the policy (S3 conditions, 24 episodes).}',
      r'\label{tab:adv}', r'\begin{tabular}{lrrrr}', r'\toprule', r'Residual & fall (\%) & RMS & peak & TV \\', r'\midrule']
for n, r in [('None (TDE-NFTSM)', B), ('Random residual, filtered', A['Random residual, filtered']),
             ('Random residual, unfiltered', A['Random residual, unfiltered'])]:
    L.append(' & '.join([n, f"{r['fall']:.0f}", f(r['rms_post']), f(r['peak']), '--' if math.isnan(r['tv']) else f"{r['tv']:.1f}"]) + r' \\')
L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('../paper/tables.tex', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
