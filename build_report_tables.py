"""Generate LaTeX tables from the actual computed CSVs."""
import csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(name):
    with (ROOT/'results'/f'{name}.csv').open() as f:return list(csv.DictReader(f))
def tab(caption,head,rows,fmt):
    lines=[r'\begin{table}[H]\centering',r'\caption{'+caption+'}',
           r'\begin{tabular}{'+fmt+r'}\toprule',head+r'\\\midrule']
    lines += [' & '.join(r)+r'\\' for r in rows]
    return '\n'.join(lines+[r'\bottomrule\end{tabular}\end{table}'])+'\n'
s=read('space_convergence');t=read('time_convergence')
txt=tab('Manufactured-solution spatial refinement.',r'$N$ & $\Delta t$ (s) & Scaled error & Order',
        [[r['N'],f"{float(r['dt']):.3e}",f"{float(r['relative_L2']):.4e}",f"{float(r['order']):.3f}" if r['order'] else '--'] for r in s],'rrrr')
txt+=tab('Fixed-grid RK4 temporal refinement.',r'$\Delta t$ (s) & Steps & State error & Order',
         [[f"{float(r['dt']):.4e}",r['steps'],f"{float(r['state_error']):.4e}",f"{float(r['order']):.3f}" if r['order'] else '--'] for r in t],'rrrr')
(ROOT/'report'/'verification_tables.tex').write_text(txt)
rows=read('grid_selection')
(ROOT/'report'/'resolution_table.tex').write_text(tab('Spatial resolution in the reinforced case.',r'$N$ & $f_1$ (Hz) & $f_8$ (Hz) & Mode-8 patch shift (\%)',
    [[r['N'],f"{float(r['f1']):.5f}",f"{float(r['f8']):.5f}",f"{float(r['shift8']):.6f}"] for r in rows],'rrrr'))
rows=read('transient_frequencies')
(ROOT/'report'/'transient_table.tex').write_text(tab('Frequencies extracted from the marched reinforced transient.',r'Mode & Algebraic (Hz) & Transient (Hz) & Relative difference',
    [[r['mode'],f"{float(r['eigenfrequency']):.5f}",f"{float(r['transient_frequency']):.5f}",f"{float(r['relative_difference']):.2e}"] for r in rows],'rrrr'))
