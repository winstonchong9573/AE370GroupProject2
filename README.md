# AE 370 Group Project 2

Finite-difference method of lines and hand-written classical RK4 for pinned,
tensioned strings with uniform or localized bending stiffness. This project uses
only the two PDFs in this directory and the original `370groupproject.ipynb`.

**Report:** [compiled PDF](report/main.pdf) and [LaTeX source](report/main.tex).
**Before submission:** replace the report's team-information notice with actual
member names, technical roles, and contribution percentages totaling 100%.
The report includes the required AI acknowledgment.

## Reproduce

Use Python 3.11 or newer:

```powershell
python -m pip install -r requirements.txt
python run_studies.py
python build_report_tables.py
python -m unittest discover -s tests -v
cd report
tectonic main.tex
```

Alternatively open the executed notebook and run all cells from this directory.
The numerical studies take approximately a minute, depending on hardware.
Tectonic is needed only to compile the report; an ordinary LaTeX distribution
with `pdflatex` can also compile it (run twice for cross-references).

## Organization

- `string_model.py`: spatial operator, RK4, stability bound, initial data, modal diagnostics.
- `run_studies.py`: manufactured and exact verification, parameter sweeps, grid checks,
  transient frequency extraction, time-step refinement, energy check, figures.
- `results/`: generated CSV tables and JSON summary; no hand-entered simulation data.
- `report/`: report source, generated tables, figures, and compiled PDF.
- `tests/`: independent checks of operator, boundary conditions, stability, and modes.
- `build_notebook.py`: reconstructs the notebook's source cells; execution is separate.

The original ideal-string notebook is preserved in Git commit `2f523d8`.
The completed notebook retains its parameter choices, fret law, triangular pluck,
ideal-string simulation, and RK4 approach, using a shared solver implementation.

## Main assumptions and checks

The PDE is `mu*u_tt = T*u_xx - (B(x)*u_xx)_xx`, with zero displacement and
zero bending moment at each end. A smooth Gaussian stiffness variation extends
the exact uniform-string benchmark to a problem requiring numerical computation.
The rounded bending pluck uses 16 sine coefficients of the original triangle.
Constant tension and density isolate stiffness effects; coefficients are assumed
study inputs, not measured material data.

Observed convergence orders: 2.003 in space and 3.998 in time. At N=160 the
checked reinforced frequencies differ from N=640 by less than 0.098% through
mode 8. Low-mode time histories change by about 1.4e-6 relatively when halving
the time step. See the report for definitions, limitations, and interpretation.
