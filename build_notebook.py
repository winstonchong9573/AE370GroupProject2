"""Build a structured notebook around the shared solver and study scripts."""
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parent
nb=nbf.v4.new_notebook()
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
nb.cells=[
md(r'''# AE 370 Group Project 2: stiff and locally reinforced strings

This completes the original ideal-string notebook with the pinned bending model,
spatially varying stiffness, verification studies, and reproducible results.
The original notebook is preserved in the initial Git commit `2f523d8`.
The unnumbered group project is not used.

The report source is `report/main.tex` and its compiled output is `report/main.pdf`.
**Before submission:** supply the actual group names, roles, and contribution percentages.
AI assistance is described in the report's acknowledgments.

## Questions and model
How do bending stiffness, mode number, effective length, and reinforcement location
change the first eight vibration frequencies? The uniform case has an exact solution;
the localized extension supplies the main numerical investigation.

$$\mu u_{tt}=Tu_{xx}-(B(x)u_{xx})_{xx},\qquad
u(0,t)=u(L,t)=0,\quad Bu_{xx}(0,t)=Bu_{xx}(L,t)=0.$$

The string is linear, pinned, undamped, and has constant tension and mass density.
All numerical parameters are illustrative assumed inputs, not measured guitar data.
The operator is $K=-TD+D\,\mathrm{diag}(B)D$. Classical RK4 advances $(u,v)$.
No outside time integrator is used. See the report for the full derivation.'''),
code('''from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display, Image
from string_model import StringModel, pluck, rounded_pluck, integrate, exact_frequencies
from run_studies import verification, studies, transient
T = 70.0
mu = 0.0005
L0 = 0.65
h = 0.005
c = np.sqrt(T/mu)
def fret_l(L0, fret):
    return L0 * 2**(-fret/12)
print(f"Wave speed = {c:.6f} m/s")
for fret in [0, 1, 3, 5, 7, 12]:
    print(f"Fret {fret}: L = {fret_l(L0, fret):.6f} m")'''),
md('''## Initial conditions inherited from the original notebook
The original triangular pluck is retained as `pluck`. Its sharp corner has infinite
bending energy in the continuum model, so `rounded_pluck` uses the first 16 sine
terms of the same triangle for bending transients. Initial velocity is zero.'''),
code('''m = StringModel(N=160, alpha=7, center=0.35)
plt.figure(figsize=(7, 3))
plt.plot(m.x[1:-1], 1000*pluck(m), label="Original triangle")
plt.plot(m.x[1:-1], 1000*rounded_pluck(m), "--", label="Rounded, 16 sine terms")
plt.xlabel("Position (m)"); plt.ylabel("Displacement (mm)")
plt.legend(); plt.grid(alpha=0.25); plt.show()
print(f"Bending-aware RK4 step = {m.stable_dt():.8g} s")'''),
md('''## Ideal-string time simulation
This retains the original ideal-string calculation using the reusable solver.
Only a sensor trace is stored, avoiding the original large space-time array.'''),
code('''ideal = StringModel(N=100, L=fret_l(L0, 5), B0=0)
ui = pluck(ideal)
t, sensor, final = integrate(ideal, ui, np.zeros_like(ui), 0.04,
    observe=lambda y: y[0][round(0.37*ideal.N)-1])
plt.figure(figsize=(7, 3)); plt.plot(t, sensor*1000)
plt.xlabel("Time (s)"); plt.ylabel("Sensor displacement (mm)")
plt.xlim(0, 0.012); plt.grid(alpha=0.25); plt.show()
print("Ideal frequencies (Hz):", exact_frequencies(ideal))'''),
md(r'''## Independent verification
The spatial test uses an independently manufactured solution of the **variable**
stiffness PDE, including $B'$ and $B''$ in its forcing. The time test compares with
an exact semi-discrete solution to isolate RK4 error. Expected orders are 2 and 4.
The script asserts the measured asymptotic orders.'''),
code('''space_results, time_results = verification()
for row in space_results: print(row)
for row in time_results: print(row)
display(Image(filename="report/figures/convergence.png"))'''),
md('''## Uniform and localized stiffness studies
Uniform models use the same numerical grid for both numerator and denominator
of each frequency-shift ratio. Exact frequencies are also saved for independent
validation. The localized study varies patch strength and location. Grid selection
checks the principal reinforced case at N=80, 160, 320, and 640.'''),
code('''uniform_results, localized_results, grid_results = studies()
display(Image(filename="report/figures/uniform_stiffness.png"))
display(Image(filename="report/figures/localized_stiffness.png"))
for row in grid_results: print(row)'''),
md('''## Reinforced-string transient, spectrum, and energy
The time integrator advances the full spatial system. A change of basis separates
the first eight oscillations: for orthonormal eigenvectors satisfying
`K @ q_n = mu * omega_n**2 * q_n`, the coefficient is `a_n = q_n.T @ u`
and satisfies `a_n'' = -omega_n**2 * a_n`. Straight-line interpolation between
successive samples estimates the times of upward zero crossings; the reciprocal
of their mean time separation estimates the frequency.
The direct FFT of equally spaced sensor samples, after removing their mean,
is a visualization: its approximately
12.5 Hz bin spacing cannot resolve the small low-mode shifts.
The algebraic modal calculation is a diagnostic, not a library time integrator.'''),
code('''transient_results = transient()
print(transient_results)
display(Image(filename="report/figures/transient.png"))
display(Image(filename="report/figures/spectrum.png"))'''),
md('''## Interpretation and limitations
Bending causes progressively larger frequency increases at high modes and shorter
lengths. A center patch shifts mode 1 more strongly than a patch at 0.2L, while
mode 2 exhibits the opposite preference because its curvature vanishes at the
center. The report quantifies these effects and the resolution checks.

The model omits reinforcement mass, damping, fret compliance, longitudinal motion,
and nonlinear stretching. The studies isolate stiffness effects and do not validate
real instrument tuning or aerospace hardware. Team contribution information remains
required before submission. Every report result can be regenerated with
`python run_studies.py`; tables with `python build_report_tables.py`.''')]
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
             'language_info':{'name':'python'}}
nbf.write(nb,ROOT/'370groupproject.ipynb')
