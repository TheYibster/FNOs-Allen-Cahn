# Experiment log

## November 27, 2026

- Chose periodic 1D Allen–Cahn with diffusion 0.0005 and final time 2. The comparison uses a coarse 64-point grid and a fine 256-point grid.
- Implemented the Fourier pseudospectral reference solver, centered finite-difference solver, FNO, and periodic dilated CNN in `benchmark.py`.
- Set the data seed to 2026 and the model seeds to 1, 2, and 3. Both models use the same fixed training and validation sets. All methods use the same held-out initial conditions.
- Checked both numerical solvers against the analytic solution for five spatially constant initial conditions. Checked that the FNO accepts both grid sizes with one set of weights.
- Launched the full run with `MPLCONFIGDIR=/tmp/fno-mpl python3 benchmark.py`. The environment variable selects a writable Matplotlib cache.
- Completed all six training runs. Reference generation took 55.1 s, FNO training took 6.1–7.2 s per seed, and CNN training took 19.4–23.1 s per seed. The reference refinements changed the eight checked solutions by at most 2.0e-15 in relative L2.
- Recomputed all six mean errors from the archived prediction arrays and verified that they match the JSON summary. Inspected the saved comparison figure.

| Method | Grid points | Mean relative L2 error | Median single-query CPU time |
| --- | ---: | ---: | ---: |
| FNO | 64 | 1.7070% | 0.357 ms |
| Circular CNN | 64 | 1.2980% | 0.539 ms |
| Finite difference | 64 | 0.4903% | 5.392 ms |
| Direct FNO | 256 | 1.7073% | 0.417 ms |
| FNO with Fourier-interpolated output | 64 → 256 | 1.7069% | 0.379 ms |
| Finite difference | 256 | 0.0296% | 8.993 ms |

Direct fine-grid FNO evaluation had essentially the same error as interpolating the coarse prediction. The paired mean difference (interpolation minus direct) was −0.00042 percentage points, with a 95% test-case bootstrap interval of [−0.00130, +0.00029] percentage points across the fixed trained models. All input harmonics are already represented on the 64-point grid. This experiment tests transfer for smooth periodic inputs at a single diffusion coefficient and final time.

Finite differences had the lowest error at both resolutions. The FNO had lower single-query latency than the finite-difference implementation, with separate costs for reference data generation and training.

## Follow-up for the six-page report

- Added a mode ablation with 4, 8, 12, and 24 retained bins, including the constant mode. The FNOs share the original training split, 24-channel width, three Fourier layers, and 45-epoch budget. Increasing bins adds trainable parameters.
- Added a paired test shift that triples harmonic amplitudes 3–8 while retaining the constant and lowest two harmonics. Training and validation data remain drawn from the original distribution. Both input sets have the same band limit.
- Refactored the coefficient sampler into one shared function and verified that it reproduces the archived test coefficients exactly.
- Launched the follow-up with `MPLCONFIGDIR=/tmp/fno-mpl PYTHONDONTWRITEBYTECODE=1 python3 extensions.py`.

### Suggested six-page report structure

| Page | Material |
| --- | --- |
| 1 | Motivate repeated PDE solves, introduce Li et al.'s resolution-transfer experiment, and state the three questions about interpolation, retained modes, and input shift. |
| 2 | Present the Allen–Cahn equation, Fourier-series input distribution, rougher paired inputs, and spectral reference refinement. |
| 3 | Describe the FNO Fourier layer, circular CNN, and centered finite differences. Explain sampling, validation, relative error, timing, and seed variability. |
| 4 | Present the original error and latency table and the held-out solution comparison. Interpret the paired fine-grid comparison. |
| 5 | Present mode count versus error and the results on rougher inputs. Compare the sensitivity of learned and classical solvers. |
| 6 | Discuss the accuracy and runtime trade-off, model capacity, and the scope of the conclusions. Include references. |

The follow-up completed all 15 training runs and reproduced the archived 12-bin FNO and CNN predictions. The shifted reference refinement changed the checked solutions by at most 1.38e-13. The 24-bin FNO reduced original-distribution error to 1.46% and shifted error to 3.56%, compared with 6.51% and 15.93% for four bins. All four shifted direct-versus-interpolated differences were under 0.02 percentage points.

The Overleaf source is in `overleaf/`. The upload archive is `fno-allen-cahn-overleaf.zip` and the compiled preview is `fno-allen-cahn-report.pdf`. Compiled the source using pdfLaTeX through latexmk, verified the six-page count including references, and inspected the rendered pages.

## Two-dimensional Allen–Cahn

- Kept the periodic geometry and diffusion coefficient, extended the Laplacian to the unit square, and shortened the prediction horizon to time one.
- Used a fixed data seed of 2002 and three model seeds. Compared a 2D FNO and circular 2D CNN trained on 24 × 24 fields, and finite differences at 24 × 24 and 48 × 48. The fine FNO evaluation reuses the coarse model weights.
- Launched `MPLCONFIGDIR=/tmp/fno-mpl PYTHONDONTWRITEBYTECODE=1 python3 benchmark_2d.py`.
- Verified the constant-field analytic solution for both 2D solvers, grid alignment, and FNO output sizes. The four reference refinement checks changed the solutions by at most 2.38e-10 in relative L2. Recomputed all reported mean errors from the archived prediction fields.
- On the fine grid, direct FNO reached 6.805% mean error, interpolated FNO 6.812%, and finite differences 0.221%. The paired direct gain was 0.0071 percentage points with a 95% test-case bootstrap interval of [0.0057, 0.0088] for the three fixed trained models.
- Updated the Overleaf sources, archive, and PDF. Verified that the updated report, including the 2D figure and table, compiles to six pages.

Expanded the report to seven pages after the page limit was relaxed. The final page discusses grid transfer, model and input changes, the accuracy–runtime trade-off, and the limitations of comparisons across dimensions. Verified the compiled page count, inspected the discussion page, and checked the updated Overleaf archive.

Added references for Allen–Cahn, related neural-operator experiments, Fourier pseudospectral differentiation, finite differences and Runge–Kutta, and exponential time differencing as an alternative. Recompiled and checked the seven-page report and Overleaf archive.

Placed the standalone grid-sampling figure beside the explanatory paragraph on page 2 using non-floating minipages. Condensed the data description to make room and verified that the updated PDF and source archive compile to seven pages.

Added Appendix A to the open LaTeX source. Its two-panel cumulative error plot and percentile table use saved fine-grid test predictions, averaging learned-model errors over seeds within each case. The reference refinement table uses the recorded convergence metrics. The desktop editor compiled the updated source successfully.
