# Resolution transfer for a Fourier Neural Operator on Allen–Cahn
**This experiment was conducted for STATS 295, taught by Professor Wenzhuo Zhou in Fall 2026, UC Irvine.**

Does evaluating a Fourier Neural Operator (FNO) on a finer grid improve accuracy over Fourier-interpolating its coarse prediction? This benchmark learns the map from a periodic initial condition to the solution at time 2 for

`u_t = 0.0005 u_xx + u - u^3`, on the unit interval.

## Run the benchmark

Use Python 3.11 and install the pinned dependencies in a virtual environment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py
python extensions.py
python benchmark_2d.py
```

Run these commands from the repository root. The follow-up experiments read the default 1D run's outputs. The scripts generate data from fixed seeds. Accuracy can vary across platforms, and timings depend on the hardware and software environment. Generated benchmark outputs are written to the ignored `results/` directory. The LaTeX report is in `overleaf/` with the figures needed to compile it.

The script runs on CPU with two PyTorch threads. Use `--output PATH` to choose an output directory. A quick pipeline check is available with `--train 16 --validation 8 --test 8 --epochs 2 --seeds 1 --output smoke`. This configuration is sized for debugging.

## Experimental design

- **Data.** Sample smooth real Fourier series with random constant terms and eight harmonics. The coefficient distribution and dataset seed are fixed. Split the 704 draws into 512 training, 64 validation, and 128 test cases by initial condition. Keep the test cases fixed across methods and training seeds.
- **Reference solutions.** Solve the PDE on 512 points using a Fourier pseudospectral discretization and fourth-order Runge–Kutta with 2,500 steps. Subsample the reference onto each aligned evaluation grid. Check eight held-out cases against a 512-point run with half the time step and a 1,024-point run with one quarter of the original time step.
- **Learned models.** Train a three-layer FNO with 24 channels and 12 retained Fourier bins and a circular CNN with six dilated layers and 36 channels. Both receive the same 64-point input and target fields, optimize squared relative L2 loss, and select the epoch with the lowest validation relative L2 error. Train each model with three initialization and shuffling seeds.
- **Classical baseline.** Run centered second-order finite differences and fourth-order Runge–Kutta at 64 and 256 points. The step count is chosen per grid to keep the explicit scheme stable.
- **Resolution transfer.** Feed the FNO the 256-point samples of the held-out initial conditions without retraining. Compare against periodic Fourier interpolation of the FNO's 64-point output. Each comparison uses the same initial-condition draw and the same 256-point reference. The initial conditions are band-limited below the coarse grid's Nyquist frequency.
- **Metrics.** Compute relative L2 error per test field and average over cases and training seeds. Report the sample standard deviation across seed means separately. The paired bootstrap resamples test cases after averaging their paired errors across the three trained FNOs. Its interval reflects test-case sampling for those models. Measure warmed, single-query CPU latency from in-memory inputs and record data generation and training times separately. The finite-difference timings describe this implementation and choice of time step.

## Outputs

- `results/metrics.json` records the configuration, reference convergence, per-seed training metadata, errors, latencies, and paired comparison.
- `results/comparison.png` shows the median-error case and the 256-point error distributions for the first seed.
- `results/test_predictions.npz` contains the held-out input coefficients, reference fields, and predictions. Model outputs are indexed by seed, test case, and spatial point.

## References

- Li et al. (2021), [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895). See Sections 4 and 5 for the Fourier layer and resolution-transfer experiments.

## Follow-up experiments

After the main run, use `python3 extensions.py` from this directory. The follow-up reads the original run's configuration and held-out predictions. It repeats training on the original split for FNOs with 4, 8, 12, and 24 Fourier bins (including the constant mode), using the same width, depth, training budget, and three seeds. More bins also increase the number of trainable weights, so this comparison changes spectral bandwidth and model capacity together.

For a paired distribution shift, multiply the sine and cosine coefficients of harmonics 3 through 8 by three for each held-out draw. Keep the constant term and first two harmonics fixed. Regenerate the corresponding spectral reference solutions and check refinement on eight shifted cases. Test the original CNN at 64 points, finite differences at both resolutions, and each FNO at 256 points both directly and by Fourier interpolation from 64 points. The shifted inputs still contain only frequencies that the coarse input grid can resolve.

The follow-up saves `results/extensions.json` with case-level errors and `results/extensions.png` with the mode ablation and an example of the input shift. Figure error bars show the standard deviation across the three training-seed means.

## Two-dimensional experiment

Run `python3 benchmark_2d.py` from this directory. It learns the time-one map of the same Allen–Cahn equation on the periodic unit square. The generator samples random real Fourier surfaces with per-axis input harmonics through four. The experiment uses 192 training, 32 validation, and 64 test fields with a 96 × 96 spectral reference and a refinement check on four held-out fields. The FNO uses 2D Fourier layers. Its direct 48 × 48 predictions are compared with separable Fourier interpolation of its 24 × 24 predictions. A circular 2D CNN and a five-point finite-difference solver provide baselines. The results, case predictions, and figure are written to `results/2d/`.
