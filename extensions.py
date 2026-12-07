"""Measure mode sensitivity and generalization to rougher initial conditions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample
import torch

from benchmark import (
    COARSE, FINE, REFERENCE, fd_steps, initial_conditions, make_models,
    predict, reference, relative_error, sample_coefficients, solve, tensor, train,
)


def main():
    output = Path("results")
    base = json.loads((output / "metrics.json").read_text())
    config = base["config"]
    torch.set_num_threads(2)
    split = config["train"] + config["validation"]
    coefficients = sample_coefficients(split + config["test"])
    # Keep the first two harmonics fixed and amplify harmonics 3 through 8.
    rough = coefficients[split:].copy()
    rough[:, 3:9] *= 3
    rough[:, 11:17] *= 3
    fields = initial_conditions(np.concatenate([coefficients[:split], rough]), REFERENCE)
    targets = reference(fields, config["reference_steps"])
    coarse_x = tensor(fields[:, ::REFERENCE // COARSE].copy())
    coarse_y = tensor(targets[:, ::REFERENCE // COARSE].copy())
    rough_fine_x = fields[split:, ::REFERENCE // FINE].copy()
    rough_fine_y = targets[split:, ::REFERENCE // FINE].copy()
    refined = reference(initial_conditions(rough[:8], 2 * REFERENCE),
                        4 * config["reference_steps"])[:, ::2]
    refinement_error = float(relative_error(targets[split:split + 8], refined).max())
    print(f"Rough-set reference refinement: {refinement_error:.3g}", flush=True)

    with np.load(output / "test_predictions.npz") as archive:
        smooth_x = initial_conditions(archive["coefficients"], FINE)
        smooth_y = archive["reference_256"]
        baseline = {key: archive[key] for key in ("FNO 256", "CNN 64")}
        smooth_coarse_y = archive["reference_64"]

    training = slice(0, config["train"])
    validation = slice(config["train"], split)
    records = []
    for modes in (4, 8, 12, 24):
        for index, seed in enumerate(config["seeds"]):
            torch.manual_seed(seed)
            models = make_models(modes)
            for name, model in models.items():
                if name == "CNN" and modes != 12:
                    continue
                epoch, validation_error = train(
                    model, coarse_x[training], coarse_y[training],
                    coarse_x[validation], coarse_y[validation], config["epochs"], seed,
                )
                if name == "FNO":
                    smooth = predict(model, tensor(smooth_x))
                    rough_direct = predict(model, tensor(rough_fine_x))
                    rough_interp = resample(predict(model, coarse_x[split:]), FINE, axis=-1)
                    smooth_error = relative_error(smooth, smooth_y)
                    rough_error = relative_error(rough_direct, rough_fine_y)
                    interpolation_error = relative_error(rough_interp, rough_fine_y)
                    if modes == 12:
                        np.testing.assert_allclose(smooth, baseline["FNO 256"][index],
                                                   atol=2e-6, rtol=2e-6)
                else:
                    smooth = predict(model, tensor(smooth_x[:, ::FINE // COARSE].copy()))
                    if modes == 12:
                        np.testing.assert_allclose(smooth, baseline["CNN 64"][index],
                                                   atol=2e-6, rtol=2e-6)
                    smooth_error = relative_error(smooth, smooth_coarse_y)
                    rough_error = relative_error(predict(model, coarse_x[split:]),
                                                 rough_fine_y[:, ::FINE // COARSE])
                    interpolation_error = None
                record = {
                    "model": name, "modes": modes if name == "FNO" else None,
                    "seed": seed, "best_epoch": epoch, "validation_error": validation_error,
                    "parameters": sum(p.numel() * (2 if p.is_complex() else 1)
                                      for p in model.parameters()),
                    "smooth_error": smooth_error.tolist(), "rough_error": rough_error.tolist(),
                    "rough_interpolation_error": (
                        interpolation_error.tolist() if interpolation_error is not None else None
                    ),
                }
                records.append(record)
                print(name, modes, seed, f"{smooth_error.mean():.3%}",
                      f"{rough_error.mean():.3%}", flush=True)

    fd_error = {}
    for points in (COARSE, FINE):
        stride = FINE // points
        fd_error[str(points)] = relative_error(
            solve(rough_fine_x[:, ::stride], fd_steps(points)), rough_fine_y[:, ::stride]
        ).tolist()

    summary = {}
    for key in (4, 8, 12, 24, "CNN"):
        runs = [run for run in records if run["modes"] == key or run["model"] == key]
        summary[str(key)] = {}
        for metric in ("smooth_error", "rough_error", "rough_interpolation_error"):
            if runs[0][metric] is None:
                continue
            averages = np.array([np.mean(run[metric]) for run in runs])
            summary[str(key)][metric] = {
                "mean": float(averages.mean()),
                "seed_sd": float(averages.std(ddof=1)),
            }
    payload = {"summary": summary, "rough_fd_errors": fd_error,
               "rough_reference_refinement_max": refinement_error, "runs": records}
    (output / "extensions.json").write_text(json.dumps(payload, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    bins = [4, 8, 12, 24]
    for metric, label in [("smooth_error", "Original inputs"), ("rough_error", "Rougher inputs")]:
        values = [summary[str(n)][metric] for n in bins]
        axes[0].errorbar(bins, [100 * v["mean"] for v in values],
                         yerr=[100 * v["seed_sd"] for v in values], marker="o", label=label)
    axes[0].set(xlabel="Retained Fourier bins", ylabel="Mean relative L² error (%)", xticks=bins)
    axes[0].legend()
    x = np.arange(FINE) / FINE
    magnitude = np.linalg.norm(rough_fine_x - smooth_x, axis=1)
    idx = np.argsort(magnitude)[len(magnitude) // 2]
    axes[1].plot(x, smooth_x[idx], label="Original input")
    axes[1].plot(x, rough_fine_x[idx], label="Rougher input")
    axes[1].set(xlabel="Position", ylabel="Initial condition")
    axes[1].legend()
    fig.savefig(output / "extensions.png", dpi=200)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
