"""Reproducible 1D Allen–Cahn operator benchmark on CPU."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import resample
import torch
from torch import nn


DIFFUSION = 0.0005
FINAL_TIME = 2.0
COARSE = 64
FINE = 256
REFERENCE = 512


def sample_coefficients(count):
    rng = np.random.default_rng(2026)
    scales = np.tile(0.65 / np.arange(1, 9)**1.25, 2)
    return np.column_stack([
        rng.normal(0, 0.15, count), rng.normal(size=(count, 16)) * scales
    ])


def initial_conditions(coefficients, points):
    """Evaluate each continuous initial condition directly on the requested grid."""
    phase = 2 * np.pi * np.arange(points)[:, None] / points * np.arange(1, 9)
    return coefficients[:, :1] + coefficients[:, 1:9] @ np.cos(phase).T + (
        coefficients[:, 9:] @ np.sin(phase).T
    )


def solve(initial, steps, spectral=False):
    """Integrate the semidiscrete equation with classical fourth-order RK."""
    points = initial.shape[-1]
    dt = FINAL_TIME / steps
    if spectral:
        wave_numbers = 2 * np.pi * np.fft.rfftfreq(points, d=1 / points)
        multiplier = -DIFFUSION * wave_numbers**2

        def diffusion(u):
            return np.fft.irfft(multiplier * np.fft.rfft(u, axis=-1), n=points)
    else:
        def diffusion(u):
            return DIFFUSION * points**2 * (
                np.roll(u, 1, axis=-1) + np.roll(u, -1, axis=-1) - 2 * u
            )

    def rhs(u):
        return diffusion(u) + u - u**3

    u = initial.copy()
    for _ in range(steps):
        k1 = rhs(u)
        k2 = rhs(u + dt / 2 * k1)
        k3 = rhs(u + dt / 2 * k2)
        k4 = rhs(u + dt * k3)
        u += dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return u


def reference(initial, steps):
    return np.concatenate([
        solve(initial[start:start + 32], steps, spectral=True)
        for start in range(0, len(initial), 32)
    ])


class FourierLayer(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(
            torch.randn(width, width, modes, dtype=torch.cfloat) / width
        )
        self.local = nn.Conv1d(width, width, 1)

    def forward(self, x):
        spectrum = torch.fft.rfft(x, norm="forward")
        output = torch.zeros_like(spectrum)
        output[..., :self.modes] = torch.einsum(
            "bim,iom->bom", spectrum[..., :self.modes], self.weight
        )
        return self.local(x) + torch.fft.irfft(output, n=x.shape[-1], norm="forward")


def make_models(modes=12):
    fno = nn.Sequential(
        nn.Conv1d(1, 24, 1),
        FourierLayer(24, modes), nn.GELU(),
        FourierLayer(24, modes), nn.GELU(),
        FourierLayer(24, modes), nn.GELU(),
        nn.Conv1d(24, 1, 1),
    )
    cnn = [nn.Conv1d(1, 36, 1)]
    for dilation in (1, 2, 4, 8, 4, 2):
        cnn.extend([
            nn.Conv1d(36, 36, 5, dilation=dilation, padding=2 * dilation,
                      padding_mode="circular"),
            nn.GELU(),
        ])
    cnn.append(nn.Conv1d(36, 1, 1))
    return {"FNO": fno, "CNN": nn.Sequential(*cnn)}


def tensor(array):
    return torch.as_tensor(array, dtype=torch.float32).unsqueeze(1)


@torch.inference_mode()
def predict(model, inputs):
    return model(inputs).squeeze(1).numpy()


def relative_error(prediction, truth):
    return np.linalg.norm(prediction - truth, axis=-1) / np.linalg.norm(truth, axis=-1)


def train(model, train_x, train_y, val_x, val_y, epochs, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    generator = torch.Generator().manual_seed(seed)
    best_error = float("inf")
    for epoch in range(epochs):
        model.train()
        for batch in torch.randperm(len(train_x), generator=generator).split(32):
            prediction = model(train_x[batch])
            loss = ((prediction - train_y[batch]).square().sum(dim=-1)
                    / train_y[batch].square().sum(dim=-1)).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        model.eval()
        error = relative_error(predict(model, val_x), val_y[:, 0].numpy()).mean()
        if error < best_error:
            best_error = error
            best_epoch = epoch + 1
            best_weights = {key: value.clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    return best_epoch, float(best_error)


def timed_samples(method, inputs):
    """Median single-query latency over three warmed passes of the same inputs."""
    method(inputs[:1])
    samples = []
    for _ in range(3):
        for i in range(len(inputs)):
            start = perf_counter()
            method(inputs[i:i + 1])
            samples.append((perf_counter() - start) * 1000)
    return float(np.median(samples))


def fd_steps(points, max_dt=0.02):
    # Keep diffusion below the RK4 stability limit with room for reaction.
    return int(np.ceil(FINAL_TIME * max(1 / max_dt, (4 * DIFFUSION * points**2 + 5) / 2)))


def make_figure(path, truth, predictions, errors):
    direct_errors = errors["FNO 256"]
    idx = np.argsort(direct_errors)[len(truth) // 2]
    x = np.arange(FINE) / FINE
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    axes[0].plot(x, truth[idx], color="black", label="Spectral reference")
    for name, style in [("FNO 256", "--"), ("FNO 64 interpolated to 256", ":"),
                        ("Finite difference 256", "-.")]:
        axes[0].plot(x, predictions[name][idx], style, label=name)
    axes[0].set(xlabel="Position", ylabel="Solution at T = 2",
                title="Test case near median FNO error")
    axes[0].legend(fontsize=8)
    labels = ["FNO 64\ninterpolated", "FNO 256", "Finite difference 256"]
    keys = ["FNO 64 interpolated to 256", "FNO 256", "Finite difference 256"]
    axes[1].boxplot([100 * errors[key] for key in keys], showfliers=True)
    axes[1].set_xticks(range(1, 4), labels)
    axes[1].set(ylabel="Relative L² error (%)", yscale="log", title="Held-out cases at 256 points")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=512)
    parser.add_argument("--validation", type=int, default=64)
    parser.add_argument("--test", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.train, args.validation, args.test, args.epochs) < 1:
        parser.error("Dataset split sizes and epochs must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    coefficients = sample_coefficients(args.train + args.validation + args.test)
    exact_x = initial_conditions(coefficients, REFERENCE)
    ref_steps = 2500
    gen_start = perf_counter()
    exact_y = reference(exact_x, ref_steps)
    generation_seconds = perf_counter() - gen_start
    test = slice(args.train + args.validation, None)
    check = coefficients[test][:8]
    time_refined = reference(initial_conditions(check, REFERENCE), 2 * ref_steps)
    space_refined = reference(initial_conditions(check, 2 * REFERENCE), 4 * ref_steps)[:, ::2]
    original = exact_y[test][:len(check)]
    convergence = {
        "time_refinement_max_relative_l2": float(relative_error(original, time_refined).max()),
        "space_and_time_refinement_max_relative_l2": float(relative_error(original, space_refined).max()),
    }
    print("Reference convergence:", convergence, flush=True)
    inputs = exact_x[:, ::REFERENCE // COARSE].copy()
    outputs = exact_y[:, ::REFERENCE // COARSE].copy()
    train_split = slice(0, args.train)
    val = slice(args.train, args.train + args.validation)
    fine_x = exact_x[test, ::REFERENCE // FINE].copy()
    fine_y = exact_y[test, ::REFERENCE // FINE].copy()
    predictions_by_seed = []
    records = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        predictions = {}
        for name, model in make_models().items():
            start = perf_counter()
            epoch, val_error = train(
                model, tensor(inputs[train_split]), tensor(outputs[train_split]),
                tensor(inputs[val]), tensor(outputs[val]), args.epochs, seed,
            )
            training_seconds = perf_counter() - start
            coarse_key = f"{name} 64"
            predictions[coarse_key] = predict(model, tensor(inputs[test]))
            stats = {
                "seed": seed, "model": name, "best_epoch": epoch,
                "validation_relative_l2": val_error, "training_seconds": training_seconds,
                "parameters": sum(p.numel() * (2 if p.is_complex() else 1)
                                  for p in model.parameters()),
                "latency_ms": {coarse_key: timed_samples(
                    lambda x: predict(model, x), tensor(inputs[test][:32])
                )},
            }
            if name == "FNO":
                predictions["FNO 256"] = predict(model, tensor(fine_x))
                predictions["FNO 64 interpolated to 256"] = resample(
                    predictions[coarse_key], FINE, axis=-1
                )
                stats["latency_ms"]["FNO 256"] = timed_samples(
                    lambda x: predict(model, x), tensor(fine_x[:32])
                )
                stats["latency_ms"]["FNO 64 interpolated to 256"] = timed_samples(
                    lambda x: resample(predict(model, x), FINE, axis=-1),
                    tensor(inputs[test][:32]),
                )
            records.append(stats)
            print(f"Seed {seed}, {name}, epoch {epoch}, validation error {val_error:.4%}",
                  flush=True)
        predictions_by_seed.append(predictions)

    fd_latency = {}
    for points, values in [(COARSE, inputs[test]), (FINE, fine_x)]:
        key = f"Finite difference {points}"

        def finite_difference(x):
            return solve(x, fd_steps(points))

        prediction = finite_difference(values)
        fd_latency[key] = timed_samples(finite_difference, values[:32])
        for predictions in predictions_by_seed:
            predictions[key] = prediction

    seed_errors = []
    for predictions in predictions_by_seed:
        seed_errors.append({
            key: relative_error(values, fine_y if "256" in key else outputs[test])
            for key, values in predictions.items()
        })
    summary = {}
    for key in seed_errors[0]:
        values = np.stack([err[key] for err in seed_errors])
        means = values.mean(axis=1)
        latencies = [record["latency_ms"][key] for record in records if key in record["latency_ms"]]
        summary[key] = {
            "mean_relative_l2": float(means.mean()),
            "sd_across_seed_means": float(means.std(ddof=1)) if len(means) > 1 else None,
            "median_latency_ms": fd_latency[key] if key in fd_latency else float(np.median(latencies)),
            "seed_mean_errors": means.tolist() if key not in fd_latency else None,
        }

    paired = np.stack([
        err["FNO 64 interpolated to 256"] - err["FNO 256"] for err in seed_errors
    ])
    paired_by_case = paired.mean(axis=0)
    bootstrap = np.random.default_rng(44).choice(
        paired_by_case, size=(4000, len(paired_by_case)), replace=True
    ).mean(axis=1)
    result = {
        "config": vars(args) | {"output": str(args.output), "diffusion": DIFFUSION,
                                "final_time": FINAL_TIME, "reference_steps": ref_steps,
                                "fd_steps": {str(n): fd_steps(n) for n in [COARSE, FINE]}},
        "reference_generation_seconds": generation_seconds,
        "reference_convergence": convergence,
        "summary": summary,
        "paired_interpolation_minus_direct": {
            "mean": float(paired_by_case.mean()),
            "test_case_bootstrap_95pct_interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "fraction_of_seed_case_pairs_favoring_direct": float((paired > 0).mean()),
        },
        "training_runs": records,
    }
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    make_figure(args.output / "comparison.png", fine_y, predictions_by_seed[0], seed_errors[0])
    np.savez_compressed(args.output / "test_predictions.npz", seeds=args.seeds,
                        coefficients=coefficients[test], reference_256=fine_y,
                        reference_64=outputs[test], **{
                            key: np.stack([predictions[key] for predictions in predictions_by_seed])
                            for key in predictions_by_seed[0]
                        })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
