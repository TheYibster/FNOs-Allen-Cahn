"""2D periodic Allen–Cahn resolution-transfer benchmark."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import resample
import torch
from torch import nn

from benchmark import DIFFUSION, plt, relative_error, train


def fields(coefficients, n):
    # Separable basis spanning frequencies -4 through 4 along each axis.
    x = 2 * np.pi * np.arange(n)[:, None] / n * np.arange(1, 5)
    basis = np.column_stack([np.ones(n), np.cos(x), np.sin(x)])
    return basis @ coefficients @ basis.T


def solve(u, steps, spectral):
    n = u.shape[-1]
    dt = 1 / steps
    if spectral:
        kx = 2 * np.pi * np.fft.fftfreq(n, d=1 / n)
        ky = 2 * np.pi * np.fft.rfftfreq(n, d=1 / n)
        multiplier = -DIFFUSION * (kx[:, None]**2 + ky**2)

    def rhs(v):
        if spectral:
            diffusion = np.fft.irfft2(multiplier * np.fft.rfft2(v), s=(n, n),
                                     axes=(-2, -1))
        else:
            diffusion = DIFFUSION * n**2 * (
                np.roll(v, 1, -1) + np.roll(v, -1, -1)
                + np.roll(v, 1, -2) + np.roll(v, -1, -2) - 4 * v
            )
        return diffusion + v * (1 - v * v)

    for _ in range(steps):
        a = rhs(u)
        b = rhs(u + dt * a / 2)
        c = rhs(u + dt * b / 2)
        d = rhs(u + dt * c)
        u = u + dt / 6 * (a + 2*b + 2*c + d)
    return u


class FourierLayer2D(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.modes = modes
        self.weights = nn.Parameter(
            torch.randn(2, width, width, modes, modes, dtype=torch.cfloat) / width
        )
        self.pointwise = nn.Conv2d(width, width, 1)

    def forward(self, x):
        m = self.modes
        spec = torch.fft.rfft2(x, norm="forward")
        out = torch.zeros_like(spec)
        for index, rows in enumerate((slice(0, m), slice(-m, None))):
            out[..., rows, :m] = torch.einsum(
                "bixy,ioxy->boxy", spec[..., rows, :m], self.weights[index]
            )
        return self.pointwise(x) + torch.fft.irfft2(
            out, s=x.shape[-2:], norm="forward"
        )


class GridModel(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        # The shared trainer computes relative loss over the flattened field.
        n = int(x.shape[-1]**0.5)
        return self.layers(x.reshape(len(x), 1, n, n)).flatten(2)


def models():
    width = 12
    fno = [nn.Conv2d(1, width, 1)]
    for _ in range(3):
        fno.extend([FourierLayer2D(width, 5), nn.GELU()])
    fno.append(nn.Conv2d(width, 1, 1))
    cnn = [nn.Conv2d(1, 20, 1)]
    for dilation in (1, 2, 4, 2, 1, 1):
        cnn.extend([nn.Conv2d(20, 20, 3, padding=dilation, dilation=dilation,
                             padding_mode="circular"), nn.GELU()])
    cnn.append(nn.Conv2d(20, 1, 1))
    return {"FNO": GridModel(fno), "CNN": GridModel(cnn)}


def tensor_grid(values):
    return torch.tensor(values.reshape(len(values), 1, -1), dtype=torch.float32)


def predict_grid(model, inputs):
    with torch.inference_mode():
        return model(tensor_grid(inputs)).numpy().reshape(inputs.shape)


def errors(pred, truth):
    return relative_error(pred.reshape(len(pred), -1), truth.reshape(len(truth), -1))


def plot_comparison(path, initial, truth, prediction):
    idx = np.argsort(errors(prediction, truth))[len(initial) // 2]
    residual = prediction[idx] - truth[idx]
    common_limit = max(np.abs(field[idx]).max() for field in (initial, truth, prediction))
    fig, axes = plt.subplots(1, 4, figsize=(9, 2.6), layout="constrained")
    for ax, title, field, limit in zip(
        axes, ("Initial field", "Reference", "Direct FNO", "FNO error"),
        (initial[idx], truth[idx], prediction[idx], residual),
        (common_limit, common_limit, common_limit, np.abs(residual).max()),
    ):
        image = ax.imshow(field.T, origin="lower", cmap="coolwarm", extent=(0, 1, 0, 1),
                          vmin=-limit, vmax=limit)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, shrink=.75)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    torch.set_num_threads(2)
    output = Path("results/2d")
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2002)
    k = np.array([0, 1, 2, 3, 4, 1, 2, 3, 4])
    scales = 0.46 / (1 + k[:, None]**2 + k**2)**0.85
    coeff = rng.normal(size=(288, 9, 9)) * scales
    coeff[:, 0, 0] *= 0.5
    start = perf_counter()
    x = fields(coeff, 96)
    y = np.concatenate([solve(batch, 200, True) for batch in np.array_split(x, 18)])
    generation_seconds = perf_counter() - start
    train_idx, val_idx, test_idx = slice(192), slice(192, 224), slice(224, None)
    check = slice(224, 228)
    time_ref = solve(x[check], 400, True)
    fine_ref = solve(fields(coeff[check], 192), 800, True)[:, ::2, ::2]
    refinement = {"time_max_error": float(errors(time_ref, y[check]).max()),
                  "space_time_max_error": float(errors(fine_ref, y[check]).max())}
    print("Reference refinement", refinement, flush=True)

    x24, y24 = x[:, ::4, ::4], y[:, ::4, ::4]
    x48, y48 = x[test_idx, ::2, ::2], y[test_idx, ::2, ::2]
    fd24 = solve(x24[test_idx], 50, False)
    fd48 = solve(x48, 50, False)
    records, predictions = [], []
    epochs = 35
    for seed in (1, 2, 3):
        torch.manual_seed(seed)
        run = {"FD 24": fd24, "FD 48": fd48}
        for name, model in models().items():
            start = perf_counter()
            epoch, val_error = train(
                model, tensor_grid(x24[train_idx]), tensor_grid(y24[train_idx]),
                tensor_grid(x24[val_idx]), tensor_grid(y24[val_idx]), epochs, seed,
            )
            seconds = perf_counter() - start
            run[f"{name} 24"] = predict_grid(model, x24[test_idx])
            if name == "FNO":
                run["FNO 48"] = predict_grid(model, x48)
                run["FNO interpolated 48"] = resample(
                    resample(run["FNO 24"], 48, axis=-2), 48, axis=-1
                )
            records.append({"seed": seed, "method": name, "best_epoch": epoch,
                            "validation_error": val_error, "training_seconds": seconds})
            print(seed, name, epoch, f"{val_error:.3%}", flush=True)
        predictions.append(run)

    values = {}
    for key in predictions[0]:
        truth = y48 if key.endswith("48") else y24[test_idx]
        values[key] = np.stack([errors(run[key], truth) for run in predictions])
    summary = {key: {"mean": float(v.mean()),
                     "sd_across_seed_means": float(v.mean(1).std(ddof=1))}
               for key, v in values.items()}
    paired = (values["FNO interpolated 48"] - values["FNO 48"]).mean(0)
    bootstrap = rng.choice(paired, size=(4000, len(paired)), replace=True).mean(1)
    (output / "metrics.json").write_text(json.dumps({
        "config": {"train": 192, "validation": 32, "test": 64, "epochs": epochs,
                   "diffusion": DIFFUSION, "final_time": 1, "reference_grid": 96,
                   "reference_steps": 200},
        "reference_seconds": generation_seconds, "refinement": refinement,
        "summary": summary, "paired_interp_minus_direct": float(paired.mean()),
        "paired_ci95": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        "training": records,
    }, indent=2) + "\n")
    np.savez_compressed(output / "predictions.npz", initial_48=x48, reference_48=y48,
                        reference_24=y24[test_idx], coefficients=coeff[test_idx],
                        **{key: np.stack([run[key] for run in predictions]) for key in values})
    plot_comparison(output / "comparison.png", x48, y48, predictions[0]["FNO 48"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
