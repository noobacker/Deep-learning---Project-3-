"""Rebuild the summary tables and figures from the saved runs.

Run after run_experiments.py:

    python analyze_results.py

The saved models are reloaded, checked against their recorded test predictions
and then evaluated on corrupted copies of the test images. Nothing is retrained.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from run_experiments import (FRACTIONS, HEADS, ROOT, SEEDS, augment, forward,
                             split_data)

NAMES = {
    "random_frozen": "Random frozen",
    "ssl_noise": "SSL: noise",
    "ssl_shift_noise": "SSL: shift + noise",
    "ssl_shift_noise_mask": "SSL: shift + noise + mask",
    "supervised_noise": "Supervised: noise",
    "supervised_shift_noise": "Supervised: shift + noise",
    "supervised_shift_noise_mask": "Supervised: shift + noise + mask",
}
COLORS = dict(zip(NAMES, ["#8592a3", "#2474b5", "#138a80", "#d79927",
                          "#253955", "#c4574a", "#a05c8d"]))
CONDITIONS = {
    "clean": "Clean",
    "noise": "Noise",
    "shift_noise": "Shift + noise",
    "shift_noise_mask": "Shift + noise + mask",
}
# The two models compared in the failure analysis, at a 25% label budget.
SSL_MODEL, SUP_MODEL, ERROR_FRACTION = "ssl_shift_noise_mask", "supervised_noise", .25

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#26354a", "text.color": "#26354a", "axes.grid": True,
    "grid.alpha": .19, "figure.facecolor": "white", "savefig.bbox": "tight",
})


def parameters(saved, prefix):
    """Extract one network's parameters from a saved .npz file."""
    return {k[len(prefix):]: saved[k] for k in saved.files if k.startswith(prefix)}


def predict(name, seed, fraction, x):
    """Predict digits for images `x` with a saved model."""
    folder = ROOT / "checkpoints"
    percent = int(fraction * 100)

    if name.startswith("supervised"):
        with np.load(folder / f"{name}_{seed}_{percent}.npz") as model:
            h = forward(x, parameters(model, "encoder_"), 2)[0]
            return forward(h, parameters(model, "head_"), 1)[0].argmax(axis=1)

    with np.load(folder / f"{name}_probe_{seed}_{percent}.npz") as probe:
        if name == "random_frozen":
            encoder = parameters(probe, "encoder_")
        else:
            with np.load(folder / f"{name}_{seed}.npz") as model:
                encoder = parameters(model, "encoder_")
        h = forward(x, encoder, 2)[0]
        scores = h @ probe["coef"].T + probe["intercept"]
        return probe["classes"][scores.argmax(axis=1)]


def save(figure, name):
    figure.tight_layout()
    figure.savefig(FIGURES / name, dpi=220)
    plt.close(figure)


def summarize(metrics):
    """Mean and sample standard deviation over seeds."""
    summary = metrics.groupby(["method", "labeled_fraction"]).agg(
        n_labels=("n_labels", "first"),
        test_mean=("test_accuracy", "mean"),
        test_sd=("test_accuracy", "std"),
        validation_mean=("validation_accuracy", "mean"),
        macro_f1=("test_macro_f1", "mean"),
        avg_fit_seconds=("fit_seconds", "mean"),
    ).reset_index()
    summary.to_csv(RESULTS / "summary.csv", index=False)
    return summary


def evaluate_robustness(x, y, test, predictions):
    """Score every saved model on clean and corrupted test images."""
    rows = []
    for seed in SEEDS:
        # One fixed corrupted copy per seed, shared by all methods.
        copies = {"clean": x[test]}
        for policy in ("noise", "shift_noise", "shift_noise_mask"):
            copies[policy] = augment(x[test], policy, np.random.default_rng(seed + 500))

        for name in NAMES:
            for fraction in FRACTIONS:
                for condition, images in copies.items():
                    pred = predict(name, seed, fraction, images)
                    if condition == "clean":
                        recorded = predictions[
                            (predictions.seed == seed)
                            & (predictions.method == name)
                            & (predictions.labeled_fraction == fraction)]
                        assert np.array_equal(pred, recorded.predicted.to_numpy()), \
                            (name, seed, fraction)
                    rows.append((seed, name, fraction, condition,
                                 np.mean(pred == y[test])))

    robust = pd.DataFrame(rows, columns=["seed", "method", "labeled_fraction",
                                         "test_condition", "accuracy"])
    robust.to_csv(RESULTS / "robustness.csv", index=False)
    return robust


def plot_label_budget(summary):
    figure, ax = plt.subplots(figsize=(8, 4.2))
    for name, label in NAMES.items():
        s = summary[summary.method == name].sort_values("labeled_fraction")
        ax.errorbar(100 * s.labeled_fraction, 100 * s.test_mean,
                    yerr=100 * s.test_sd, marker="o", capsize=3, lw=1.8,
                    color=COLORS[name], label=label)
    ax.set(xlabel="Labeled training images (%)", ylabel="Clean test accuracy (%)",
           xticks=[10, 25, 50, 100], ylim=(72, 100))
    ax.legend(loc="lower right", fontsize=8, ncol=2, frameon=False)
    save(figure, "label_budget.png")


def plot_loss(history):
    figure, ax = plt.subplots(figsize=(8, 3.2))
    for policy in ("noise", "shift_noise", "shift_noise_mask"):
        name = f"ssl_{policy}"
        s = history[history.policy == policy].groupby("epoch").loss.agg(["mean", "std"])
        ax.plot(s.index, s["mean"], lw=2, label=NAMES[name], color=COLORS[name])
        ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"],
                        alpha=.13, color=COLORS[name])
    ax.set(xlabel="Pretraining epoch", ylabel="NT-Xent loss")
    ax.legend(frameon=False, fontsize=9)
    save(figure, "loss.png")


def plot_robustness(robust):
    figure, ax = plt.subplots(figsize=(8, 3.8))
    names = [n for n in NAMES if n != "random_frozen"]
    table = robust[robust.labeled_fraction == .25] \
        .groupby(["method", "test_condition"]).accuracy.agg(["mean", "std"])
    width = .13
    for i, name in enumerate(names):
        mean = [100 * table.loc[(name, c), "mean"] for c in CONDITIONS]
        std = [100 * table.loc[(name, c), "std"] for c in CONDITIONS]
        offset = (i - (len(names) - 1) / 2) * width
        ax.bar(np.arange(len(CONDITIONS)) + offset, mean, width=width * .95,
               yerr=std, capsize=2, label=NAMES[name], color=COLORS[name])
    ax.set_xticks(range(len(CONDITIONS)), list(CONDITIONS.values()))
    ax.set(ylabel="Test accuracy (%)", ylim=(0, 105))
    ax.legend(fontsize=7.5, ncol=3, frameon=False, loc="lower center",
              bbox_to_anchor=(.5, 1.02))
    save(figure, "robustness.png")


def plot_projection_head():
    """Probe accuracy for each projection head at each label budget."""
    data = pd.read_csv(RESULTS / "projection_head.csv")
    table = data.groupby(["head", "labeled_fraction"]).test_accuracy.agg(["mean", "std"])
    figure, ax = plt.subplots(figsize=(8, 2.8))
    for head, color in zip(HEADS, ["#8592a3", "#2474b5", "#d79927"]):
        s = table.loc[head]
        ax.errorbar(100 * s.index, 100 * s["mean"], yerr=100 * s["std"],
                    marker="o", capsize=3, color=color, label=f"{head} head")
    ax.set(xlabel="Labeled training images (%)", ylabel="Test accuracy (%)",
           xticks=[10, 25, 50, 100])
    ax.legend(frameon=False, fontsize=9)
    save(figure, "projection_head.png")


def analyze_errors(x, y, test):
    """Confusion matrix, per-digit error rates and example disagreements."""
    fraction = ERROR_FRACTION

    # Per-digit error rate, pooled over all three seeds.
    rows = []
    totals = {m: np.zeros((10, 10), dtype=int) for m in (SSL_MODEL, SUP_MODEL)}
    for model in totals:
        for seed in SEEDS:
            pred = predict(model, seed, fraction, x[test])
            totals[model] += confusion_matrix(y[test], pred, labels=np.arange(10))
        error = 1 - np.diag(totals[model]) / totals[model].sum(axis=1)
        rows.extend((model, digit, error[digit]) for digit in range(10))
    per_digit = pd.DataFrame(rows, columns=["method", "digit", "error_rate"])
    per_digit.to_csv(RESULTS / "per_digit_errors.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(8, 3.6))
    for ax, model in zip(axes, totals):
        matrix = totals[model]
        ax.imshow(matrix, cmap="Blues")
        ax.grid(False)
        for i in range(10):
            for j in range(10):
                if matrix[i, j]:
                    ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                            fontsize=6.5,
                            color="white" if matrix[i, j] > 60 else "#21354b")
        ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit",
               ylabel="True digit")
        ax.set_title(NAMES[model], fontsize=9)
    save(figure, "confusion.png")

    # Examples where exactly one of the two models is right (seed 11).
    seed = SEEDS[0]
    ssl = predict(SSL_MODEL, seed, fraction, x[test])
    sup = predict(SUP_MODEL, seed, fraction, x[test])
    ssl_wrong = np.flatnonzero((ssl != y[test]) & (sup == y[test]))[:4]
    sup_wrong = np.flatnonzero((sup != y[test]) & (ssl == y[test]))[:4]

    figure, axes = plt.subplots(2, 4, figsize=(8, 4))
    for ax in axes.flat:
        ax.axis("off")
    for row, indices in enumerate((ssl_wrong, sup_wrong)):
        for col, i in enumerate(indices):
            ax = axes[row, col]
            ax.imshow(x[test[i]].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"True {y[test[i]]} | SSL {ssl[i]} | Sup {sup[i]}", fontsize=9)
    save(figure, "errors.png")

    chosen = np.concatenate([ssl_wrong, sup_wrong])
    pd.DataFrame({"sample_index": test[chosen], "true": y[test[chosen]],
                  "ssl": ssl[chosen], "supervised": sup[chosen]}) \
        .to_csv(RESULTS / "error_examples.csv", index=False)


def plot_views(x, train):
    """Show one training digit under each augmentation policy."""
    sample = x[train[:1]]
    figure, axes = plt.subplots(1, 4, figsize=(7, 2))
    for ax, (policy, label) in zip(axes, CONDITIONS.items()):
        image = sample if policy == "clean" \
            else augment(sample, policy, np.random.default_rng(42))
        ax.imshow(image.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
        ax.set_title(label, fontsize=8)
        ax.axis("off")
    save(figure, "views.png")


def main():
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    predictions = pd.read_csv(RESULTS / "predictions.csv")
    history = pd.read_csv(RESULTS / "ssl_history.csv")
    x, y, train, _, test = split_data()

    summary = summarize(metrics)
    robust = evaluate_robustness(x, y, test, predictions)
    plot_label_budget(summary)
    plot_loss(history)
    plot_robustness(robust)
    plot_projection_head()
    analyze_errors(x, y, test)
    plot_views(x, train)

    print(f"Verified all {len(metrics)} saved models against their recorded "
          "test predictions.")
    print("Generated result tables and figures.")


if __name__ == "__main__":
    main()
