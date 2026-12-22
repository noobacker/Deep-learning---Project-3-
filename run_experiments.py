"""Small-scale SimCLR study on the scikit-learn digits dataset, written in NumPy.

Run from the repository root:

    python run_experiments.py    # train every model and save the results
    python analyze_results.py    # build tables and figures from saved models

Experiments
-----------
1. Label efficiency: contrastive (SSL) encoders with a logistic-regression
   probe, supervised networks and a frozen random encoder.
2. Augmentation ablation: noise, shift + noise, shift + noise + mask.
3. Projection head ablation: no head, a linear head and a nonlinear head,
   following the comparison in the SimCLR paper (Chen et al., 2020).

All gradients are derived by hand; tests/test_math.py checks them numerically.
"""

import os

# Use one BLAS thread so that repeated runs on one machine agree.
# This has to happen before NumPy is imported.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent

SEEDS = (11, 22, 33)
FRACTIONS = (.10, .25, .50, 1.)           # share of training labels used
POLICIES = ("noise", "shift_noise", "shift_noise_mask")
HEADS = ("none", "linear", "nonlinear")   # projection head variants
HEAD_POLICY = "shift_noise_mask"          # policy used for the head ablation

SSL_EPOCHS = 100
SUP_EPOCHS = 100
BATCH = 128
TEMP = .2
LR = .001


# ---------------------------------------------------------------- network

def init_weights(rng, dims):
    """He-initialised weights and zero biases for layer sizes `dims`."""
    params = {}
    for i, (n_in, n_out) in enumerate(zip(dims, dims[1:])):
        weights = rng.standard_normal((n_in, n_out)) * np.sqrt(2 / n_in)
        params[f"W{i}"] = weights.astype(np.float32)
        params[f"b{i}"] = np.zeros(n_out, dtype=np.float32)
    return params


def forward(x, params, depth):
    """Apply `depth` layers, with ReLU between layers but not after the last.

    Returns the output and, for each layer, its (input, pre-activation) pair.
    """
    cache = []
    for i in range(depth):
        pre_activation = x @ params[f"W{i}"] + params[f"b{i}"]
        cache.append((x, pre_activation))
        is_last = i == depth - 1
        x = pre_activation if is_last else np.maximum(pre_activation, 0)
    return x, cache


def backward(grad, params, cache):
    """Backpropagate `grad` through the layers recorded in `cache`.

    Returns the gradient with respect to the input and to every parameter.
    """
    grads = {}
    for i in reversed(range(len(cache))):
        x, pre_activation = cache[i]
        if i < len(cache) - 1:
            grad = grad * (pre_activation > 0)
        grads[f"W{i}"] = x.T @ grad
        grads[f"b{i}"] = grad.sum(axis=0)
        grad = grad @ params[f"W{i}"].T
    return grad, grads


class Adam:
    """Adam optimiser that updates several parameter dictionaries in place."""

    def __init__(self, *param_groups):
        self.groups = param_groups
        self.m = [{k: np.zeros_like(v) for k, v in p.items()} for p in param_groups]
        self.v = [{k: np.zeros_like(v) for k, v in p.items()} for p in param_groups]
        self.step = 0

    def update(self, *grads):
        """Take one step; `grads` follow the order of the parameter groups."""
        self.step += 1
        t = self.step
        for params, m, v, group_grads in zip(self.groups, self.m, self.v, grads):
            for k in params:
                m[k] = .9 * m[k] + .1 * group_grads[k]
                v[k] = .999 * v[k] + .001 * group_grads[k] ** 2
                m_hat = m[k] / (1 - .9 ** t)
                v_hat = v[k] / (1 - .999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)


# ----------------------------------------------------- data and objectives

def augment(x, policy, rng):
    """Return a randomly transformed copy of flattened 8x8 images.

    Every policy adds Gaussian noise. "shift_*" policies first translate by up
    to one pixel (padding with zeros, no wrap-around). "*_mask" also erases a
    random 2x2 patch.
    """
    images = x.reshape(-1, 8, 8).copy()
    n = len(images)

    if policy in ("shift_noise", "shift_noise_mask"):
        dy = rng.integers(-1, 2, n)
        dx = rng.integers(-1, 2, n)
        padded = np.pad(images, ((0, 0), (1, 1), (1, 1)))
        rows = np.arange(8)[None, :, None] + 1 - dy[:, None, None]
        cols = np.arange(8)[None, None, :] + 1 - dx[:, None, None]
        images = padded[np.arange(n)[:, None, None], rows, cols]

    images += rng.normal(0, .08, images.shape).astype(np.float32)

    if policy == "shift_noise_mask":
        top = rng.integers(0, 7, n)
        left = rng.integers(0, 7, n)
        for r in (0, 1):
            for c in (0, 1):
                images[np.arange(n), top + r, left + c] = 0

    return np.clip(images, 0, 1).reshape(n, 64)


def contrastive(z, temperature=TEMP):
    """NT-Xent loss and its gradient with respect to `z`.

    `z` stacks two views of a batch: row i and row i + n/2 are a positive pair.
    """
    norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    u = z / norms
    n = len(u)
    rows = np.arange(n)
    partners = (rows + n // 2) % n

    # Softmax over cosine similarities, excluding each row's similarity to itself.
    sim = (u @ u.T) / temperature
    np.fill_diagonal(sim, -np.inf)
    sim -= sim.max(axis=1, keepdims=True)
    prob = np.exp(sim)
    prob /= prob.sum(axis=1, keepdims=True)
    loss = -np.mean(np.log(np.maximum(prob[rows, partners], 1e-30)))

    # Chain rule: similarities -> unit vectors -> raw projections.
    prob[rows, partners] -= 1
    d_sim = prob / n
    d_u = (d_sim + d_sim.T) @ u / temperature
    d_z = (d_u - u * np.sum(d_u * u, axis=1, keepdims=True)) / norms
    return float(loss), d_z


def cross_entropy(logits, y):
    """Mean softmax cross-entropy and its gradient with respect to `logits`."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    prob = np.exp(shifted)
    prob /= prob.sum(axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = -np.log(np.maximum(prob[rows, y], 1e-30)).mean()
    prob[rows, y] -= 1
    return float(loss), prob / len(y)


def split_data():
    """Load digits and return x, y and fixed stratified 60/20/20 split indices."""
    data = load_digits()
    x = data.data.astype(np.float32) / 16
    y = data.target.astype(int)
    train, rest = train_test_split(np.arange(len(y)), test_size=.4,
                                   random_state=2026, stratify=y)
    val, test = train_test_split(rest, test_size=.5, random_state=2026,
                                 stratify=y[rest])
    return x, y, train, val, test


def subset_order(y, train, seed):
    """Shuffle the training indices of each class once per seed."""
    rng = np.random.default_rng(seed + 1000)
    return [rng.permutation(train[y[train] == digit]) for digit in range(10)]


def get_subset(order, fraction):
    """Take a class-balanced prefix, so smaller subsets nest inside larger ones."""
    return np.concatenate([v[:max(1, round(len(v) * fraction))] for v in order])


# --------------------------------------------------------------- training

def prefixed(params, prefix):
    """Add `prefix` to every key, for saving several networks in one file."""
    return {prefix + k: v for k, v in params.items()}


def fit_ssl(x, train, seed, policy, history, head="nonlinear"):
    """Contrastively pretrain an encoder; return it and the training time."""
    rng = np.random.default_rng(seed)
    encoder = init_weights(rng, (64, 128, 64))
    head_dims = {"none": (), "linear": (64, 32), "nonlinear": (64, 64, 32)}[head]
    projector = init_weights(rng, head_dims)
    head_depth = max(len(head_dims) - 1, 0)   # 0 means the loss sees h directly
    optimizer = Adam(encoder, projector)

    start = time.perf_counter()
    for epoch in range(1, SSL_EPOCHS + 1):
        n_batches = int(np.ceil(len(train) / BATCH))
        losses = []
        for idx in np.array_split(rng.permutation(train), n_batches):
            views = np.concatenate([augment(x[idx], policy, rng),
                                    augment(x[idx], policy, rng)])
            h, encoder_cache = forward(views, encoder, 2)
            z, projector_cache = forward(h, projector, head_depth)
            loss, d_z = contrastive(z)
            d_h, projector_grads = backward(d_z, projector, projector_cache)
            _, encoder_grads = backward(d_h, encoder, encoder_cache)
            optimizer.update(encoder_grads, projector_grads)
            losses.append(loss)
        history.append([seed, policy, epoch, float(np.mean(losses))])
    seconds = time.perf_counter() - start

    name = f"ssl_{policy}" if head == "nonlinear" else f"ssl_{policy}_head_{head}"
    np.savez_compressed(ROOT / "checkpoints" / f"{name}_{seed}.npz",
                        **prefixed(encoder, "encoder_"),
                        **prefixed(projector, "projector_"))
    return encoder, seconds


def fit_supervised(x, y, idx, seed, policy):
    """Train encoder and 10-class head together on the labelled subset."""
    rng = np.random.default_rng(seed)
    encoder = init_weights(rng, (64, 128, 64))
    classifier = init_weights(rng, (64, 10))
    optimizer = Adam(encoder, classifier)
    for _ in range(SUP_EPOCHS):
        n_batches = int(np.ceil(len(idx) / BATCH))
        for batch in np.array_split(rng.permutation(idx), n_batches):
            views = augment(x[batch], policy, rng)
            h, encoder_cache = forward(views, encoder, 2)
            logits, classifier_cache = forward(h, classifier, 1)
            _, d_logits = cross_entropy(logits, y[batch])
            d_h, classifier_grads = backward(d_logits, classifier, classifier_cache)
            _, encoder_grads = backward(d_h, encoder, encoder_cache)
            optimizer.update(encoder_grads, classifier_grads)
    return encoder, classifier


def fit_probe(features, y, idx):
    """Fit logistic regression on frozen features of the labelled subset."""
    probe = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs")
    probe.fit(features[idx], y[idx])
    return probe


def write_csv(name, header, rows):
    """Write rows to results/<name>."""
    with (ROOT / "results" / name).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


# ------------------------------------------------------------ experiments

def run_main_experiments(x, y, train, val, test):
    """Experiments 1 and 2: every method at every label budget and seed."""
    rows, predictions, history, times = [], [], [], []

    def record(seed, name, fraction, idx, pred_val, pred_test, seconds):
        rows.append([seed, name, fraction, len(idx),
                     accuracy_score(y[val], pred_val),
                     accuracy_score(y[test], pred_test),
                     f1_score(y[test], pred_test, average="macro"), seconds])
        predictions.extend([seed, name, fraction, int(i), int(y[i]), int(p)]
                           for i, p in zip(test, pred_test))

    for seed in SEEDS:
        order = subset_order(y, train, seed)
        random_encoder = init_weights(np.random.default_rng(seed), (64, 128, 64))

        # Pretrain once per seed; the encoders are reused at every label budget.
        encoders = {"random_frozen": random_encoder}
        for policy in POLICIES:
            encoder, seconds = fit_ssl(x, train, seed, policy, history)
            encoders[f"ssl_{policy}"] = encoder
            times.append([seed, f"ssl_{policy}", seconds])
            print(f"seed={seed}: {policy} pretraining {seconds:.1f}s", flush=True)
        features = {name: forward(x, enc, 2)[0] for name, enc in encoders.items()}

        for fraction in FRACTIONS:
            percent = int(fraction * 100)
            idx = get_subset(order, fraction)
            np.save(ROOT / "results" / f"labels_{seed}_{percent}.npy", idx)

            # Linear probes on frozen encoders.
            for name, h in features.items():
                start = time.perf_counter()
                probe = fit_probe(h, y, idx)
                record(seed, name, fraction, idx, probe.predict(h[val]),
                       probe.predict(h[test]), time.perf_counter() - start)
                extra = (prefixed(random_encoder, "encoder_")
                         if name == "random_frozen" else {})
                np.savez_compressed(
                    ROOT / "checkpoints" / f"{name}_probe_{seed}_{percent}.npz",
                    coef=probe.coef_, intercept=probe.intercept_,
                    classes=probe.classes_, **extra)

            # Supervised controls, one per augmentation policy.
            for policy in POLICIES:
                start = time.perf_counter()
                encoder, classifier = fit_supervised(x, y, idx, seed, policy)
                logits = forward(forward(x, encoder, 2)[0], classifier, 1)[0]
                pred = logits.argmax(axis=1)
                name = f"supervised_{policy}"
                record(seed, name, fraction, idx, pred[val], pred[test],
                       time.perf_counter() - start)
                np.savez_compressed(
                    ROOT / "checkpoints" / f"{name}_{seed}_{percent}.npz",
                    **prefixed(encoder, "encoder_"),
                    **prefixed(classifier, "head_"))

    write_csv("metrics.csv",
              ["seed", "method", "labeled_fraction", "n_labels",
               "validation_accuracy", "test_accuracy", "test_macro_f1",
               "fit_seconds"], rows)
    write_csv("predictions.csv",
              ["seed", "method", "labeled_fraction", "sample_index", "true",
               "predicted"], predictions)
    write_csv("ssl_history.csv", ["seed", "policy", "epoch", "loss"], history)
    write_csv("pretraining_times.csv", ["seed", "method", "seconds"], times)


def run_head_ablation(x, y, train, val, test):
    """Experiment 3: probe the representation h under each projection head."""
    rows = []
    for seed in SEEDS:
        order = subset_order(y, train, seed)
        for head in HEADS:
            encoder, _ = fit_ssl(x, train, seed, HEAD_POLICY, [], head=head)
            h = forward(x, encoder, 2)[0]
            for fraction in FRACTIONS:
                idx = get_subset(order, fraction)
                probe = fit_probe(h, y, idx)
                rows.append([seed, head, fraction,
                             accuracy_score(y[val], probe.predict(h[val])),
                             accuracy_score(y[test], probe.predict(h[test]))])
        print(f"seed={seed}: projection head ablation done", flush=True)
    write_csv("projection_head.csv",
              ["seed", "head", "labeled_fraction", "validation_accuracy",
               "test_accuracy"], rows)


def main():
    for folder in ("results", "checkpoints", "figures"):
        (ROOT / folder).mkdir(exist_ok=True)

    x, y, train, val, test = split_data()
    np.savez_compressed(ROOT / "results" / "split_indices.npz",
                        train=train, validation=val, test=test)

    run_main_experiments(x, y, train, val, test)
    run_head_ablation(x, y, train, val, test)

    metadata = {
        "dataset": "sklearn digits", "n_samples": len(y),
        "split": [len(train), len(val), len(test)], "seeds": SEEDS,
        "fractions": FRACTIONS, "policies": POLICIES,
        "projection_heads": HEADS, "head_ablation_policy": HEAD_POLICY,
        "ssl_epochs": SSL_EPOCHS, "supervised_epochs": SUP_EPOCHS,
        "max_batch": BATCH, "temperature": TEMP, "lr": LR,
        "python": platform.python_version(), "numpy": np.__version__,
        "sklearn": sklearn.__version__, "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "blas_threads": 1,
    }
    (ROOT / "results" / "config.json").write_text(
        json.dumps(metadata, indent=2) + "\n")
    print("All experiments complete.", flush=True)


if __name__ == "__main__":
    main()
