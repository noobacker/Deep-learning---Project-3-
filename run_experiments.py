"""Small-scale SimCLR study on sklearn digits, implemented in NumPy.
Run from the repository root: python run_experiments.py
"""
import os
# Keep BLAS threads bounded for consistent CPU performance.
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import csv
import json
import platform
import time
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
SEEDS = (11, 22, 33)
FRACTIONS = (.10, .25, .50, 1.)
POLICIES = ("noise", "shift_noise", "shift_noise_mask")
SSL_EPOCHS = 100
SUP_EPOCHS = 100
BATCH = 128
TEMP = .2
LR = .001

def init_weights(rng, dims):
    """He initialization for ReLU layers; zero biases."""
    return {k: v for i, (d, h) in enumerate(zip(dims, dims[1:]))
            for k, v in ((f"W{i}", (rng.standard_normal((d, h))*np.sqrt(2/d)).astype(np.float32)),
                         (f"b{i}", np.zeros(h, dtype=np.float32)))}

def forward(x, params, depth):
    """Return output of linear final layer and inputs/preactivations for backprop."""
    cache = []
    for i in range(depth):
        a = x @ params[f"W{i}"] + params[f"b{i}"]
        cache.append((x, a))
        x = np.maximum(a, 0) if i < depth-1 else a
    return x, cache

def backward(g, params, cache):
    grads = {}
    for i in reversed(range(len(cache))):
        x, a = cache[i]
        if i < len(cache)-1:
            g = g * (a > 0)
        grads[f"W{i}"] = x.T @ g
        grads[f"b{i}"] = g.sum(axis=0)
        g = g @ params[f"W{i}"].T
    return g, grads

class Adam:
    def __init__(self, *param_groups):
        self.groups = param_groups
        self.m = [{k: np.zeros_like(v) for k, v in p.items()} for p in param_groups]
        self.v = [{k: np.zeros_like(v) for k, v in p.items()} for p in param_groups]
        self.step = 0
    def update(self, *grads):
        self.step += 1
        t = self.step
        for p, m, v, g in zip(self.groups, self.m, self.v, grads):
            for k in p:
                m[k] = .9*m[k] + .1*g[k]
                v[k] = .999*v[k] + .001*g[k]**2
                p[k] -= LR*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)

def augment(x, policy, rng):
    """Independent digit views. Shifts pad with zeros, never wrap around."""
    a = x.reshape(-1, 8, 8).copy()
    n = len(a)
    if policy in ("shift_noise", "shift_noise_mask"):
        dy = rng.integers(-1, 2, n); dx = rng.integers(-1, 2, n)
        padded = np.pad(a, ((0,0),(1,1),(1,1)))
        rr = np.arange(8)[None,:,None]+1-dy[:,None,None]
        cc = np.arange(8)[None,None,:]+1-dx[:,None,None]
        a = padded[np.arange(n)[:,None,None], rr, cc]
    a += rng.normal(0, .08, a.shape).astype(np.float32)
    if policy == "shift_noise_mask":
        # Randomly erase a small 2x2 local patch.
        rr = rng.integers(0, 7, n)
        cc = rng.integers(0, 7, n)
        for r in (0, 1):
            for c in (0, 1):
                a[np.arange(n), rr+r, cc+c] = 0
    return np.clip(a, 0, 1).reshape(n, 64)

def contrastive(z, temperature=TEMP):
    """Symmetric NT-Xent on two concatenated views; derivative w.r.t. raw z."""
    norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    u = z/norms
    n = len(u)
    partners = (np.arange(n)+n//2)%n
    s = (u @ u.T)/temperature
    np.fill_diagonal(s, -np.inf)
    s -= s.max(axis=1, keepdims=True)
    ex = np.exp(s)
    prob = ex/ex.sum(axis=1, keepdims=True)
    loss = -np.mean(np.log(np.maximum(prob[np.arange(n), partners], 1e-30)))
    prob[np.arange(n), partners] -= 1
    ds = prob/n
    du = (ds+ds.T)@u/temperature
    dz = (du-u*np.sum(du*u, axis=1, keepdims=True))/norms
    return float(loss), dz

def cross_entropy(logits, y):
    a = logits-logits.max(axis=1, keepdims=True)
    p = np.exp(a); p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-30)).mean()
    p[np.arange(len(y)), y] -= 1
    return float(loss), p/len(y)

def split_data():
    data = load_digits()
    x = data.data.astype(np.float32)/16
    y = data.target.astype(int)
    indices = np.arange(len(y))
    tr, rest = train_test_split(indices, test_size=.4, random_state=2026, stratify=y)
    va, te = train_test_split(rest, test_size=.5, random_state=2026, stratify=y[rest])
    return x, y, tr, va, te

def subset_order(y, train, seed):
    rng = np.random.default_rng(seed+1000)
    return [rng.permutation(train[y[train]==i]) for i in range(10)]

def get_subset(order, fraction):
    return np.concatenate([v[:max(1, round(len(v)*fraction))] for v in order])

def fit_ssl(x, tr, seed, policy, history):
    rng = np.random.default_rng(seed)
    enc = init_weights(rng, (64,128,64))
    proj = init_weights(rng, (64,64,32))
    opt = Adam(enc, proj)
    start = time.perf_counter()
    for epoch in range(1, SSL_EPOCHS+1):
        batches = np.array_split(rng.permutation(tr), int(np.ceil(len(tr)/BATCH)))
        losses = []
        for idx in batches:
            views = np.concatenate([augment(x[idx], policy, rng), augment(x[idx], policy, rng)])
            h, ec = forward(views, enc, 2)
            z, pc = forward(h, proj, 2)
            loss, dz = contrastive(z)
            dh, pg = backward(dz, proj, pc)
            _, eg = backward(dh, enc, ec)
            opt.update(eg, pg)
            losses.append(loss)
        history.append([seed, policy, epoch, float(np.mean(losses))])
    seconds = time.perf_counter()-start
    np.savez_compressed(ROOT/"checkpoints"/f"ssl_{policy}_{seed}.npz",
                        **{f"encoder_{k}":v for k,v in enc.items()},
                        **{f"projector_{k}":v for k,v in proj.items()})
    return enc, seconds

def fit_supervised(x, y, idx, seed, policy):
    rng = np.random.default_rng(seed)
    enc = init_weights(rng, (64,128,64))
    head = init_weights(rng, (64,10))
    opt = Adam(enc, head)
    for _ in range(SUP_EPOCHS):
        for ids in np.array_split(rng.permutation(idx), int(np.ceil(len(idx)/BATCH))):
            views = augment(x[ids], policy, rng)
            h, ec = forward(views, enc, 2)
            logits, hc = forward(h, head, 1)
            _, dl = cross_entropy(logits, y[ids])
            dh, hg = backward(dl, head, hc)
            _, eg = backward(dh, enc, ec)
            opt.update(eg, hg)
    return enc, head

def write_csv(name, header, rows):
    with (ROOT/"results"/name).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

def main():
    for folder in ("results", "checkpoints", "figures"):
        (ROOT/folder).mkdir(exist_ok=True)
    x,y,tr,va,te = split_data()
    np.savez_compressed(ROOT/"results"/"split_indices.npz", train=tr, validation=va, test=te)
    rows, predictions, history, times = [], [], [], []
    for seed in SEEDS:
        order = subset_order(y,tr,seed)
        rng = np.random.default_rng(seed)
        random_enc = init_weights(rng,(64,128,64))
        encoders = {"random_frozen":random_enc}
        for policy in POLICIES:
            enc, duration = fit_ssl(x,tr,seed,policy,history)
            encoders[f"ssl_{policy}"] = enc
            times.append([seed,f"ssl_{policy}",duration])
            print(f"seed={seed}: {policy} pretraining {duration:.1f}s",flush=True)
        features = {name:forward(x,enc,2)[0] for name,enc in encoders.items()}
        for fraction in FRACTIONS:
            idx = get_subset(order,fraction)
            np.save(ROOT/"results"/f"labels_{seed}_{int(fraction*100)}.npy",idx)
            def record(name, pva, pte, elapsed):
                rows.append([seed,name,fraction,len(idx),accuracy_score(y[va],pva),
                             accuracy_score(y[te],pte),f1_score(y[te],pte,average="macro"),elapsed])
                predictions.extend([seed,name,fraction,int(i),int(y[i]),int(p)] for i,p in zip(te,pte))
            for name,h in features.items():
                start = time.perf_counter()
                model = LogisticRegression(C=1.0, max_iter=1500, solver="lbfgs")
                model.fit(h[idx],y[idx])
                record(name,model.predict(h[va]),model.predict(h[te]),time.perf_counter()-start)
                np.savez_compressed(ROOT/"checkpoints"/f"{name}_probe_{seed}_{int(fraction*100)}.npz",
                                    coef=model.coef_,intercept=model.intercept_,classes=model.classes_,
                                    **({f"encoder_{k}":v for k,v in random_enc.items()} if name=="random_frozen" else {}))
            for policy in ("noise", "shift_noise_mask"):
                start = time.perf_counter()
                enc,head = fit_supervised(x,y,idx,seed,policy)
                def predict(ids):
                    return forward(forward(x[ids],enc,2)[0],head,1)[0].argmax(axis=1)
                name=f"supervised_{policy}"
                record(name,predict(va),predict(te),time.perf_counter()-start)
                np.savez_compressed(ROOT/"checkpoints"/f"{name}_{seed}_{int(fraction*100)}.npz",
                                    **{f"encoder_{k}":v for k,v in enc.items()},
                                    **{f"head_{k}":v for k,v in head.items()})
        write_csv("metrics.csv",["seed","method","labeled_fraction","n_labels","validation_accuracy","test_accuracy","test_macro_f1","fit_seconds"],rows)
        write_csv("predictions.csv",["seed","method","labeled_fraction","sample_index","true","predicted"],predictions)
        write_csv("ssl_history.csv",["seed","policy","epoch","loss"],history)
        write_csv("pretraining_times.csv",["seed","method","seconds"],times)
    metadata = {"dataset":"sklearn digits","n_samples":len(y),"split":[len(tr),len(va),len(te)],
                "seeds":SEEDS,"fractions":FRACTIONS,"policies":POLICIES,"ssl_epochs":SSL_EPOCHS,
                "supervised_epochs":SUP_EPOCHS,"max_batch":BATCH,"temperature":TEMP,"lr":LR,
                "python":platform.python_version(),"numpy":np.__version__,"sklearn":sklearn.__version__,
                "platform":platform.platform(),"cpu_count":os.cpu_count(),"blas_threads":1}
    (ROOT/"results"/"config.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("All experiments complete.",flush=True)

if __name__ == "__main__":
    main()
