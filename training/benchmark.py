"""
Measure a checkpoint on public outlier-detection suites, next to 14 classical detectors.

    python benchmark.py BNENGL/oddrow --suite adbench          the released weights, or a checkpoint of train.py:
    python benchmark.py runs/base/best.pt --suite adbench      (downloads ~600 MB from GitHub)
    python benchmark.py runs/base/best.pt --suite oddbench     (downloads 0.5 GB from Hugging Face)
    python benchmark.py runs/base/best.pt --suite ovrbench     (downloads 2.2 GB from Hugging Face)
    python benchmark.py runs/base/best.pt --suite all          (all three plus a joint report)
    python benchmark.py --suite all                            (no checkpoint: only fills the cache below)

Settings
    unsup      one contaminated table, no labels, every row is scored
    clean      half of the normal rows as reference, random split
    published  like clean, but the way published ADBench numbers are usually produced:
               tables below 1000 rows are filled up with copies, the split is not shuffled

All methods see exactly the same rows, at most 10,000 rows and 20 million cells per
table (redrawn for every seed), because some detectors need quadratic time. Results of the classical detectors are
cached in benchmarks/, so a second checkpoint only costs the time of the network.
These suites are TEST data: choose models on dev.npz and val.npz, not here.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // 2)))
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from baselines import BASELINES

BENCH = f"{HERE}/benchmarks"
COLUMNS = ["dataset", "file", "seed", "method", "auroc", "auprc", "seconds", "ok"]


# ---------------------------------------------------------------- metrics
def auroc(y, s):
    y = np.asarray(y).astype(bool); a, b = y.sum(), (~y).sum()
    s = np.nan_to_num(np.asarray(s, np.float64), nan=-1e30, posinf=1e30, neginf=-1e30)
    return (rankdata(s)[y].sum() - a * (a + 1) / 2) / (a * b) if a and b else np.nan


def auprc(y, s):
    from sklearn.metrics import average_precision_score
    return average_precision_score(y, np.nan_to_num(np.asarray(s, np.float64), nan=-1e30, posinf=1e30, neginf=-1e30))


# ------------------------------------------------------------------- data
def files(suite):
    """-> list of (dataset, file); several files of one dataset are averaged."""
    if suite == "adbench":
        root = f"{BENCH}/ADBench"
        if not os.path.exists(root):
            subprocess.check_call(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                                   "https://github.com/Minqi824/ADBench.git", root])
            subprocess.check_call(["git", "-C", root, "sparse-checkout", "set", "adbench/datasets/Classical",
                                   "adbench/datasets/CV_by_ResNet18", "adbench/datasets/NLP_by_BERT"])
        out = []
        for f in sorted(glob.glob(f"{root}/adbench/datasets/*/*.npz"), key=lambda f: ("/Classical/" not in f, f)):
            n = re.sub(r"^\d+_", "", os.path.basename(f)[:-4])
            out.append(((n if "/Classical/" in f else n.split("_")[0]).lower(), f))
        return out
    from huggingface_hub import snapshot_download
    repo = {"oddbench": "OddBench", "ovrbench": "OvRBench"}[suite]
    p = snapshot_download(f"MacrOData-CMU/{repo}", repo_type="dataset", allow_patterns=["public/*"])
    return [(os.path.basename(f)[:-4], f) for f in sorted(glob.glob(f"{p}/public/*.npz"))]


def thin(X, y, r):
    """Random rows within the size limit, but never fewer than 10 outliers if there are that many."""
    n, k = len(y), int(min(10000, 2e7 // X.shape[1]))
    if n <= k:
        return X, y
    i = np.sort(r.choice(n, k, replace=False))
    if y[i].sum() < 10:
        p = np.where(y == 1)[0]; p = r.choice(p, min(10, len(p)), replace=False)
        i = np.sort(np.r_[p, r.choice(np.where(y == 0)[0], k - len(p), replace=False)])
    return X[i], y[i]


def case(suite, f, setting, seed):
    """-> reference rows, rows to score (None: the reference rows themselves), labels"""
    z, r = np.load(f), np.random.default_rng(seed)
    if suite != "adbench":                                   # fixed split: train is clean
        tr, te, y = z["train"], z["test"], z["test_labels"].astype(int).ravel()
        if setting == "unsup":
            X, y = thin(np.concatenate([tr, te]), np.r_[np.zeros(len(tr), int), y], r)
            return X.astype(np.float32), None, y
        tr = thin(tr, np.zeros(len(tr), int), r)[0]
        te, y = thin(te, y, r)
        return tr.astype(np.float32), te.astype(np.float32), y
    X, y = z["X"].astype(np.float32), z["y"].astype(int)
    if setting == "published" and len(y) < 1000:
        i = r.choice(len(y), 1000, replace=True); X, y = X[i], y[i]
    else:
        X, y = thin(X, y, r)
    if setting == "unsup":
        return X, None, y
    i = np.where(y == 0)[0]
    i = i if setting == "published" else r.permutation(i)
    k = round(len(i) / 2)
    te = np.r_[i[k:], np.where(y == 1)[0]]
    return X[i[:k]], X[te], y[te]


# -------------------------------------------------------------- detectors
def classical(suite, name, f, setting, seed, methods):
    from threadpoolctl import threadpool_limits
    tr, te, y = case(suite, f, setting, seed)
    m, s = tr.mean(0), tr.std(0); s = np.where(s < 1e-8, 1, s)
    own, A = te is None, (tr - m) / s
    B = A if own else (te - m) / s
    out = []
    with threadpool_limits(1):
        for k in methods:
            t = time.time()
            try:
                v = np.asarray(BASELINES[k](A, B, own, seed)); ok = True
            except Exception:                                # not applicable: counts as guessing
                v, ok = np.zeros(len(y)), False
            out.append(dict(dataset=name, file=os.path.basename(f), seed=seed, method=k, auroc=auroc(y, v),
                            auprc=auprc(y, v), seconds=time.time() - t, ok=ok))
    return out


def network(ckpt, suite, todo, setting, seeds, context, bags):
    import torch
    from oddrow.model import OddRowNet
    from oddrow.scoring import score_rows
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if ckpt.endswith(".pt"):
        c = torch.load(ckpt, map_location=dev, weights_only=True)
        net = OddRowNet(**c["cfg"]).to(dev).eval()
        net.load_state_dict(c["ema"])
    else:
        from oddrow.estimator import load_model
        net = load_model(ckpt, dev)
    out = []
    for seed in range(seeds):
        for name, f in todo:
            tr, te, y = case(suite, f, setting, seed)
            t = time.time()
            v = score_rows(net, tr, te, np.full(len(tr), int(te is not None)), context, bags, seed)
            out.append(dict(dataset=name, file=os.path.basename(f), seed=seed, method="OddRow", auroc=auroc(y, v),
                            auprc=auprc(y, v), seconds=time.time() - t, ok=bool(np.isfinite(v).all())))
    return pd.DataFrame(out)


# ----------------------------------------------------------------- report
def holm(p):
    p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); m = 0
    for i, j in enumerate(o):
        m = max(m, min(1, p[j] * (len(p) - i))); q[j] = m
    return q


def report(D, title, published=False):
    f = lambda c: D.groupby(["dataset", "file", "method"])[c].mean().groupby(["dataset", "method"]).mean().unstack() * 100
    A, P = f("auroc"), f("auprc")
    T = pd.DataFrame({"AUROC": A.mean(), "AUPRC": P.mean(), "rank": A.rank(axis=1, ascending=False).mean()})
    T["failed"] = (~D.ok.astype(bool)).groupby(D.method).sum()
    rest = [m for m in A if m != "OddRow"]
    if len(A) > 5 and rest:
        T.loc[rest, "OddRow better on"] = [f"{(A['OddRow'] > A[m]).mean():.0%}" for m in rest]
        p = [wilcoxon(A["OddRow"], A[m]).pvalue for m in rest]
        T.loc[rest, "p"] = p
        T.loc[rest, "p (Holm)"] = holm(p)
    print(f"\n=== {title}: {len(A)} datasets, {D.seed.nunique()} seed(s). p: two-sided paired Wilcoxon on AUROC")
    print(T.sort_values("AUROC", ascending=False).to_string(float_format=lambda x: f"{x:.4g}", na_rep=""), flush=True)
    ref = f"{os.path.dirname(HERE)}/reference/outformer_auroc.csv"
    if published and os.path.exists(ref):
        R = pd.read_csv(ref); R.index = R.pop("Dataset").str.lower()
        both = [d for d in R.index if d in A.index]
        x = A.loc[both, "OddRow"]
        print(f"--- against numbers published by others, {len(both)} datasets. OddRow {x.mean():.2f}")
        for m in R.loc[both].mean().sort_values(ascending=False).index:
            y = R.loc[both, m].astype(float)
            p = wilcoxon(x, y).pvalue if len(both) > 5 else float("nan")
            print(f"    {m:12s} {y.mean():6.2f} | OddRow better on {(x > y).mean():.0%}, p = {p:.4f}")


def run(a, suite, setting, methods):
    todo = files(suite)[:a.limit or None]
    seeds, t0, D = a.seeds, time.time(), None
    if a.ckpt:
        D = network(a.ckpt, suite, todo, setting, seeds, a.context, a.bags)
        D.to_csv(f"{os.path.dirname(os.path.abspath(a.ckpt)) if a.ckpt.endswith('.pt') else BENCH}/{suite}_{setting}.csv", index=False)
        print(f"{suite} {setting}: network done after {time.time() - t0:.0f}s", flush=True)
    cache = f"{BENCH}/classical_{suite}_{setting}.csv"
    C = pd.read_csv(cache) if os.path.exists(cache) else pd.DataFrame(columns=COLUMNS)
    have = set(zip(C.dataset, C.file, C.seed, C.method))
    jobs = [(n, f, s, [m for m in methods if (n, os.path.basename(f), s, m) not in have])
            for s in range(seeds) for n, f in todo]
    jobs = [j for j in jobs if j[3]]
    if jobs:
        from joblib import Parallel, delayed
        if not os.path.exists(cache):
            C.to_csv(cache, index=False)
        for q in Parallel(a.jobs, batch_size=1, return_as="generator_unordered")(
                delayed(classical)(suite, n, f, setting, s, m) for n, f, s, m in jobs):
            pd.DataFrame(q, columns=COLUMNS).to_csv(cache, mode="a", header=False, index=False)    # survives an abort
        C = pd.read_csv(cache)
        print(f"{suite} {setting}: classical detectors done after {time.time() - t0:.0f}s", flush=True)
    if D is None:
        return None
    names = {os.path.basename(f) for _, f in todo}
    C = C[C.method.isin(methods) & C.file.isin(names) & (C.seed < seeds)]
    D = pd.concat([D, C], ignore_index=True) if len(C) else D
    report(D, f"{suite} {setting}", setting == "published")
    return D.assign(dataset=suite + ":" + D.dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--suite", default="adbench", choices=["adbench", "oddbench", "ovrbench", "all"])
    ap.add_argument("--settings", default="unsup,clean,published")
    ap.add_argument("--baselines", default="all", help="all, none or a list such as IForest,INNE,LODA,kNN")
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--bags", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=-1, help="processes for the classical detectors")
    ap.add_argument("--limit", type=int, default=0, help="only the first N files (tests)")
    a = ap.parse_args()
    os.makedirs(BENCH, exist_ok=True)
    methods = {"all": list(BASELINES), "none": []}.get(a.baselines, [m for m in a.baselines.split(",") if m in BASELINES])
    suites = ["adbench", "oddbench", "ovrbench"] if a.suite == "all" else [a.suite]
    for setting in a.settings.split(","):                    # only ADBench has a "published" variant
        R = [run(a, s, setting, methods) for s in suites if s == "adbench" or setting != "published"]
        if len(R) > 1 and a.ckpt:
            report(pd.concat(R, ignore_index=True), f"all suites together, {setting}")


if __name__ == "__main__":
    main()
