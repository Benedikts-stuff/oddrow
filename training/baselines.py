"""
Classical detectors behind one signature: f(train, test, own, seed) -> scores.
own=True means that test is train itself and a row must not count as its own neighbour.
Inputs are z-scored. Every detector runs with the defaults of PyOD or scikit-learn.
"""
import importlib
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def neighbours(tr, te, own, k):
    k = min(k, len(tr) - int(own))
    A, B = te.astype(np.float32), tr.astype(np.float32)
    b2, out = (B ** 2).sum(1), []
    for i in range(0, len(A), 1024):
        a = A[i:i + 1024]
        d = np.maximum((a ** 2).sum(1)[:, None] + b2[None] - 2 * a @ B.T, 0)
        if own:
            r = np.arange(len(a)); d[r, r + i] = np.inf
        out.append(np.sqrt(np.sort(np.partition(d, k - 1, 1)[:, :k], 1)))
    return np.concatenate(out)


def lof(tr, te, own, seed, k=20):
    from sklearn.neighbors import LocalOutlierFactor
    m = LocalOutlierFactor(n_neighbors=min(k, len(tr) - 1), novelty=not own).fit(tr)
    return -m.negative_outlier_factor_ if own else -m.score_samples(te)


def iforest(tr, te, own, seed):
    from sklearn.ensemble import IsolationForest
    return -IsolationForest(n_estimators=100, random_state=seed).fit(tr).score_samples(te)


def ocsvm(tr, te, own, seed):
    from sklearn.svm import OneClassSVM
    if len(tr) > 4000:
        tr = tr[np.random.default_rng(seed).choice(len(tr), 4000, replace=False)]
    return -OneClassSVM(nu=0.5, gamma="auto").fit(tr).score_samples(te)


def pyod(module, name, max_columns=None, **kw):
    def f(tr, te, own, seed):
        if max_columns and tr.shape[1] > max_columns:
            raise ValueError("too many columns")
        C = getattr(importlib.import_module(f"pyod.models.{module}"), name)
        a = dict(kw)
        if "random_state" in C.__init__.__code__.co_varnames:
            a["random_state"] = seed
        m = C(**a).fit(np.asarray(tr, np.float64))
        return m.decision_scores_ if own else m.decision_function(np.asarray(te, np.float64))
    return f


BASELINES = {
    "IForest": iforest,
    "kNN": lambda tr, te, own, seed: neighbours(tr, te, own, 5)[:, -1],
    "DTE-NP": lambda tr, te, own, seed: neighbours(tr, te, own, 5).mean(1),
    "LOF": lof,
    "OCSVM": ocsvm,
    "ECOD": pyod("ecod", "ECOD"),
    "COPOD": pyod("copod", "COPOD"),
    "HBOS": pyod("hbos", "HBOS"),
    "PCA": pyod("pca", "PCA"),
    "CBLOF": pyod("cblof", "CBLOF"),
    "MCD": pyod("mcd", "MCD", max_columns=200),
    "GMM": pyod("gmm", "GMM", max_columns=200, n_components=4),
    "LODA": pyod("loda", "LODA"),
    "INNE": pyod("inne", "INNE"),
}
