"""scikit-learn interface: a drop-in replacement for sklearn.ensemble.IsolationForest."""
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array, check_is_fitted, validate_data

from .model import OddRowNet
from .scoring import Reference

REPO = "BNENGL/oddrow"           # Hugging Face repository with config.json and model.safetensors


@lru_cache(maxsize=4)
def load_model(source=REPO, device="cpu"):
    """Network from a local folder or, on first use, from the Hugging Face Hub."""
    from safetensors.torch import load_file
    if os.path.isdir(source):
        path = lambda f: os.path.join(source, f)
    else:
        from huggingface_hub import hf_hub_download
        path = lambda f: hf_hub_download(source, f)
    with open(path("config.json")) as f:
        net = OddRowNet(**json.load(f)["network"])
    net.load_state_dict(load_file(path("model.safetensors")))
    return net.float().eval().requires_grad_(False).to(device)


# ------------------------------------------------- any table -> one number per cell
def _is_text(s):
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
                or pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s))


def _numbers(s, kind):
    """Column as float64, missing values as NaN."""
    if kind == "date":
        s = pd.to_datetime(s, errors="coerce", utc=True, format="ISO8601" if _is_text(s) else None)
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
        zero = pd.Timestamp(0, tz=s.dt.tz) if pd.api.types.is_datetime64_any_dtype(s) else pd.Timedelta(0)
        return ((s - zero) / pd.Timedelta(seconds=1)).to_numpy(np.float64, na_value=np.nan)
    return pd.to_numeric(s, errors="coerce").to_numpy(np.float64, na_value=np.nan)


def _learn_column(s):
    kind = "number"
    if _is_text(s):
        known = s.notna()
        if known.any() and pd.to_numeric(s[known], errors="coerce").notna().all():
            pass
        elif known.any() and pd.to_datetime(s[known].astype(str), errors="coerce", utc=True,
                                            format="ISO8601").notna().all():
            kind = "date"
        else:                    # rank by frequency; with many values only the frequency itself
            n = s.astype(str).value_counts()
            code = np.arange(len(n), dtype=float) if len(n) <= 30 else -np.log(n.to_numpy() / len(s))
            return "text", dict(zip(n.index, code)), float(len(n) if len(n) <= 30 else np.log(2 * len(s)))
    v = _numbers(s, kind)
    return kind, float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else 0.0, None


def _apply_column(s, rule):
    kind, a, b = rule
    if kind == "text":           # a value never seen before is rarer than all others
        return s.astype(str).map(a).fillna(b).to_numpy(np.float64)
    v = _numbers(s, kind)
    return np.where(np.isfinite(v), v, a)


class OddRow(OutlierMixin, BaseEstimator):
    """
    Find unusual rows in any table with a small pretrained network. No training, no tuning.

    Parameters
    ----------
    contamination : "auto" or float in (0, 0.5]
        Share of rows that `predict` flags in the fitted table. "auto" uses a fixed score.
    context : int
        Number of rows the network compares with at a time. Larger tables are sampled.
    bags : int
        Number of such samples that are averaged, only used for larger tables.
    device : "auto", "cpu", "cuda", ...
    model : str
        Hugging Face repository or local folder with config.json and model.safetensors.
    n_estimators, max_samples, max_features, bootstrap, n_jobs, verbose, warm_start
        Accepted and ignored, so that existing IsolationForest calls keep working.

    Attributes
    ----------
    offset_ : float
        `decision_function(X) = score_samples(X) - offset_`, negative means outlier.
    """

    def __init__(self, *, contamination="auto", context=1024, bags=1, device="auto", random_state=None, model=REPO,
                 n_estimators=None, max_samples=None, max_features=None, bootstrap=None, n_jobs=None, verbose=None,
                 warm_start=None):
        self.contamination = contamination
        self.context = context
        self.bags = bags
        self.device = device
        self.random_state = random_state
        self.model = model
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.warm_start = warm_start

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        return tags

    # ------------------------------------------------------------------ input
    def _encode(self, X, reset=False):
        if not isinstance(X, pd.DataFrame):
            A = X if hasattr(X, "dtype") else np.asarray(X)
            if A.dtype.kind not in "OUS":
                X = check_array(X, ensure_all_finite="allow-nan", dtype=np.float64, ensure_min_samples=2 if reset else 1)
        if hasattr(X, "shape") and len(X.shape) != 2 or not hasattr(X, "shape"):
            X = check_array(X, dtype=None, ensure_all_finite="allow-nan")
        validate_data(self, X, reset=reset, skip_check_array=True)
        if len(X) < (2 if reset else 1) or X.shape[1] < 1:
            raise ValueError(f"Found array with {len(X)} sample(s) and {X.shape[1]} feature(s) (shape={X.shape}) "
                             "while a minimum of 2 samples and 1 feature is required.")
        D = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        cols = [D.iloc[:, j] for j in range(D.shape[1])]
        if reset:
            self._rules = [_learn_column(s) for s in cols]
        V = np.stack([_apply_column(s, r) for s, r in zip(cols, self._rules)], 1)
        if reset:                # double precision matters for time stamps
            sd = V.std(0)
            self._centre, self._scale = V.mean(0), np.where(sd > 0, sd, 1.0)
        return np.clip((V - self._centre) / self._scale, -1e6, 1e6).astype(np.float32)

    def _hints(self, y, n):
        if y is None:
            return np.zeros(n, np.int64)
        y = np.asarray(y).ravel()
        if len(y) != n:
            raise ValueError(f"X has {n} rows, y has {len(y)}")
        if not np.isin(y, (-1, 0, 1)).all() or (set(np.unique(y)) == {0, 1}):
            raise ValueError("y marks what is known about each row: -1 outlier, 1 normal, 0 unknown "
                             "(the convention of predict). For 0/1 labels with 1 = outlier pass -y.")
        return np.where(y == -1, 2, y).astype(np.int64)

    # ------------------------------------------------------------------ scoring
    def _logits(self, rows=None, new=None):
        """Raw network output. rows: which fitted rows to compare with; new: rows to score (None: the fitted ones)."""
        dev = self.device if self.device != "auto" else "cuda" if torch.cuda.is_available() else "cpu"
        how = self.model, dev, self.context, self.bags
        if rows is not None:
            return Reference(load_model(self.model, dev), self._X[rows], self._hint[rows], *how[2:], self._seed).score(new)
        if self._cache.get("how") != how:
            self._cache["reference"] = Reference(load_model(self.model, dev), self._X, self._hint, *how[2:], self._seed)
            self._cache["how"] = how
        return self._cache["reference"].score(new)

    def _own(self):
        """
        Scores of the fitted rows, computed when first needed: whoever fits clean data only wants to score new rows.
        A fitted row must not be its own neighbour. Labelled rows are scored as if they were new, against all others.
        """
        if "scores" not in self._cache:
            X, known = self._X, np.where(self._hint > 0)[0]
            l = self._logits() if len(known) < len(X) else np.zeros(len(X))
            if len(known) > 1:
                for part in np.array_split(np.random.default_rng(self._seed).permutation(known), 2):
                    l[part] = self._logits(np.setdiff1d(np.arange(len(X)), part), X[part])
            same = pd.Series(l).groupby(self._keys)
            self._cache["scores"] = -same.transform("mean").to_numpy()
        return self._cache["scores"]

    def __getstate__(self):          # the processed reference may live on a GPU and is quickly rebuilt
        s = super().__getstate__()
        return {**s, "_cache": {k: v for k, v in s["_cache"].items() if k == "scores"}} if "_cache" in s else s

    def fit(self, X, y=None):
        """
        X : table, array or DataFrame with numbers, texts, dates and gaps.
        y : optional knowledge about the rows: -1 known outlier, 1 known normal, 0 unknown.
            All ones means clean reference data without any outliers.
        """
        if self.contamination != "auto" and not 0 < self.contamination <= 0.5:
            raise ValueError(f"contamination must be 'auto' or in (0, 0.5], got {self.contamination}")
        X = self._encode(X, reset=True)
        self._hint = self._hints(y, len(X))
        self._seed = int(check_random_state(self.random_state).randint(2 ** 31 - 1))
        self._X, self._cache = X, {}         # results that later calls fill in and reuse
        self._rows = {}          # equal rows share one number, that of their first occurrence
        self._keys = np.array([self._rows.setdefault(bytes(x), i) for i, x in enumerate(X)])
        if self.contamination == "auto":
            self.offset_ = -0.5  # best F1 on the development tables, estimating the share per table was no better
        else:
            self.offset_ = float(np.percentile(self._own(), 100 * self.contamination))
        return self

    def score_samples(self, X):
        """The lower, the more unusual, as in IsolationForest."""
        check_is_fitted(self)
        X = self._encode(X)
        at = np.array([self._rows.get(bytes(x), -1) for x in X])
        new, s = at < 0, np.empty(len(X))
        if new.any():
            s[new] = -self._logits(None, X[new])
        if not new.all():
            s[~new] = self._own()[at[~new]]
        return s

    def decision_function(self, X):
        """Negative for outliers, positive for normal rows."""
        return self.score_samples(X) - self.offset_

    def predict(self, X):
        """-1 for outliers, 1 for normal rows."""
        return np.where(self.decision_function(X) < 0, -1, 1)

    def fit_predict(self, X, y=None):
        return np.where(self.fit(X, y)._own() < self.offset_, -1, 1)

    # ------------------------------------------------------------------ explanation
    def explain(self, X):
        """
        Which columns make a row unusual? Each cell is replaced by the value that is
        typical for otherwise similar rows. The number returned is how much less
        unusual the row becomes. Large positive values are the reason for the alarm.
        Returns the shape of X. Cost grows with rows times columns: pass only the rows in question.
        """
        check_is_fitted(self)
        index, cols = getattr(X, "index", None), getattr(X, "columns", None)
        Q = self._encode(X)
        n, d = self._X.shape
        out, step = np.empty((len(Q), d)), max(1, n // 20)
        r = np.random.default_rng(self._seed)
        for a in range(0, len(Q), step):         # the rows in question must not vouch for themselves
            q = Q[a:a + step]
            mine = set(map(bytes, q))
            rest = np.array([i for i, x in enumerate(self._X) if bytes(x) not in mine])
            if len(rest) < 2:
                raise ValueError("explain needs fitted rows that differ from the rows in question")
            some = rest[self._hint[rest] != 2]
            some = r.choice(some, min(len(some), 2048), replace=False)
            C = self._X[some]
            new = np.repeat(q[:, None], d + 1, 1)
            for i, x in enumerate(q):
                D = np.minimum(np.abs(C - x), 3)
                D = D.sum(1, keepdims=True) - D                              # distance without column j
                k = min(11, len(C))
                near = np.argpartition(D, k - 1, 0)[:k]
                new[i, np.arange(1, d + 1), np.arange(d)] = np.sort(np.take_along_axis(C, near, 0), 0)[k // 2]
            l = self._logits(rest if len(rest) < n else None, new.reshape(-1, d)).reshape(-1, d + 1)
            out[a:a + step] = l[:, :1] - l[:, 1:]
        return out if cols is None else pd.DataFrame(out, index=index, columns=cols)
