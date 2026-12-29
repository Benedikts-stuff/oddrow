"""scikit-learn interface: a drop-in replacement for sklearn.ensemble.IsolationForest."""
import json
import os
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from numpy.typing import ArrayLike
from safetensors.torch import load_file
from sklearn.base import BaseEstimator, OutlierMixin
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_array, check_is_fitted, validate_data

from .model import OddRowNet
from .scoring import Reference

REPO = "BNENGL/oddrow"           # Hugging Face repository with config.json and model.safetensors


@lru_cache(maxsize=4)
def load_model(source: str = REPO, device: str = "cpu") -> OddRowNet:
    """Network from a local folder or, on first use, from the Hugging Face Hub."""
    def path(name: str) -> str:
        if os.path.isdir(source):
            return os.path.join(source, name)
        return hf_hub_download(source, name)

    with open(path("config.json")) as f:
        net = OddRowNet(**json.load(f)["network"])
    net.load_state_dict(load_file(path("model.safetensors")))
    return net.float().eval().requires_grad_(False).to(device)


# ----------------------------------------------------- any table -> one number per cell
MAX_CODES = 30                   # text columns with more values are described by frequency


def _is_text(column: pd.Series) -> bool:
    types = pd.api.types
    return not (types.is_numeric_dtype(column) or types.is_bool_dtype(column)
                or types.is_datetime64_any_dtype(column) or types.is_timedelta64_dtype(column))


def _parse_dates(column: pd.Series) -> pd.Series:
    """Dates in UTC, unreadable ones as NaT. Texts have to be in ISO format."""
    layout = "ISO8601" if _is_text(column) else None
    return pd.to_datetime(column, errors="coerce", utc=True, format=layout)


def _numbers(column: pd.Series, kind: str) -> np.ndarray:
    """Column as float64, dates and durations in seconds, missing values as NaN."""
    if kind == "date":
        column = _parse_dates(column)
    if pd.api.types.is_datetime64_any_dtype(column):
        column = column - pd.Timestamp(0, tz=column.dt.tz)
    if pd.api.types.is_timedelta64_dtype(column):
        return (column / pd.Timedelta(seconds=1)).to_numpy(np.float64, na_value=np.nan)
    return pd.to_numeric(column, errors="coerce").to_numpy(np.float64, na_value=np.nan)


def _text_kind(column: pd.Series) -> str:
    """Do the texts of a column stand for numbers, for dates or for themselves?"""
    known = column[column.notna()]
    if known.empty:
        return "text"
    if pd.to_numeric(known, errors="coerce").notna().all():
        return "number"
    if _parse_dates(known.astype(str)).notna().all():
        return "date"
    return "text"


def _learn_column(column: pd.Series) -> tuple[str, Any, float | None]:
    """
    How to turn a column into numbers: (kind, value, unseen).

    "number" and "date": value replaces what is missing.
    "text": value maps each text to a number, texts that are not in it get the number unseen,
    which stands for rarer than all others.
    """
    kind = _text_kind(column) if _is_text(column) else "number"
    if kind == "text":
        counts = column.astype(str).value_counts()
        if len(counts) <= MAX_CODES:                          # rank by frequency
            codes = np.arange(len(counts), dtype=float)
            unseen = len(counts)
        else:                                                 # only the frequency itself
            codes = -np.log(counts.to_numpy() / len(column))
            unseen = np.log(2 * len(column))
        return kind, dict(zip(counts.index, codes)), float(unseen)
    values = _numbers(column, kind)
    values = values[np.isfinite(values)]
    return kind, float(np.median(values)) if len(values) else 0.0, None


def _apply_column(column: pd.Series, rule: tuple[str, Any, float | None]) -> np.ndarray:
    kind, value, unseen = rule
    if kind == "text":
        return column.astype(str).map(value).fillna(unseen).to_numpy(np.float64)
    numbers = _numbers(column, kind)
    return np.where(np.isfinite(numbers), numbers, value)


def _typical_values(row: np.ndarray, others: np.ndarray, neighbours: int = 11) -> np.ndarray:
    """For each column: its median among the rows that are closest in all other columns."""
    distance = np.minimum(np.abs(others - row), 3)
    distance = distance.sum(1, keepdims=True) - distance      # column j: distance without column j
    k = min(neighbours, len(others))
    nearest = np.argpartition(distance, k - 1, 0)[:k]
    return np.sort(np.take_along_axis(others, nearest, 0), 0)[k // 2]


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

    def __init__(self, *, contamination: float | str = "auto", context: int = 1024, bags: int = 1,
                 device: str = "auto", random_state: Any = None, model: str = REPO,
                 n_estimators: Any = None, max_samples: Any = None, max_features: Any = None,
                 bootstrap: Any = None, n_jobs: Any = None, verbose: Any = None,
                 warm_start: Any = None):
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
        """Tell scikit-learn that gaps and texts are fine."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.input_tags.categorical = True
        tags.input_tags.string = True
        return tags

    def __getstate__(self) -> dict:
        """Leave out the processed reference: it may live on a GPU and is quickly rebuilt."""
        state = super().__getstate__()
        if "_cache" in state:
            state = {**state, "_cache": {k: v for k, v in state["_cache"].items() if k == "scores"}}
        return state

    # ------------------------------------------------------------------ input
    def _check(self, X: ArrayLike, reset: bool) -> pd.DataFrame:
        """Validate the table. reset: this is the fitted one, later ones have to match it."""
        if not isinstance(X, pd.DataFrame):
            array = X if hasattr(X, "dtype") else np.asarray(X)
            if array.dtype.kind not in "OUS":                 # neither objects nor texts
                X = check_array(X, ensure_all_finite="allow-nan", dtype=np.float64,
                                ensure_min_samples=2 if reset else 1)
        if len(getattr(X, "shape", ())) != 2:
            X = check_array(X, dtype=None, ensure_all_finite="allow-nan")
        validate_data(self, X, reset=reset, skip_check_array=True)
        if len(X) < (2 if reset else 1) or X.shape[1] < 1:
            raise ValueError(f"Found array with {len(X)} sample(s) and {X.shape[1]} feature(s) "
                             f"(shape={X.shape}) while a minimum of 2 samples "
                             "and 1 feature is required.")
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)

    def _encode(self, X: ArrayLike, reset: bool = False) -> np.ndarray:
        """Any table -> standardised float32 numbers. reset: learn how from this table."""
        X = self._check(X, reset)
        columns = [X.iloc[:, j] for j in range(X.shape[1])]
        if reset:
            self._rules = [_learn_column(column) for column in columns]
        values = np.stack([_apply_column(*pair) for pair in zip(columns, self._rules)], 1)
        if reset:
            std = values.std(0)
            self._centre, self._scale = values.mean(0), np.where(std > 0, std, 1.0)
        # standardise before the step to float32, which is too coarse for time stamps
        return np.clip((values - self._centre) / self._scale, -1e6, 1e6).astype(np.float32)

    @staticmethod
    def _hints(y: ArrayLike | None, n: int) -> np.ndarray:
        """Labels for the network: 0 unknown, 1 known normal, 2 known outlier."""
        if y is None:
            return np.zeros(n, np.int64)
        y = np.asarray(y).ravel()
        if len(y) != n:
            raise ValueError(f"X has {n} rows, y has {len(y)}")
        if not np.isin(y, (-1, 0, 1)).all() or set(np.unique(y)) == {0, 1}:
            raise ValueError("y marks what is known about each row: -1 outlier, 1 normal, "
                             "0 unknown (the convention of predict). "
                             "For 0/1 labels with 1 = outlier pass -y.")
        return np.where(y == -1, 2, y).astype(np.int64)

    # ------------------------------------------------------------------ scoring
    def _reference(self, rows: np.ndarray | None = None) -> Reference:
        """The fitted rows, processed by the network. rows: only these, None: all."""
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        settings = self.model, device, self.context, self.bags
        everything = rows is None
        if everything and self._cache.get("settings") == settings:
            return self._cache["reference"]
        rows = slice(None) if everything else rows
        reference = Reference(load_model(self.model, device), self._X[rows], self._hint[rows],
                              self.context, self.bags, self._seed)
        if everything:
            self._cache["reference"], self._cache["settings"] = reference, settings
        return reference

    def _own_scores(self) -> np.ndarray:
        """
        Scores of the fitted rows, computed when first needed.

        Whoever fits clean data only wants to score new rows. A fitted row must not be its own
        neighbour. Labelled rows are scored as if they were new: each half against all other rows.
        """
        if "scores" not in self._cache:
            n, labelled = len(self._X), np.where(self._hint > 0)[0]
            logits = self._reference().score() if len(labelled) < n else np.zeros(n)
            if len(labelled) > 1:
                shuffled = np.random.default_rng(self._seed).permutation(labelled)
                for half in np.array_split(shuffled, 2):
                    others = np.setdiff1d(np.arange(n), half)
                    logits[half] = self._reference(others).score(self._X[half])
            equal_rows = pd.Series(logits).groupby(self._keys)
            self._cache["scores"] = -equal_rows.transform("mean").to_numpy()
        return self._cache["scores"]

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> "OddRow":
        """
        Remember the rows to compare with. The network itself is not trained.

        X : table, array or DataFrame with numbers, texts, dates and gaps.
        y : optional knowledge about the rows: -1 known outlier, 1 known normal, 0 unknown.
            All ones means clean reference data without any outliers.
        """
        if self.contamination != "auto" and not 0 < self.contamination <= 0.5:
            raise ValueError("contamination must be 'auto' or in (0, 0.5], "
                             f"got {self.contamination}")
        X = self._encode(X, reset=True)
        self._hint = self._hints(y, len(X))
        self._seed = int(check_random_state(self.random_state).randint(2 ** 31 - 1))
        self._X = X
        self._cache = {}         # results that later calls fill in and reuse
        self._rows = {}          # equal rows share one score, that of their first occurrence
        first = [self._rows.setdefault(row.tobytes(), i) for i, row in enumerate(X)]
        self._keys = np.array(first)
        if self.contamination == "auto":
            # best F1 on the development tables, estimating the share per table was no better
            self.offset_ = -0.5
        else:
            self.offset_ = float(np.percentile(self._own_scores(), 100 * self.contamination))
        return self

    def score_samples(self, X: ArrayLike) -> np.ndarray:
        """The lower, the more unusual, as in IsolationForest."""
        check_is_fitted(self)
        X = self._encode(X)
        fitted = np.array([self._rows.get(row.tobytes(), -1) for row in X])
        new = fitted < 0
        scores = np.empty(len(X))
        if new.any():
            scores[new] = -self._reference().score(X[new])
        if not new.all():
            scores[~new] = self._own_scores()[fitted[~new]]
        return scores

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        """Negative for outliers, positive for normal rows."""
        return self.score_samples(X) - self.offset_

    def predict(self, X: ArrayLike) -> np.ndarray:
        """-1 for outliers, 1 for normal rows."""
        return np.where(self.decision_function(X) < 0, -1, 1)

    def fit_predict(self, X: ArrayLike, y: ArrayLike | None = None) -> np.ndarray:
        """Fit X and return -1 for its outliers, 1 for its normal rows."""
        return np.where(self.fit(X, y)._own_scores() < self.offset_, -1, 1)

    # ------------------------------------------------------------------ explanation
    def explain(self, X: ArrayLike) -> np.ndarray | pd.DataFrame:
        """
        Which columns make a row unusual?

        Each cell is replaced by the value that is typical for otherwise similar rows. The number
        returned is how much less unusual the row becomes. Large positive values are the reason for
        the alarm. Returns the shape of X.

        The cost grows with rows times columns: pass only the rows in question.
        """
        check_is_fitted(self)
        rows = self._encode(X)
        n, d = self._X.shape
        rng = np.random.default_rng(self._seed)
        result, step = np.empty((len(rows), d)), max(1, n // 20)
        for start in range(0, len(rows), step):
            part = rows[start:start + step]
            # the rows in question must not vouch for themselves
            asked = {row.tobytes() for row in part}
            others = np.array([i for i, row in enumerate(self._X) if row.tobytes() not in asked])
            if len(others) < 2:
                raise ValueError("explain needs fitted rows that differ from the rows in question")
            normal = others[self._hint[others] != 2]
            normal = self._X[rng.choice(normal, min(len(normal), 2048), replace=False)]
            # per row: the row itself, then d copies with one cell replaced
            variants = np.repeat(part[:, None], d + 1, 1)
            for i, row in enumerate(part):
                variants[i, np.arange(1, d + 1), np.arange(d)] = _typical_values(row, normal)
            reference = self._reference(others if len(others) < n else None)
            logits = reference.score(variants.reshape(-1, d)).reshape(-1, d + 1)
            result[start:start + step] = logits[:, :1] - logits[:, 1:]
        if not hasattr(X, "columns"):
            return result
        return pd.DataFrame(result, index=getattr(X, "index", None), columns=X.columns)
