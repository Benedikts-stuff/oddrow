"""pytest -q tests      Runs offline if the weights are in this folder, otherwise they are downloaded once."""
import os
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import parametrize_with_checks

from oddrow import OddRow
from oddrow.estimator import REPO

MODEL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(f"{MODEL}/model.safetensors"):
    MODEL = REPO


def new(**k):
    return OddRow(model=MODEL, device="cpu", **k)


@pytest.fixture(scope="module")
def cancer():
    """All benign cases plus 20 malignant ones."""
    X, y = load_breast_cancer(return_X_y=True)
    r = np.random.default_rng(0)
    i = r.permutation(np.r_[np.where(y == 1)[0], r.choice(np.where(y == 0)[0], 20, replace=False)])
    return X[i], np.where(y[i] == 0, -1, 1)


@pytest.fixture(scope="module")
def orders():
    r = np.random.default_rng(0)
    n = 400
    return pd.DataFrame({
        "price": r.lognormal(3, 0.4, n), "country": r.choice(["DE", "FR", "IT"], n, p=[.6, .3, .1]),
        "paid": r.random(n) < 0.7, "when": pd.Timestamp("2026-01-01") + pd.to_timedelta(r.integers(0, 90, n), "D"),
        "day": (pd.Timestamp("2026-01-01") + pd.to_timedelta(r.integers(0, 90, n), "D")).strftime("%Y-%m-%d"),
        "weight": np.where(r.random(n) < 0.1, np.nan, r.normal(5, 1, n))})


class Unlabelled(OddRow):
    """scikit-learn hands arbitrary class numbers to y, which OddRow refuses on purpose."""

    def fit(self, X, y=None):
        return super().fit(X)


@parametrize_with_checks([Unlabelled(model=MODEL, device="cpu")])
def test_scikit_learn_contract(estimator, check):
    check(estimator)


def test_replaces_isolation_forest(cancer):
    X, y = cancer
    old = IsolationForest(n_estimators=200, contamination=0.05, n_jobs=-1, random_state=0)
    ours = new(n_estimators=200, contamination=0.05, n_jobs=-1, random_state=0)
    for m in (old, ours):
        p = m.fit_predict(X)
        assert set(p) == {-1, 1} and abs((p == -1).mean() - 0.05) < 0.01
        assert np.allclose(m.decision_function(X), m.score_samples(X) - m.offset_)
        assert (m.predict(X) == p).all()
        assert roc_auc_score(y, m.score_samples(X)) > 0.5      # direction only, accuracy is measured in the benchmark


def test_finds_obvious_outliers():
    r = np.random.default_rng(0)
    X = np.r_[r.normal(size=(300, 6)), r.normal(8, 1, (6, 6))]
    s = new().fit(X).score_samples(X)
    assert s[300:].max() < s[:300].min()


def test_new_rows(cancer):
    X, y = cancer
    m = new(random_state=0).fit(X[:250])
    assert roc_auc_score(y[250:], m.decision_function(X[250:])) > 0.85


def test_clean_reference(cancer):
    X, y = cancer
    ok = np.where(y == 1)[0]
    m = new(contamination=0.05).fit(X[ok[:200]], np.ones(200))
    rest = np.setdiff1d(np.arange(len(X)), ok[:200])
    assert roc_auc_score(y[rest], m.decision_function(X[rest])) > 0.9


def test_known_outliers_help():
    r = np.random.default_rng(1)
    X = r.normal(size=(500, 6)); X[:25, 2] += 1.8
    truth = np.where(np.arange(500) < 25, -1, 1)
    y = np.zeros(500); y[:5] = -1
    a, b = new().fit(X).score_samples(X)[5:], new().fit(X, y).score_samples(X)[5:]
    assert roc_auc_score(truth[5:], b) > roc_auc_score(truth[5:], a) + 0.05


def test_labels_in_the_wrong_convention_are_refused():
    X = np.random.default_rng(0).normal(size=(50, 3))
    with pytest.raises(ValueError, match="known"):
        new().fit(X, np.arange(50) < 3)


def test_mixed_dataframe(orders):
    D = orders.copy()
    D.loc[7, ["price", "country", "weight"]] = [900.0, "Atlantis", 40.0]
    m = new(random_state=0).fit(D)
    s = m.score_samples(D)
    assert np.isfinite(s).all() and s.argmin() == 7
    assert np.isfinite(m.score_samples(D.assign(country="never seen", weight=np.nan).head(3))).all()


def test_explanation_names_the_column(orders):
    D = orders.copy()
    D.loc[3, "weight"] = 60.0
    D.loc[5, "price"] = 5000.0
    e = new(random_state=0).fit(D).explain(D.loc[[3, 5]])
    assert list(e.index) == [3, 5] and list(e.idxmax(axis=1)) == ["weight", "price"]


def test_dates_keep_their_precision():
    r = np.random.default_rng(0)
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(r.uniform(0, 60, 300), "s")
    D = pd.DataFrame({"t": t, "x": r.normal(size=300)})
    D.loc[0, "t"] += pd.Timedelta("20min")
    assert new().fit(D).score_samples(D).argmin() == 0


def test_more_rows_than_context():
    X = np.random.default_rng(0).normal(size=(700, 4)); X[:5] += 7
    m = new(context=256, bags=2, random_state=0).fit(X)
    assert set(np.argsort(m.score_samples(X))[:5]) == set(range(5))
    assert (new(context=256, bags=2, random_state=0).fit(X).score_samples(X) == m.score_samples(X)).all()


def test_very_wide_table():
    X = np.random.default_rng(0).normal(size=(60, 3000)); X[4] *= 3
    assert new().fit(X).score_samples(X).argmin() == 4


def test_pipeline_clone_pickle(cancer):
    X, _ = cancer
    m = make_pipeline(StandardScaler(), new(random_state=1)).fit(X)
    s = m.score_samples(X[:9])
    assert np.allclose(pickle.loads(pickle.dumps(m)).score_samples(X[:9]), s)
    assert np.allclose(clone(m).fit(X).score_samples(X[:9]), s, atol=1e-4)


def test_processed_reference_is_reused_and_never_stale():
    r = np.random.default_rng(0)
    A, B, N = r.normal(size=(300, 4)), r.normal(size=(300, 4)) + 3, r.normal(size=(40, 4))
    m = new().fit(A, np.ones(300))
    first = m.score_samples(N)
    assert np.allclose(m.score_samples(N[7:8]), first[7], atol=1e-4)          # second call, one row
    assert np.allclose(pickle.loads(pickle.dumps(m)).score_samples(N), first, atol=1e-4)
    assert np.allclose(new().fit(A, np.ones(300)).fit(B, np.ones(300)).score_samples(N),
                       new().fit(B, np.ones(300)).score_samples(N), atol=1e-4)
    assert not np.allclose(m.fit(B, np.ones(300)).score_samples(N), first, atol=1e-2)     # refitted, not remembered
    before = m.score_samples(N)
    assert not np.allclose(m.set_params(context=50).score_samples(N), before, atol=1e-4)  # neither after new settings
