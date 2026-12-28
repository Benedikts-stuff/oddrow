"""
Training tasks: real tables with a hidden column, plus synthetic tables.

Real part (class Hidden): an outlier is usually a rare value of something the
table does not show (fraud yes/no, sick/healthy, defective/fine). Any public
table gives such tasks for free: hide one column, call one of its values the
anomaly and thin those rows out until they are rare.

Synthetic part. Two ideas drive the design:

1. In real tables outliers are rarely "random noise". They usually come from a
   different process that shares most of its structure with the normal data
   (a fraud, a defect, a rare disease). So most outlier types below re-use the
   normal generator and change something about it.
2. Columns are messy: skewed, rounded, binary, zero-inflated, duplicated or
   irrelevant. The same column post-processing hits normal rows and outliers.
"""
import numpy as np
from scipy.special import ndtr, stdtrit


def _loguni(r, a, b, size=None):
    return np.exp(r.uniform(np.log(a), np.log(b), size))


def _orth(r, d):
    q, _ = np.linalg.qr(r.normal(size=(d, d)))
    return q


# ------------------------------------------------------------ generators
class GMM:
    """Mixture of Gaussians with anything from round to nearly flat clusters."""

    def __init__(s, r, d):
        s.r, s.d = r, d
        s.k = int(r.choice([1, 1, 2, 3, 4, 6, 9]))
        s.sep = r.uniform(0.5, 6)
        s.w = r.dirichlet(np.full(s.k, _loguni(r, 0.5, 10)))
        s.lowrank = r.random() < 0.4
        s.spread = r.uniform(0, 1.2)
        s.base = s._factor()
        s.shared = r.random() < 0.4
        s.mu = r.normal(size=(s.k, d)) * s.sep / np.sqrt(2)
        if r.random() < 0.5:  # clusters differ only in some columns
            s.mu *= (r.random(d) < r.uniform(0.15, 0.8))
        s.L = [s._factor() * np.exp(r.normal() * s.spread) for _ in range(s.k)]
        s.t = r.choice([0, 0, 3, 5])

    def _factor(s):
        r, d = s.r, s.d
        if getattr(s, "shared", False):
            return s.base
        ev = _loguni(r, 0.03, 1.5, d)
        if s.lowrank:
            q = max(1, int(d * r.uniform(0.1, 0.6)))
            ev[r.permutation(d)[q:]] *= 0.05
        return _orth(r, d) * np.sqrt(ev) if r.random() < 0.7 else np.diag(np.sqrt(ev))

    def _draw(s, n, mu, L, w):
        r = s.r
        z = r.choice(len(w), n, p=w)
        e = r.normal(size=(n, s.d))
        if s.t:
            e *= np.sqrt(s.t / r.chisquare(s.t, (n, 1)))
        X = np.empty((n, s.d))
        for c in range(len(w)):
            i = z == c
            X[i] = mu[c] + e[i] @ L[c].T
        return X

    def normal(s, n):
        return s._draw(n, s.mu, s.L, s.w)

    def other(s, n, kind=None):
        """A related process: new clusters, moved clusters or rescaled clusters."""
        r = s.r
        t = {"gmm_new": 0.1, "gmm_move": 0.6, "gmm_wide": 0.9}.get(kind) or r.random()
        if t < 0.45:
            k = int(r.choice([1, 1, 1, 2, 3]))
            mu = r.normal(size=(k, s.d)) * s.sep / np.sqrt(2) * r.uniform(0.6, 1.6)
            sc = np.mean([np.sqrt((l ** 2).mean()) for l in s.L])
            L = []
            for _ in range(k):          # spread comparable to the normal clusters
                f = s._factor()
                L.append(f / np.sqrt((f ** 2).mean() + 1e-12) * sc * _loguni(r, 0.6, 2.2))
            return s._draw(n, mu, L, np.full(k, 1 / k))
        if t < 0.75:
            v = r.normal(size=(s.k, s.d)) * (r.random(s.d) < r.uniform(0.1, 1))
            v *= r.uniform(1, 5) / np.sqrt(1 + (v ** 2).mean())
            return s._draw(n, s.mu + v, [l * _loguni(r, 0.7, 1.6) for l in s.L], s.w)
        return s._draw(n, s.mu, [l * r.uniform(1.6, 5) for l in s.L], s.w)


ACT = [np.tanh, lambda x: np.maximum(x, 0), np.sin, np.abs, lambda x: x,
       lambda x: np.log1p(np.exp(np.clip(x, -30, 30))), lambda x: (x > 0) * 1.0,
       lambda x: np.clip(x, -1, 1), lambda x: np.sign(x) * np.sqrt(np.abs(x)),
       lambda x: x ** 2]


class SCM:
    """Random structural causal model: hidden causes, noisy nonlinear layers."""

    def __init__(s, r, d):
        s.r, s.d = r, d
        s.c = int(np.clip(_loguni(r, 1, 14), 1, 14))
        s.h = int(max(d + 4, d * r.uniform(1, 2)))
        s.h = min(s.h, 128)
        nl = int(r.integers(1, 5))
        s.src = r.integers(0, 4)
        dims = [s.c] + [s.h] * nl
        dens = r.uniform(0.1, 1)
        s.W, s.B, s.A = [], [], []
        for a, b in zip(dims[:-1], dims[1:]):
            m = r.random((a, b)) < max(dens, 1.5 / a)
            s.W.append(r.normal(size=(a, b)) * m * _loguni(r, 0.7, 3) / np.sqrt(max(1, m.sum(0).mean())))
            s.B.append(r.normal(size=b) * r.uniform(0, 1))
            s.A.append(r.choice(len(ACT), size=1 if r.random() < 0.5 else b))
        s.noise = _loguni(r, 0.01, 0.6)
        tot = s.h * nl
        s.pick = r.choice(tot, d, replace=tot < d) if r.random() < 0.6 else \
            (tot - s.h) + r.choice(s.h, d, replace=s.h < d)
        s.tgt = int(r.integers(tot))
        s.cw = r.normal(size=(int(r.choice([1, 2, 4])), s.c)) * r.uniform(0, 3)

    def _cause(s, n):
        r = s.r
        if s.src == 0:
            z = r.normal(size=(n, s.c))
        elif s.src == 1:
            z = r.uniform(-1.7, 1.7, (n, s.c))
        elif s.src == 2:
            z = r.standard_t(4, (n, s.c)) * 0.7
        else:
            z = r.exponential(1, (n, s.c)) - 1
        return z + s.cw[r.integers(len(s.cw), size=n)]

    def _fwd(s, z, W=None, B=None, noise=None):
        r = s.r
        W, B = W or s.W, B or s.B
        noise = s.noise if noise is None else noise
        hs, h = [], z
        for w, b, a in zip(W, B, s.A):
            x = h @ w + b
            if len(a) == 1:
                x = ACT[a[0]](x)
            else:
                y = np.empty_like(x)
                for k in np.unique(a):
                    y[:, a == k] = ACT[k](x[:, a == k])
                x = y
            sd = x.std() + 1e-6
            x = x / sd if sd > 10 else x
            h = x + r.normal(size=x.shape) * noise
            hs.append(h)
        return np.concatenate(hs, 1)

    def normal(s, n):
        return s._fwd(s._cause(n))[:, s.pick]

    def by_target(s, n_in, n_out):
        """Outliers are the rows whose hidden target lies in a rare range."""
        r = s.r
        rate = n_out / (n_in + n_out)
        q = r.uniform(min(0.5, max(0.08, 1.5 * rate)), 0.62)      # natural share of the rare class
        m = int(min(6000, max(n_in / (1 - q), n_out / q) * 1.35 + 60))
        H = s._fwd(s._cause(m))
        t = H[:, s.tgt] + r.normal(size=m) * H[:, s.tgt].std() * r.uniform(0, 0.25)
        t += 1e-6 * r.normal(size=m)
        u = t.argsort().argsort() / m
        lo = r.choice([0, 1 - q, r.uniform(0, 1 - q)])
        o = (u >= lo) & (u < lo + q)
        X = H[:, s.pick]
        a, b = X[~o], X[o]
        if len(a) < n_in or len(b) < n_out:
            return None
        return a[:n_in], b[:n_out]

    def other(s, n, kind=None):
        r = s.r
        t = {"scm_shift": 0.1, "scm_mech": 0.5, "scm_noise": 0.9}.get(kind) or r.random()
        if t < 0.35:    # hidden causes shift
            z = s._cause(n)
            v = r.normal(size=s.c) * (r.random(s.c) < r.uniform(0.2, 1))
            return s._fwd(z * r.uniform(0.7, 1.6) + v * r.uniform(1, 4.5))[:, s.pick]
        if t < 0.75:    # some mechanisms change
            f = r.uniform(0.05, 0.6)
            W = [np.where(r.random(w.shape) < f, r.permutation(w.ravel()).reshape(w.shape)
                          * r.choice([-1, 1, 0]), w) for w in s.W]
            B = [b + r.normal(size=b.shape) * r.uniform(0, 1) for b in s.B]
            return s._fwd(s._cause(n), W, B)[:, s.pick]
        return s._fwd(s._cause(n), noise=s.noise * r.uniform(2, 8))[:, s.pick]


class Copula:
    """Gaussian or t copula; columns get their own skewed marginals later."""

    def __init__(s, r, d):
        s.r, s.d = r, d
        q = int(r.integers(1, max(2, min(d, 8)) + 1))
        s.F = r.normal(size=(d, q)) * (r.random((d, q)) < r.uniform(0.3, 1))
        s.u = _loguni(r, 0.05, 2)
        s.df = r.choice([0, 0, 4, 8])

    def _z(s, n, F):
        r = s.r
        z = r.normal(size=(n, F.shape[1])) @ F.T + r.normal(size=(n, s.d)) * s.u
        z /= np.sqrt((F ** 2).sum(1) + s.u ** 2)
        if s.df:
            z *= np.sqrt(s.df / r.chisquare(s.df, (n, 1)))
        return z

    def normal(s, n):
        return s._z(n, s.F)

    def other(s, n, kind=None):
        r = s.r
        t = {"cop_corr": 0.1, "cop_shift": 0.5, "cop_wide": 0.9}.get(kind) or r.random()
        if t < 0.35:    # the correlations change
            f = r.random(s.F.shape) < r.uniform(0.2, 1)
            return s._z(n, np.where(f, -s.F, s.F))
        if t < 0.7:     # shifted population
            v = r.normal(size=s.d) * (r.random(s.d) < r.uniform(0.1, 1))
            return s._z(n, s.F) * r.uniform(0.7, 1.5) + v * r.uniform(1, 3.5)
        return s._z(n, s.F) * r.uniform(1.5, 3.5)


# ------------------------------------------------ generic outlier types
def corrupt(r, X, ref, kind=None):
    """Turn normal rows X into outliers by damaging cells."""
    n, d = X.shape
    X = X.copy()
    sd = ref.std(0) + 1e-9
    t = {"c_shuffle": 0.1, "c_cells": 0.4, "c_stuck": 0.7, "c_scatter": 0.9}.get(kind) or r.random()
    if t < 0.28:        # columns no longer belong together
        c = r.random(d) < r.uniform(0.3, 1)
        for f in np.where(c)[0]:
            X[:, f] = ref[r.integers(len(ref), size=n), f]
    elif t < 0.60:      # a few cells are far off, per row or same columns
        k = int(max(1, round(d * r.uniform(0.02, 0.4))))
        amp = r.uniform(2, 7)
        if r.random() < 0.5:
            m = np.zeros(d, bool); m[r.choice(d, k, replace=False)] = True
            m = np.broadcast_to(m, (n, d))
        else:
            m = r.random((n, d)).argsort(1) < k
        sg = r.choice([-1, 1], (n, d)) if r.random() < 0.5 else r.choice([-1, 1], (1, d))
        X = np.where(m, X + sg * sd * amp * r.uniform(0.6, 1.4, (n, d)), X)
    elif t < 0.72:      # broken sensor: cells stuck at one value
        k = int(max(1, round(d * r.uniform(0.05, 0.6))))
        f = r.choice(d, k, replace=False)
        X[:, f] = ref[r.integers(len(ref)), f] if r.random() < 0.5 else ref.min(0)[f]
    else:               # scattered over the whole range
        lo, hi = np.quantile(ref, 0.005, 0), np.quantile(ref, 0.995, 0)
        w = (hi - lo) * r.uniform(-0.05, 0.4)
        X = r.uniform(lo - w, hi + w, (n, d))
    return X


# ----------------------------------------------------- column realism
def columns(r, X, n_in):
    """Skew, round, clip, binarise ... the same way for all rows."""
    n, d = X.shape
    X = X.copy()
    mess = r.beta(0.8, 0.8)
    disc = r.random() ** 2.5
    kinds = r.choice(4, size=2)
    for f in range(d):
        x = X[:, f]
        m, s = x[:n_in].mean(), x[:n_in].std() + 1e-9
        z = np.clip((x - m) / s, -12, 12)
        if r.random() < mess:
            t = r.integers(8)
            if t == 0: z = np.exp(z * r.uniform(0.3, 1.3))
            elif t == 1: z = np.sign(z) * np.abs(z) ** r.uniform(0.4, 2.5)
            elif t == 2: z = -np.exp(-z * r.uniform(0.3, 1.0))
            elif t == 3: z = np.maximum(z, r.uniform(-1.5, 0.8))          # floor / zero inflation
            elif t == 4: z = np.minimum(z, r.uniform(-0.5, 1.8))          # ceiling
            elif t == 5: z = ndtr(z)                                      # bounded
            elif t == 6: z = np.log1p(np.exp(z * r.uniform(1, 3)))
            else: z = -np.log(np.clip(1 - ndtr(z), 1e-9, 1)) ** r.uniform(0.5, 1.6)
        if r.random() < disc:
            if kinds[0] == 0 or r.random() < 0.4:
                z = (z > np.quantile(z[:n_in], r.uniform(0.05, 0.95))) * 1.0
            else:
                k = int(r.integers(2, 12))
                e = np.quantile(z[:n_in], np.sort(r.random(k))) if r.random() < 0.5 \
                    else np.linspace(z[:n_in].min(), z[:n_in].max(), k + 1)[1:-1]
                z = np.searchsorted(e, z).astype(float)
                if r.random() < 0.25:                                      # arbitrary codes
                    z = r.permutation(len(e) + 1)[z.astype(int)].astype(float)
        X[:, f] = z
    if r.random() < 0.35 and d > 2:       # pure noise columns
        q = r.random(d) < r.uniform(0.05, 0.6)
        q[r.integers(d)] = False
        for f in np.where(q)[0]:
            X[:, f] = r.permutation(X[:, f])
    if r.random() < 0.15 and d > 3:       # near-duplicate columns
        for f in range(1, d):
            if r.random() < 0.3:
                g = r.integers(f)
                X[:, f] = X[:, g] * r.choice([-1, 1]) + r.normal(size=n) * _loguni(r, 1e-3, 0.3) * X[:, g].std()
    return X


KINDS = ["scm_target", "scm_shift", "scm_mech", "scm_noise", "gmm_new", "gmm_move", "gmm_wide",
         "cop_corr", "cop_shift", "cop_wide", "c_shuffle", "c_cells", "c_stuck", "c_scatter"]
WEIGHTS = np.ones(len(KINDS)) / len(KINDS)
GEN = {"scm": SCM, "gmm": GMM, "cop": Copula}


def sample_table(r, n_in, n_out, d, weights=None):
    """-> X_in (n_in, d), X_out (n_out, d), index of the main outlier kind"""
    w = WEIGHTS if weights is None else weights
    for _ in range(30):
        ks = r.choice(len(KINDS), size=2, p=w)
        kind = KINDS[ks[0]]
        g = GEN.get(kind.split("_")[0]) or [GMM, SCM, SCM, Copula][r.integers(4)]
        g = g(r, d)
        if kind == "scm_target":
            q = g.by_target(n_in, n_out)
            if q is None:
                continue
            a, b = q
        else:
            a = g.normal(n_in)
            m = n_out if r.random() < 0.75 else int(r.integers(1, n_out + 1))
            f = lambda k, j: corrupt(r, g.normal(j), a, k) if k[:2] == "c_" else g.other(j, k)
            b = f(kind, m)
            if m < n_out:       # a second mechanism of the same family or a corruption
                k2 = KINDS[ks[1]]
                if k2[:2] != "c_" and (k2.split("_")[0] not in GEN or
                                       not isinstance(g, GEN[k2.split("_")[0]]) or k2 == "scm_target"):
                    k2 = kind
                b = np.concatenate([b, f(k2, n_out - m)])
                b = b[r.permutation(n_out)]
        X = np.concatenate([a, b])
        if not np.isfinite(X).all():
            X = np.nan_to_num(X, nan=0, posinf=1e6, neginf=-1e6)
        X = columns(r, X, n_in)
        if not np.isfinite(X).all() or (X[:n_in].std(0) > 1e-9).sum() < min(2, d):
            continue
        return X[:n_in].astype(np.float32), X[n_in:].astype(np.float32), int(ks[0])
    return (r.normal(size=(n_in, d)).astype(np.float32),
            (r.normal(size=(n_out, d)) * 3).astype(np.float32), 0)


# ---------------------------------------------------------- full tasks
UNSUP, CLEAN, HINTS = 0, 1, 2


def lift(r, X, d, n_in):
    """Expand a narrow table into d correlated columns, like an embedding would."""
    m, s = X[:n_in].mean(0), X[:n_in].std(0) + 1e-9
    Z = np.clip((X - m) / s, -8, 8)
    h = d if r.random() < 0.6 else int(r.integers(8, 65))
    for w in ([h, d] if h != d else [d]):
        W = r.normal(size=(Z.shape[1], w)) * (r.random((Z.shape[1], w)) < r.uniform(0.2, 1))
        W /= np.sqrt((W ** 2).sum(0) + 1e-6)
        Z = ACT[r.choice([0, 1, 2, 4, 5, 7])](Z @ W * r.uniform(0.7, 2.5) + r.normal(size=w) * r.uniform(0, 1.2))
    return Z + r.normal(size=Z.shape) * _loguni(r, 0.003, 0.5) * (Z.std(0) + 1e-6)


class Hidden:
    p_swap = 0.4
    sep_power = 0.0

    def __init__(s, *files, keep=None):
        """keep(i): use table i? Tables are numbered through all files."""
        s.T, s.C = [], []
        for file in files:
            z, n = np.load(file), len(s.T)
            flat, off, shp = z["flat"], z["off"], z["shape"]
            s.T += [flat[i:j].reshape(q[1], q[0]).T for i, j, q in zip(off[:-1], off[1:], shp)]
            ro, rest = z["roff"], z["rest"]
            s.C += [(n + int(i), int(c), float(lo), float(hi), rest[u:v], float(sp), int(ni), int(no))
                    for i, c, lo, hi, u, v, sp, ni, no in zip(z["ti"], z["col"], z["lo"], z["hi"], ro[:-1], ro[1:],
                                                             z["sep"], z["nin"], z["nout"])]
        if keep is not None:
            s.C = [c for c in s.C if keep(c[0])]
        cnt = np.bincount([c[0] for c in s.C], minlength=len(s.T))
        s.w = np.array([1 / np.sqrt(cnt[c[0]]) for c in s.C])
        if s.sep_power:         # prefer tasks whose hidden column is really visible in the data
            s.w *= np.clip((np.array([c[5] for c in s.C]) - 0.6) / 0.4, 0.05, 1) ** s.sep_power
        s.nin = np.array([c[6] for c in s.C]); s.nout = np.array([c[7] for c in s.C])
        s.p = np.array([len(c[4]) for c in s.C])

    def table(s, r, n_in, n_out, d):
        """
        Rows of a real table split by a hidden column, or None if nothing fits.
        Either the hidden value is the rare thing (mixed normal rows, one kind of
        outlier) or it defines what is normal (uniform normal rows, mixed outliers).
        """
        swap = r.random() < s.p_swap
        ni, no = (s.nout, s.nin) if swap else (s.nin, s.nout)
        ok = (ni >= n_in) & (no >= n_out) & (s.p >= d) & \
             (n_out / (n_in + n_out) <= 0.75 * no / (ni + no) + 0.02)
        if not ok.any():
            return None
        w = s.w * ok
        i, c, lo, hi, rest, _, _, _ = s.C[r.choice(len(w), p=w / w.sum())]
        X = s.T[i]
        g = (X[:, c] >= lo) & (X[:, c] <= hi)
        if swap:
            g = ~g
        a = r.choice(np.where(~g)[0], n_in, replace=False)
        b = r.choice(np.where(g)[0], n_out, replace=False)
        f = r.choice(rest, d, replace=False)
        return X[a][:, f].astype(np.float64), X[b][:, f].astype(np.float64)


REAL = None            # set to a hidden.Hidden() to mix in real tables


def real_table(r, n_in, n_out, d):
    """Real rows; outliers from a hidden column, sometimes damaged real rows."""
    t = r.random()
    D = d
    if d > 40 and r.random() < 0.6 or d > 12 and r.random() < 0.15:
        d = int(r.integers(3, 25))
    if t < 0.8:
        q = REAL.table(r, n_in, n_out, d)
        if q is None:
            return None
        a, b = q
    else:
        q = REAL.table(r, n_in + n_out, 1, d)
        if q is None:
            return None
        a, b = q[0][:n_in], q[0][n_in:]
        if t < 0.87:           # wider spread around the centre
            m = a.mean(0)
            b = m + (b - m) * r.uniform(1.5, 4)
        else:
            b = corrupt(r, b, a, "c_cells" if t < 0.94 else "c_scatter")
    X = np.concatenate([a, b])
    if r.random() < 0.3:
        X = columns(r, X, n_in)
    if D != d:
        X, d = lift(r, X, D, n_in), D
    if not np.isfinite(X).all() or (X[:n_in].std(0) > 1e-9).sum() < min(2, d):
        return None
    return X[:n_in].astype(np.float32), X[n_in:].astype(np.float32), len(KINDS)


def sample_task(r, M, Q, d, regime, weights=None, p_real=0.0):
    """
    One training example.
      UNSUP: M context rows contain outliers, nothing is known.
      CLEAN: M context rows are all normal and marked as such.
      HINTS: like UNSUP, but a handful of context rows carry a label.
    Returns X (M+Q, d), y (M+Q,), hint (M+Q,) with 0 unknown, 1 normal, 2 outlier.
    """
    if regime == CLEAN:
        k = 0
    else:
        p = _loguni(r, 0.004, 0.4) if r.random() < 0.6 else r.uniform(0.02, 0.4)
        k = int(np.clip(r.binomial(M, p), 1, int(0.42 * M)))
    qo = int(round(Q * r.uniform(0.3, 0.5)))
    if p_real and REAL is None:
        raise RuntimeError("p_real > 0, but no real tables are loaded in this process")
    q = real_table(r, M - k + Q - qo, k + qo, d) if r.random() < p_real else None
    a, b, kind = q or sample_table(r, M - k + Q - qo, k + qo, d, weights)
    X = np.concatenate([a[:M - k], b[:k], a[M - k:], b[k:]])
    y = np.r_[np.zeros(M - k), np.ones(k), np.zeros(Q - qo), np.ones(qo)].astype(np.float32)
    h = np.zeros(M + Q, np.int64)
    if regime == CLEAN:
        h[:M] = 1
    elif regime == HINTS:
        c = int(min(k, np.ceil(_loguni(r, 1, 20))))
        h[M - k:M - k + c] = 2
        if r.random() < 0.6:
            c = int(min(M - k, np.ceil(_loguni(r, 1, 40))))
            h[:c] = 1
    p = np.r_[r.permutation(M), M + r.permutation(Q)]
    return X[p], y[p], h[p], kind
