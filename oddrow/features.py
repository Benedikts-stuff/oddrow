"""
Evidence extraction: from a raw numeric table to what the network sees.

Works on batches of equally sized tables, on CPU or GPU, without compiled code.
The result does not depend on column order, column scale or number of columns.
"""
import math

import numpy as np
import torch

NV = 6                 # distance views
NC = 2 * NV            # each one linear and logarithmic
NR = 15 + 15 + 30      # evidence per row: columns, principal axes, neighbours
NG = 9                 # numbers describing the whole table


def learn_scale(C):
    """Centre, scale and principal axes of the context rows C (M, d), and their effective dimension."""
    M, d = C.shape
    c = _clean(C).astype(np.float64)
    mu, sd = c.mean(0), c.std(0)
    sd = np.where(sd < 1e-9 * (1 + np.abs(mu)), 1.0, sd)
    Zc = np.clip(np.clip((c - mu) / sd, -30, 30).astype(np.float32), -5, 5).astype(np.float64)
    m = Zc.mean(0)
    Zc -= m
    lam = min(0.9, 0.02 + 0.5 * d / M)
    w, V = np.linalg.eigh((1 - lam) * (Zc.T @ Zc / max(1, M - 1)) + lam * np.eye(d))
    ev = np.maximum(w - lam, 1e-9)
    return mu, sd, m, V / np.sqrt(np.maximum(w, 1e-6)), float(np.log(ev.sum() ** 2 / (ev ** 2).sum() + 1e-9) / 4)


def apply_scale(X, scale):
    """-> Z (N, d) z-scores, W (N, d) whitened coordinates"""
    mu, sd, m, T, _ = scale
    Z = np.clip((_clean(X) - mu) / sd, -30, 30).astype(np.float32)
    return Z, ((np.clip(Z, -5, 5).astype(np.float64) - m) @ T).astype(np.float32)


def _clean(X):
    return np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=1e9, neginf=-1e9)


def standardise(X, M):
    """X (N, d), first M rows are the context. -> Z, W, effective dimension"""
    scale = learn_scale(X[:M])
    return *apply_scale(X, scale), scale[-1]


def _cells(Z, S, own):
    """
    How surprising is every single cell, given its column? -> ranks, (B,N,15)
    S (B,d,M) sorted context columns, own (N,) 1 for rows that are part of the context.
    """
    M = S.shape[-1]
    V = Z.transpose(1, 2).contiguous()                              # B,d,N
    m = M - own
    ss = torch.searchsorted
    lt, le = ss(S, V), ss(S, V, right=True)
    eq = (le - lt).float() - own
    u = (lt.float() + 0.5 * eq + 0.5) / (m + 1)
    n1 = (ss(S, V + 0.1, right=True) - ss(S, V - 0.1)).float() - own
    n2 = (ss(S, V + 0.5, right=True) - ss(S, V - 0.5)).float() - own
    a = torch.where(lt > 0, V - S.gather(-1, (lt - 1).clamp(min=0)), 1e9)
    b = torch.where(le < M, S.gather(-1, le.clamp(max=M - 1)) - V, 1e9)
    gap = torch.where(eq > 0, 0.0, torch.minimum(a, b).clamp(max=1e3))
    L, e = math.log(M + 1.0), 0.5 / (m + 1)
    C = torch.stack([-torch.log(2 * torch.minimum(u, 1 - u) + e) / L,
                     -torch.log(n1 / m + e) / L, -torch.log(n2 / m + e) / L,
                     -torch.log(eq / m + e) / L, 0.25 * torch.log1p(10 * gap)], -1)
    R = torch.cat([C.mean(1), C.pow(2).mean(1).sqrt(), C.amax(1)], -1)
    return u.transpose(1, 2), R


def _pairs(X, C, norm=None):
    """
    Six distances to every context row, contrast-normalised. -> (B,N,12,M), norm
    X and C hold four views of the rows and of the context. norm None: the first rows of X are the context.
    """
    B, N, d = X[0].shape
    M = C[0].shape[1]
    cpu = X[0].device.type == "cpu"                   # a CPU is fastest when the block fits into its cache
    k = max(1, (2 ** 20 if cpu else 2 ** 26) // (B * N * M))

    def over(i, g):                                   # mean of g(difference) over the columns
        out = torch.zeros(B, N, M, device=X[0].device)
        for f in range(0, d, k):
            out += g(X[i][:, :, None, f:f + k] - C[i][:, None, :, f:f + k]).sum(-1)
        return out / d

    # with few columns cdist is slow on GPUs
    mode = "use_mm_for_euclid_dist" if d > 24 else "donot_use_mm_for_euclid_dist"
    l2 = lambda i: torch.cdist(X[i], C[i], compute_mode=mode) / math.sqrt(d) if cpu or d > 24 else \
        over(i, torch.square).sqrt()
    l1 = lambda i: torch.cdist(X[i], C[i], p=1.0) / d if cpu or d > 24 else over(i, torch.abs)
    Z, G, U, W = range(4)
    dis = over(U, lambda t: (t.abs() * 10).clamp(max=1))
    D = torch.stack([l2(Z), l1(Z), l2(G), l1(U), dis, l2(W)], 2)         # B,N,6,M
    if norm is None:
        i = torch.arange(M, device=D.device)
        D[:, i, :, i] = 0
        n = M * max(1, M - 1)
        mean = (D[:, :M].sum((1, 3), keepdim=True) / n).clamp(min=1e-6)
    else:
        mean, mad, ml, sl = norm
    x = D / mean
    y = torch.log(x + 0.02)
    if norm is None:
        c, l = x[:, :M], y[:, :M]
        l0 = math.log(0.02)
        mad = ((c - 1).abs().sum((1, 3), keepdim=True) - M) / n
        ml = (l.sum((1, 3), keepdim=True) - M * l0) / n
        sl = ((l.pow(2).sum((1, 3), keepdim=True) - M * l0 ** 2) / n - ml ** 2).clamp(min=0).sqrt()
        mad, sl = mad.clamp(min=0.01), sl.clamp(min=0.01)
    P = torch.cat([((x - 1) / mad).clamp(max=30), ((y - ml) / sl).clamp(-15, 15)], 2)
    return P, (mean, mad, ml, sl)


def _neighbours(P, own):
    """own: how many of the first rows are part of the context"""
    M = P.shape[-1]
    m = M - 1
    ks = [0, min(4, m - 1), min(max(5, m // 20), m - 1),
          min(max(m // 7, 6), m - 1), min(max(m * 2 // 5, 7), m - 1)]
    S = P[:, :, :NV].topk(ks[-1] + 2, largest=False).values         # sorted, a full sort is twice as slow
    ks = torch.tensor(ks, device=P.device)
    # a context row is its own nearest neighbour, skip that entry
    return torch.cat([S[:, :own][..., ks + 1], S[:, own:][..., ks]], 1).flatten(2)


@torch.no_grad()
def compare(Z, W, M, seen=None):
    """
    Z, W (B,N,d) -> P (B,N,12,M), R (B,N,60), seen
    seen None: the first M rows are the context. Pass the returned seen to compare further rows with it.
    """
    first = seen is None
    if first:
        s = W[:, :M].std(1, unbiased=False, keepdim=True)
        s = torch.where(s < 1e-6, torch.ones_like(s), s)
        order = lambda A: A[:, :M].transpose(1, 2).sort(-1).values.contiguous()
        seen = dict(s=s, Z=order(Z), W=order((W / s).clamp(-30, 30)), norm=None)
    own = (torch.arange(Z.shape[1], device=Z.device) < (M if first else 0)).float()
    U, r1 = _cells(Z, seen["Z"], own)
    r2 = _cells((W / seen["s"]).clamp(-30, 30), seen["W"], own)[1]
    G = torch.special.ndtri(U.double().clamp(1e-4, 1 - 1e-4)).float()
    X = Z, G, U, W
    if first:
        seen["C"] = [A[:, :M] for A in X]
    P, seen["norm"] = _pairs(X, seen["C"], seen["norm"])
    return P, torch.cat([r1, r2, torch.asinh(_neighbours(P, M if first else 0)) * 0.5], -1), seen


def table_facts(seen, spec):
    """-> g (B,9)"""
    B, M, d = seen["C"][0].shape
    o = torch.ones(B, 1, device=spec.device)
    return torch.cat([seen["norm"][1][:, 0, :, 0].log() * 0.3, o * math.log(min(d, 256)) / 4, o * math.log(M) / 7,
                      spec.view(B, 1).float()], 1)


def evidence(Z, W, spec, M):
    """Z, W (B,N,d), spec (B,) -> P (B,N,12,M), R (B,N,60), g (B,9)"""
    P, R, seen = compare(Z, W, M)
    return P, R, table_facts(seen, spec.to(Z.device))
