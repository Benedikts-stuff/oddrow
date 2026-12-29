"""
Evidence extraction: from a raw numeric table to what the network sees.

Works on batches of equally sized tables, on CPU or GPU, without compiled code.
The result does not depend on column order, column scale or number of columns.

Letters used here and in model.py:
    B tables, N rows, d columns. The first M rows are the context, all rows are compared with them.
    Z (B, N, d)       z-scores
    W (B, N, d)       whitened coordinates, z-scores along the principal axes
    P (B, N, NC, M)   evidence per pair of rows: distances to every context row
    R (B, N, NR)      evidence per row
    g (B, NG)         facts about the whole table
"""
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

NV = 6                 # distance views
NC = 2 * NV            # each one linear and logarithmic
NR = 15 + 15 + 30      # evidence per row: columns, principal axes, neighbours
NG = 9                 # numbers describing the whole table


class Scale(NamedTuple):
    """How to standardise and whiten rows, learned from the context."""
    mean: np.ndarray
    std: np.ndarray
    shift: np.ndarray      # mean of the clipped z-scores
    axes: np.ndarray       # principal axes (d, d), scaled to unit variance
    dimension: float       # logarithm of the effective number of dimensions, divided by 4


class Norm(NamedTuple):
    """Typical distance between context rows, per distance view. Each of shape (B, 1, NV, 1)."""
    mean: Tensor
    spread: Tensor
    log_mean: Tensor
    log_std: Tensor


@dataclass
class Context:
    """What `compare` keeps of the context rows, to compare further rows with them."""
    axis_std: Tensor                  # (B, 1, d)
    sorted_z: Tensor                  # (B, d, M), every column in ascending order
    sorted_w: Tensor                  # (B, d, M)
    views: list[Tensor] | None = None     # four views of the context rows, each (B, M, d)
    norm: Norm | None = None


def _clean(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=1e9, neginf=-1e9)


def learn_scale(X: np.ndarray) -> Scale:
    """Centre, scale and principal axes of the context rows X (M, d)."""
    M, d = X.shape
    X = _clean(X).astype(np.float64)
    mean, std = X.mean(0), X.std(0)
    std = np.where(std < 1e-9 * (1 + np.abs(mean)), 1.0, std)
    Z = np.clip((X - mean) / std, -30, 30).astype(np.float32)
    Z = np.clip(Z, -5, 5).astype(np.float64)
    shift = Z.mean(0)
    Z -= shift
    # few rows and many columns make the covariance unreliable, so shrink it towards the identity
    shrink = min(0.9, 0.02 + 0.5 * d / M)
    covariance = Z.T @ Z / max(1, M - 1)
    values, vectors = np.linalg.eigh((1 - shrink) * covariance + shrink * np.eye(d))
    signal = np.maximum(values - shrink, 1e-9)
    dimension = np.log(signal.sum() ** 2 / (signal ** 2).sum() + 1e-9) / 4
    return Scale(mean, std, shift, vectors / np.sqrt(np.maximum(values, 1e-6)), float(dimension))


def apply_scale(X: np.ndarray, scale: Scale) -> tuple[np.ndarray, np.ndarray]:
    """Rows X (N, d) -> z-scores Z (N, d), whitened coordinates W (N, d)."""
    Z = np.clip((_clean(X) - scale.mean) / scale.std, -30, 30).astype(np.float32)
    W = (np.clip(Z, -5, 5).astype(np.float64) - scale.shift) @ scale.axes
    return Z, W.astype(np.float32)


def standardise(X: np.ndarray, M: int) -> tuple[np.ndarray, np.ndarray, float]:
    """X (N, d), the first M rows are the context -> Z, W, effective dimension."""
    scale = learn_scale(X[:M])
    return *apply_scale(X, scale), scale.dimension


def _sorted_columns(X: Tensor) -> Tensor:
    return X.transpose(1, 2).sort(-1).values.contiguous()


def _cells(X: Tensor, columns: Tensor, own: Tensor) -> tuple[Tensor, Tensor]:
    """
    How surprising is every single cell, given its column?

    X (B, N, d), columns (B, d, M) sorted context values per column,
    own (N,) 1 for rows that are part of the context, else 0.
    Returns the ranks (B, N, d) and the evidence per row (B, N, 15).
    """
    M = columns.shape[-1]
    values = X.transpose(1, 2).contiguous()
    others = M - own                                  # a row is not compared with itself

    def count_within(radius: float) -> Tensor:
        upper = torch.searchsorted(columns, values + radius, right=True)
        return (upper - torch.searchsorted(columns, values - radius)).float() - own

    below = torch.searchsorted(columns, values)
    up_to = torch.searchsorted(columns, values, right=True)
    equal = (up_to - below).float() - own
    rank = (below.float() + 0.5 * equal + 0.5) / (others + 1)

    # distance to the closest other value, 0 if the value occurs more than once
    smaller = columns.gather(-1, (below - 1).clamp(min=0))
    larger = columns.gather(-1, up_to.clamp(max=M - 1))
    left = torch.where(below > 0, values - smaller, 1e9)
    right = torch.where(up_to < M, larger - values, 1e9)
    gap = torch.where(equal > 0, 0.0, torch.minimum(left, right).clamp(max=1e3))

    eps = 0.5 / (others + 1)

    def surprise(probability: Tensor) -> Tensor:
        return -torch.log(probability + eps) / math.log(M + 1.0)

    cells = torch.stack([
        surprise(2 * torch.minimum(rank, 1 - rank)),
        surprise(count_within(0.1) / others),
        surprise(count_within(0.5) / others),
        surprise(equal / others),
        0.25 * torch.log1p(10 * gap),
    ], -1)
    rows = torch.cat([cells.mean(1), cells.pow(2).mean(1).sqrt(), cells.amax(1)], -1)
    return rank.transpose(1, 2), rows


def _distances(rows: list[Tensor], context: list[Tensor]) -> Tensor:
    """Six distances between all rows and all context rows, (B, N, NV, M)."""
    B, N, d = rows[0].shape
    M = context[0].shape[1]
    on_cpu = rows[0].device.type == "cpu"
    use_cdist = on_cpu or d > 24                      # with few columns cdist is slow on GPUs
    mode = "use_mm_for_euclid_dist" if d > 24 else "donot_use_mm_for_euclid_dist"
    # a CPU is fastest when the block fits into its cache
    step = max(1, (2 ** 20 if on_cpu else 2 ** 26) // (B * N * M))

    def column_mean(a: Tensor, b: Tensor, function: Callable[[Tensor], Tensor]) -> Tensor:
        """Mean of function(difference) over the columns."""
        total = torch.zeros(B, N, M, device=a.device)
        for start in range(0, d, step):
            part = slice(start, start + step)
            total += function(a[:, :, None, part] - b[:, None, :, part]).sum(-1)
        return total / d

    def euclidean(a: Tensor, b: Tensor) -> Tensor:
        if use_cdist:
            return torch.cdist(a, b, compute_mode=mode) / math.sqrt(d)
        return column_mean(a, b, torch.square).sqrt()

    def manhattan(a: Tensor, b: Tensor) -> Tensor:
        if use_cdist:
            return torch.cdist(a, b, p=1.0) / d
        return column_mean(a, b, torch.abs)

    def mismatch(a: Tensor, b: Tensor) -> Tensor:
        """Share of columns that differ, close values count in part."""
        return column_mean(a, b, lambda difference: (difference.abs() * 10).clamp(max=1))

    (z, gauss, rank, white), (cz, cgauss, crank, cwhite) = rows, context
    return torch.stack([euclidean(z, cz), manhattan(z, cz), euclidean(gauss, cgauss),
                        manhattan(rank, crank), mismatch(rank, crank), euclidean(white, cwhite)], 2)


def _pairs(rows: list[Tensor], context: list[Tensor],
           norm: Norm | None = None) -> tuple[Tensor, Norm]:
    """
    Distances to every context row, contrast-normalised: P (B, N, NC, M) and the norm.

    norm None: the first rows are the context, and the norm is learned from them.
    """
    D = _distances(rows, context)
    M = D.shape[-1]
    learn = norm is None
    if learn:
        i = torch.arange(M, device=D.device)
        D[:, i, :, i] = 0
        pairs = M * max(1, M - 1)                     # the M zeros on the diagonal do not count
        mean = (D[:, :M].sum((1, 3), keepdim=True) / pairs).clamp(min=1e-6)
    else:
        mean = norm.mean
    linear = D / mean
    log = torch.log(linear + 0.02)
    if learn:
        zero = math.log(0.02)                         # value of the diagonal
        inner, inner_log = linear[:, :M], log[:, :M]
        spread = ((inner - 1).abs().sum((1, 3), keepdim=True) - M) / pairs
        log_mean = (inner_log.sum((1, 3), keepdim=True) - M * zero) / pairs
        log_square = (inner_log.pow(2).sum((1, 3), keepdim=True) - M * zero ** 2) / pairs
        log_std = (log_square - log_mean ** 2).clamp(min=0).sqrt()
        norm = Norm(mean, spread.clamp(min=0.01), log_mean, log_std.clamp(min=0.01))
    P = torch.cat([((linear - 1) / norm.spread).clamp(max=30),
                   ((log - norm.log_mean) / norm.log_std).clamp(-15, 15)], 2)
    return P, norm


def _neighbours(P: Tensor, n_own: int) -> Tensor:
    """
    Distance to the nearest neighbour and to four further ones, for all views: (B, N, 5 * NV).

    n_own: how many of the first rows are part of the context.
    """
    m = P.shape[-1] - 1                               # neighbours of a context row
    last = m - 1
    ranks = [0, min(4, last), min(max(5, m // 20), last),
             min(max(m // 7, 6), last), min(max(m * 2 // 5, 7), last)]
    # sorted, a full sort is twice as slow
    nearest = P[:, :, :NV].topk(ranks[-1] + 2, largest=False).values
    ranks = torch.tensor(ranks, device=P.device)
    # a context row is its own nearest neighbour, skip that entry
    own, further = nearest[:, :n_own], nearest[:, n_own:]
    return torch.cat([own[..., ranks + 1], further[..., ranks]], 1).flatten(2)


@torch.no_grad()
def compare(Z: Tensor, W: Tensor, M: int,
            context: Context | None = None) -> tuple[Tensor, Tensor, Context]:
    """
    Compare rows with the context: P (B, N, NC, M), R (B, N, NR) and the context.

    context None: the first M rows are the context.
    Pass the returned context to compare further rows with it.
    """
    first = context is None
    if first:
        std = W[:, :M].std(1, unbiased=False, keepdim=True)
        std = torch.where(std < 1e-6, torch.ones_like(std), std)
        context = Context(std, _sorted_columns(Z[:, :M]),
                          _sorted_columns((W[:, :M] / std).clamp(-30, 30)))
    n_own = M if first else 0
    own = (torch.arange(Z.shape[1], device=Z.device) < n_own).float()
    rank, column_evidence = _cells(Z, context.sorted_z, own)
    _, axis_evidence = _cells((W / context.axis_std).clamp(-30, 30), context.sorted_w, own)
    gauss = torch.special.ndtri(rank.double().clamp(1e-4, 1 - 1e-4)).float()
    views = [Z, gauss, rank, W]
    if first:
        context.views = [view[:, :M] for view in views]
    P, context.norm = _pairs(views, context.views, context.norm)
    neighbour_evidence = torch.asinh(_neighbours(P, n_own)) * 0.5
    return P, torch.cat([column_evidence, axis_evidence, neighbour_evidence], -1), context


def table_facts(context: Context, dimension: Tensor) -> Tensor:
    """Facts about the whole table, g (B, NG). dimension (B,): effective dimension."""
    B, M, d = context.views[0].shape
    one = torch.ones(B, 1, device=dimension.device)
    return torch.cat([context.norm.spread[:, 0, :, 0].log() * 0.3, one * math.log(min(d, 256)) / 4,
                      one * math.log(M) / 7, dimension.view(B, 1).float()], 1)


def evidence(Z: Tensor, W: Tensor, dimension: Tensor, M: int) -> tuple[Tensor, Tensor, Tensor]:
    """Everything the network needs: Z, W (B, N, d), dimension (B,) -> P, R, g."""
    P, R, context = compare(Z, W, M)
    return P, R, table_facts(context, dimension.to(Z.device))
