"""Score the rows of one table with a trained network."""
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor

from .features import Context, Scale, apply_scale, compare, learn_scale, table_facts
from .model import OddRowNet

MAX_COLUMNS = 1024     # wider tables: every bag draws this many, the whitening is cubic in them


class Bag(NamedTuple):
    """One sample of context rows, already processed by the network."""
    rows: np.ndarray                  # which rows of the table
    columns: np.ndarray | slice       # which columns
    scale: Scale
    context: Context
    facts: Tensor
    seen: list                        # what every layer keeps of the context
    logits: np.ndarray                # scores of the context rows themselves


@torch.inference_mode()
def score_rows(net: OddRowNet, X: np.ndarray, new: np.ndarray | None = None,
               hint: np.ndarray | None = None, context: int = 1024, bags: int = 1, seed: int = 0,
               chunk: int | None = None) -> np.ndarray:
    """
    Returns one logit per row, larger means more unusual.

    new None : every row of X is scored without seeing itself.
    new given: its rows are compared with X.
    hint     : per row of X, 0 unknown, 1 known normal, 2 known outlier.
    Tables with more rows than context or more than MAX_COLUMNS columns are sampled bags times.
    """
    return Reference(net, X, hint, context, bags, seed).score(new, chunk)


class Reference:
    """
    The rows to compare with, already processed by the network.

    Scoring a few new rows then takes milliseconds. The arguments are those of `score_rows`.
    """

    @torch.inference_mode()
    def __init__(self, net: OddRowNet, X: np.ndarray, hint: np.ndarray | None = None,
                 context: int = 1024, bags: int = 1, seed: int = 0):
        self.net, self.X = net, X
        self.device = next(net.parameters()).device
        # on a CPU a block has to fit into the cache
        self.step = 128 if self.device.type == "cpu" else 8192
        hint = np.zeros(len(X), np.int64) if hint is None else np.asarray(hint, np.int64)
        rng = np.random.default_rng(seed)
        sampled = len(X) > context or X.shape[1] > MAX_COLUMNS
        self.bags = [self._bag(hint, context, rng) for _ in range(bags if sampled else 1)]

    def _bag(self, hint: np.ndarray, context: int, rng: np.random.Generator) -> Bag:
        """Draw context rows and columns if there are too many, and process them."""
        n, d = self.X.shape
        rows, columns = np.arange(n), slice(None)
        if n > context:
            # known outliers always stay in view
            outliers = np.where(hint == 2)[0]
            keep = rng.permutation(outliers)[:context // 4]
            others = np.setdiff1d(np.arange(n), outliers)
            rows = np.r_[keep, rng.choice(others, context - len(keep), replace=False)]
        if d > MAX_COLUMNS:
            columns = rng.choice(d, MAX_COLUMNS, replace=False)
        C = self.X[rows][:, columns]
        scale = learn_scale(C)
        P, R, near = compare(*self._tensors(C, scale), len(rows))
        facts = table_facts(near, torch.tensor([scale.dimension], device=self.device))
        known = torch.from_numpy(hint[rows])[None].to(self.device)
        logits, seen = self.net.infer(P, R, facts, known, self.step)
        return Bag(rows, columns, scale, near, facts, seen, logits.float().cpu().numpy())

    def _tensors(self, X: np.ndarray, scale: Scale) -> list[Tensor]:
        return [torch.from_numpy(a)[None].to(self.device) for a in apply_scale(X, scale)]

    @torch.inference_mode()
    def score(self, new: np.ndarray | None = None, chunk: int | None = None) -> np.ndarray:
        """Logits of new rows, averaged over the bags. new None: of the reference itself."""
        own, step = new is None, chunk or self.step
        T = self.X if own else new
        total, count = np.zeros(len(T)), np.zeros(len(T))
        for bag in self.bags:
            todo = np.arange(len(T))
            if own:                                # the context rows are already scored
                total[bag.rows] += bag.logits
                count[bag.rows] += 1
                todo = np.setdiff1d(todo, bag.rows)
            for i in range(0, len(todo), step):
                part = todo[i:i + step]
                Z, W = self._tensors(T[part][:, bag.columns], bag.scale)
                P, R, _ = compare(Z, W, len(bag.rows), bag.context)
                unknown = torch.zeros(1, len(part), dtype=torch.long, device=self.device)
                logits, _ = self.net.infer(P, R, bag.facts, unknown, step, bag.seen)
                total[part] += logits.float().cpu().numpy()
                count[part] += 1
        return total / np.maximum(count, 1)
