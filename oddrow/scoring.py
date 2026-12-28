"""Score the rows of one table with a trained network."""
import numpy as np
import torch

from .features import apply_scale, compare, learn_scale, table_facts

COLUMNS = 1024         # wider tables: every bag draws this many columns, the whitening is cubic in them


@torch.inference_mode()
def score_rows(net, Xtr, Xte=None, hint=None, context=1024, bags=1, seed=0, chunk=None):
    """
    Xte None : every row of Xtr is scored without seeing itself.
    Xte given: rows of Xte are compared with Xtr.
    hint     : per row of Xtr, 0 unknown, 1 known normal, 2 known outlier.
    Tables with more rows than context or more than COLUMNS columns are sampled bags times.
    Returns one logit per row, larger means more unusual.
    """
    return Reference(net, Xtr, hint, context, bags, seed).score(Xte, chunk)


class Reference:
    """The rows to compare with, already processed by the network. Scoring a few new rows then takes milliseconds."""

    @torch.inference_mode()
    def __init__(s, net, X, hint=None, context=1024, bags=1, seed=0):
        s.net, s.X, s.dev = net, X, next(net.parameters()).device
        s.step = 128 if s.dev.type == "cpu" else 8192     # on a CPU a block has to fit into the cache
        rng = np.random.default_rng(seed)
        n = len(X)
        hint = np.zeros(n, np.int64) if hint is None else np.asarray(hint, np.int64)
        wide = X.shape[1] > COLUMNS
        s.bags = []
        for b in range(bags if n > context or wide else 1):
            if n > context:
                lab = np.where(hint == 2)[0]                  # known outliers always stay in view
                lab = rng.permutation(lab)[:context // 4]
                rest = np.setdiff1d(np.arange(n), np.where(hint == 2)[0])
                c = np.r_[lab, rng.choice(rest, context - len(lab), replace=False)]
            else:
                c = np.arange(n)
            f = rng.choice(X.shape[1], COLUMNS, replace=False) if wide else slice(None)
            C = X[c][:, f]
            scale = learn_scale(C)
            P, R, near = compare(*s._view(C, scale), len(c))
            g = table_facts(near, torch.tensor([scale[-1]], device=s.dev))
            l, seen = net.infer(P, R, g, torch.from_numpy(hint[c])[None].to(s.dev), s.step)
            s.bags.append((c, f, scale, near, g, seen, l.float().cpu().numpy()))

    def _view(s, X, scale):
        return [torch.from_numpy(a)[None].to(s.dev) for a in apply_scale(X, scale)]

    @torch.inference_mode()
    def score(s, X=None, chunk=None):
        """X None: the rows of the reference itself."""
        own, T, step = X is None, s.X if X is None else X, chunk or s.step
        tot, cnt = np.zeros(len(T)), np.zeros(len(T))
        for c, f, scale, near, g, seen, l in s.bags:
            if own:
                tot[c] += l; cnt[c] += 1
            q = np.setdiff1d(np.arange(len(T)), c) if own else np.arange(len(T))
            for i in range(0, len(q), step):
                p = q[i:i + step]
                P, R, _ = compare(*s._view(T[p][:, f], scale), len(c), near)
                l, _ = s.net.infer(P, R, g, torch.zeros(1, len(p), dtype=torch.long, device=s.dev), step, seen)
                tot[p] += l.float().cpu().numpy(); cnt[p] += 1
        return tot / np.maximum(cnt, 1)
