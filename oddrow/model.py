"""
OddRow network.

Softmax attention computes A_ij = exp(l_ij) / Z_i and throws Z_i away. If the
logits are negative distances, Z_i = sum_j exp(-dist_ij) is a kernel density
estimate of row i, which is exactly what outlier detection needs. So we keep it:

    F_i = log Z_i - log(#rows)     how dense is the surrounding of row i?
    L_i = sum_j A_ij F_j           how dense is it around its neighbours?

F alone behaves like KDE or k-NN distance, F - L like the local outlier factor.
Which distance and which bandwidth to use is predicted per row and per head, so
the network chooses and mixes detectors by looking at the table.

Shapes: B tables, N rows, M context rows, H heads, D numbers per head.
P, R and g are explained in features.py. The names of the layers are those in the weight file.
"""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .features import NC, NG, NR, NV


class DensityAttention(torch.autograd.Function):
    """
    Attention over distances that also returns log Z.

    P (B, N, NC, M) distances, beta (B, N, H, NC) inverse bandwidths, q (B, N, H, D) and
    k (B, M, H, D) content, trust (B, M, H) in each context row, v (B, M, H, D) values.
    Returns the attended values (B, N, H, D), log Z (B, N, H) and the density around the
    neighbours (B, N, H).

    The hand-written backward keeps a single half-precision tensor per layer.
    """

    @staticmethod
    def forward(ctx, P: Tensor, beta: Tensor, q: Tensor, k: Tensor, trust: Tensor, v: Tensor,
                selfmask: bool) -> tuple[Tensor, Tensor, Tensor]:
        with torch.autocast(P.device.type, enabled=False):      # distances need full precision
            return DensityAttention._forward(ctx, P, beta, q, k, trust, v, selfmask)

    @staticmethod
    def _forward(ctx, P: Tensor, beta: Tensor, q: Tensor, k: Tensor, trust: Tensor, v: Tensor,
                 selfmask: bool) -> tuple[Tensor, Tensor, Tensor]:
        M, D = k.shape[1], k.shape[-1]
        logits = -torch.matmul(beta.float(), P)
        logits += torch.einsum("bnhd,bmhd->bnhm", q.float() / math.sqrt(D), k.float())
        logits += trust.float().transpose(1, 2).unsqueeze(1)
        if selfmask:                                   # a row must not vouch for itself
            i = torch.arange(M, device=P.device)
            logits[:, i, :, i] = float("-inf")
        log_z = torch.logsumexp(logits, -1)
        A = logits.sub_(log_z.unsqueeze(-1)).exp_()
        v = v.float()
        out = torch.einsum("bnhm,bmhd->bnhd", A, v)
        around = torch.einsum("bnhm,bmh->bnh", A, log_z[:, :M] - math.log(M))
        ctx.save_for_backward(P, q, k, v, A.half() if A.is_cuda else A, out, log_z, around)
        return out, log_z, around

    @staticmethod
    def backward(ctx, grad_out: Tensor, grad_log_z: Tensor, grad_around: Tensor) -> tuple:
        P, q, k, v, A, out, log_z, around = ctx.saved_tensors
        q, k, A = q.float(), k.float(), A.float()
        M, D = k.shape[1], k.shape[-1]
        density = log_z[:, :M] - math.log(M)
        # log Z of a context row is used twice: directly and as density around its neighbours
        grad_z = grad_log_z.clone()
        grad_z[:, :M] += torch.einsum("bnhm,bnh->bmh", A, grad_around)
        grad_v = torch.einsum("bnhm,bnhd->bmhd", A, grad_out)
        # gradient of the logits: A * (value - mean value) for both averages, A for log Z
        grad = torch.einsum("bnhd,bmhd->bnhm", grad_out, v)
        grad += (grad_z - (grad_out * out).sum(-1) - grad_around * around).unsqueeze(-1)
        grad += grad_around.unsqueeze(-1) * density.transpose(1, 2).unsqueeze(1)
        grad *= A
        scale = 1 / math.sqrt(D)
        return (None,
                -torch.matmul(grad, P.transpose(2, 3)),
                torch.einsum("bnhm,bmhd->bnhd", grad, k) * scale,
                torch.einsum("bnhm,bnhd->bmhd", grad, q) * scale,
                grad.sum(1).transpose(1, 2),
                grad_v,
                None)


def _look(P: Tensor, beta: Tensor, q: Tensor, k: Tensor, trust: Tensor, v: Tensor,
          first: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
    """
    DensityAttention without gradients, for a block of n rows that fits into the processor cache.

    Same numbers, but one exp per pair instead of two. One table, heads first:
    P (n, NC, M), beta (n, H, NC), q (H, n, D), k (H, D, M), trust (H, 1, M),
    v (H, M, .) with ones in the last column.
    first: position of the first row in the context, if the rows are part of it.
    Returns the weights E (H, n, M) before normalisation, the sums E v (H, n, .)
    and log Z (H, n, 1).
    """
    logits = P.new_empty(q.shape[0], len(P), P.shape[2])
    torch.sub(trust, torch.bmm(beta, P).transpose(0, 1), out=logits)
    logits.baddbmm_(q, k)
    if first is not None:
        i = torch.arange(len(P), device=P.device)
        logits[:, i, i + first] = float("-inf")
    top = logits.amax(-1, keepdim=True)
    E = logits.sub_(top).exp_()
    sums = torch.bmm(E, v)
    return E, sums, top + sums[..., -1:].log()


class Block(nn.Module):
    """One layer: density attention, a summary of the whole table and a feed-forward part."""

    def __init__(self, dm: int, H: int, dv: int, ff: int):
        super().__init__()
        self.H, self.dv = H, dv
        self.n1, self.n2 = nn.LayerNorm(dm), nn.LayerNorm(dm)
        self.beta = nn.Linear(dm, H * NC)
        self.trust = nn.Linear(dm, H)
        self.q, self.k = nn.Linear(dm, H * dv, bias=False), nn.Linear(dm, H * dv, bias=False)
        self.v = nn.Linear(dm, H * dv, bias=False)
        self.out = nn.Linear(H * dv + 3 * H, dm)
        self.glob = nn.Linear(2 * dm, dm)
        self.ff = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
        self._initialise()

    @torch.no_grad()
    def _initialise(self) -> None:
        self.beta.weight.mul_(0.3)
        bias = torch.full((self.H, NC), -3.0)
        for h in range(self.H):                        # every head starts with its own view
            bias[h, h % NV] = 1.0 + 0.7 * (h // NV)
            bias[h, NV + h % NV] = 1.0
        self.beta.bias.copy_(bias.flatten())
        self.trust.weight.mul_(0.1)
        self.trust.bias.zero_()
        nn.init.zeros_(self.ff[2].weight)
        nn.init.zeros_(self.ff[2].bias)
        self.out.weight.mul_(0.3)
        self.glob.weight.mul_(0.1)

    def forward(self, h: Tensor, P: Tensor, M: int, selfmask: bool) -> Tensor:
        """h (B, N, dm) -> (B, N, dm), used for training."""
        B, N, _ = h.shape
        H, D = self.H, self.dv
        x = self.n1(h)
        c = x[:, :M]
        out, log_z, around = DensityAttention.apply(
            P, F.softplus(self.beta(x)).view(B, N, H, NC), self.q(x).view(B, N, H, D),
            self.k(c).view(B, M, H, D), self.trust(c), self.v(c).view(B, M, H, D), selfmask)
        return self._update(h, out, log_z - math.log(M), around, M)[0]

    def _update(self, h: Tensor, out: Tensor, density: Tensor, around: Tensor, M: int,
                seen: tuple | None = None) -> tuple[Tensor, tuple]:
        """
        Add what the attention found to h.

        seen: what an earlier call returned for the context. None: the first M rows are the context.
        """
        if seen is None:
            mean, std = density[:, :M].mean(1, True), density[:, :M].std(1, keepdim=True)
        else:
            mean, std, summary = seen
        z = (density - mean) / (std + 0.1)
        found = [out.flatten(2), density * 0.25, around * 0.25, z.clamp(-12, 12) * 0.5]
        h = h + self.out(torch.cat(found, -1))
        if seen is None:
            c = h[:, :M]
            summary = self.glob(torch.cat([c.mean(1), c.std(1)], -1)).unsqueeze(1)
        h = h + summary
        return h + self.ff(self.n2(h)), (mean, std, summary)

    def infer(self, h: Tensor, P: Tensor, step: int,
              seen: tuple | None = None) -> tuple[Tensor, tuple]:
        """forward for one table without gradients: h (1, N, dm), P (N, NC, M)."""
        n, M, D = h.shape[1], P.shape[-1], self.dv

        def heads(x: Tensor) -> Tensor:
            return x.view(n, self.H, -1).transpose(0, 1)

        x = self.n1(h[0])
        beta = F.softplus(self.beta(x)).view(n, self.H, NC)
        q = heads(self.q(x)) / math.sqrt(D)
        if seen is None:
            k, trust = heads(self.k(x)).transpose(1, 2), heads(self.trust(x)).transpose(1, 2)
            v = F.pad(heads(self.v(x)), (0, 1), value=1.0)
            blocks = [_look(P[i:i + step], beta[i:i + step], q[:, i:i + step], k, trust, v, i)
                      for i in range(0, n, step)]
            E, sums, log_z = zip(*blocks)
            sums, density = torch.cat(sums, 1), torch.cat(log_z, 1) - math.log(M)
            # the density is only known now, so it joins the values as a column before the ones
            around = torch.cat([torch.bmm(e, density) for e in E], 1)
            sums = torch.cat([sums[..., :D], around, sums[..., D:]], -1)
            v = torch.cat([v[..., :D], density, v[..., D:]], -1)
            stats = None
        else:
            k, trust, v, stats = seen
            _, sums, log_z = _look(P, beta, q, k, trust, v)
            density = log_z - math.log(M)
        average = sums / sums[..., -1:]

        def rows(x: Tensor) -> Tensor:
            return x.transpose(0, 1).unsqueeze(0)

        h, stats = self._update(h, rows(average[..., :D]), rows(density).flatten(2),
                                rows(average[..., D:D + 1]).flatten(2), M, stats)
        return h, (k, trust, v, stats)


class OddRowNet(nn.Module):
    """
    The whole network: evidence in, one logit per row out, larger means more unusual.

    dm: width, H: heads, dv: numbers per head, ff: width of the feed-forward part.
    """

    def __init__(self, dm: int = 64, H: int = 8, dv: int = 8, ff: int = 128, layers: int = 4, **_):
        super().__init__()
        self.cfg = dict(dm=dm, H=H, dv=dv, ff=ff, layers=layers)
        self.inp = nn.Sequential(nn.Linear(2 * NR + NG + 1, ff), nn.GELU(), nn.Linear(ff, dm))
        self.hint = nn.Embedding(3, dm)                # 0 unknown, 1 known normal, 2 known outlier
        self.blocks = nn.ModuleList([Block(dm, H, dv, ff) for _ in range(layers)])
        self.norm = nn.LayerNorm(dm)
        self.head = nn.Linear(dm, 1)
        nn.init.zeros_(self.head.weight)

    def _start(self, R: Tensor, g: Tensor, hint: Tensor, M: int,
               seen: tuple | None = None) -> tuple[Tensor, tuple]:
        """Evidence per row -> first state h (B, N, dm)."""
        if seen is None:
            c = R[:, :M]
            known_normal = (hint[:, :M] == 1).float().mean(1, True)
            facts = torch.cat([g, known_normal], -1).unsqueeze(1)
            seen = c.mean(1, True), c.std(1, keepdim=True), facts
        mean, std, facts = seen
        z = ((R - mean) / (std + 0.02)).clamp(-10, 10)
        x = torch.cat([R, z * 0.5, facts.expand(-1, R.shape[1], -1)], -1)
        return self.inp(x) + self.hint(hint), seen

    def forward(self, P: Tensor, R: Tensor, g: Tensor, hint: Tensor, M: int,
                selfmask: bool = True) -> Tensor:
        """Logits (B, N). hint (B, N): 0 unknown, 1 known normal, 2 known outlier."""
        h, _ = self._start(R, g, hint, M)
        for block in self.blocks:
            h = block(h, P, M, selfmask)
        return self.head(self.norm(h)).squeeze(-1)

    @torch.inference_mode()
    def infer(self, P: Tensor, R: Tensor, g: Tensor, hint: Tensor, step: int,
              seen: list | None = None) -> tuple[Tensor, list]:
        """
        forward for one table, much faster: the context is processed once,
        further rows only look at it.

        seen None: the rows are the context itself.
        Pass the returned list to score further rows, at most step at a time.
        """
        if seen is None:
            seen = [None] * (len(self.blocks) + 1)
        h, start = self._start(R, g, hint, P.shape[-1], seen[0])
        new = [start]
        for block, known in zip(self.blocks, seen[1:]):
            h, state = block.infer(h, P[0], step, known)
            new.append(state)
        return self.head(self.norm(h))[0, :, 0], new
