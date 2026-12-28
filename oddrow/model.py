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
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import NC, NG, NR, NV


class DensityAttention(torch.autograd.Function):
    """
    P (B,N,NC,M) distances, beta (B,N,H,NC) inverse bandwidths, q/k content,
    t (B,M,H) trust in each context row, v values.
    Returns o (B,N,H,D), logZ (B,N,H), neighbour density (B,N,H).
    The hand-written backward keeps a single half-precision tensor per layer.
    """

    @staticmethod
    def forward(ctx, P, beta, q, k, t, v, selfmask):
        with torch.autocast(P.device.type, enabled=False):      # distances need full precision
            return DensityAttention._forward(ctx, P, beta, q, k, t, v, selfmask)

    @staticmethod
    def _forward(ctx, P, beta, q, k, t, v, selfmask):
        B, N, H, D = q.shape
        M = k.shape[1]
        l = -torch.matmul(beta.float(), P)
        l += torch.einsum("bnhd,bmhd->bnhm", q.float() / math.sqrt(D), k.float())
        l += t.float().transpose(1, 2).unsqueeze(1)
        if selfmask:                                   # a row must not vouch for itself
            i = torch.arange(M, device=P.device)
            l[:, i, :, i] = float("-inf")
        lz = torch.logsumexp(l, -1)
        A = l.sub_(lz.unsqueeze(-1)).exp_()
        v = v.float()
        o = torch.einsum("bnhm,bmhd->bnhd", A, v)
        nb = torch.einsum("bnhm,bmh->bnh", A, lz[:, :M] - math.log(M))
        ctx.save_for_backward(P, q, k, v, A.half() if A.is_cuda else A, o, lz, nb)
        return o, lz, nb

    @staticmethod
    def backward(ctx, go, glz, gnb):
        P, q, k, v, A, o, lz, nb = ctx.saved_tensors
        q, k, A = q.float(), k.float(), A.float()
        D, M = q.shape[-1], k.shape[1]
        f = lz[:, :M] - math.log(M)
        G = glz.clone()
        G[:, :M] += torch.einsum("bnhm,bnh->bmh", A, gnb)
        c0 = G - (go * o).sum(-1) - gnb * nb
        gv = torch.einsum("bnhm,bnhd->bmhd", A, go)
        gl = torch.einsum("bnhd,bmhd->bnhm", go, v)
        gl += c0.unsqueeze(-1)
        gl += gnb.unsqueeze(-1) * f.transpose(1, 2).unsqueeze(1)
        gl *= A
        r = 1 / math.sqrt(D)
        return (None, -torch.matmul(gl, P.transpose(2, 3)),
                torch.einsum("bnhm,bmhd->bnhd", gl, k) * r,
                torch.einsum("bnhm,bnhd->bmhd", gl, q) * r,
                gl.sum(1).transpose(1, 2), gv, None)


def _look(P, beta, q, k, t, v, me=None):
    """
    DensityAttention without gradients: same numbers, but one exp per pair instead of two, for blocks of rows
    that fit into the processor cache. One table, heads first: P (n,NC,M), beta (n,H,NC), q (H,n,D), k (H,D,M),
    t (H,1,M), v (H,M,.) with ones in the last column. me: position of the first row in the context, if it is part of it.
    -> E (H,n,M) weights before normalisation, sums E v (H,n,.), log Z (H,n,1)
    """
    l = P.new_empty(q.shape[0], len(P), P.shape[2])
    torch.sub(t, torch.bmm(beta, P).transpose(0, 1), out=l)
    l.baddbmm_(q, k)
    if me is not None:
        i = torch.arange(len(P), device=P.device)
        l[:, i, i + me] = float("-inf")
    top = l.amax(-1, keepdim=True)
    E = l.sub_(top).exp_()
    r = torch.bmm(E, v)
    return E, r, top + r[..., -1:].log()


class Block(nn.Module):
    def __init__(s, dm, H, dv, ff):
        super().__init__()
        s.H, s.dv = H, dv
        s.n1, s.n2 = nn.LayerNorm(dm), nn.LayerNorm(dm)
        s.beta = nn.Linear(dm, H * NC)
        s.trust = nn.Linear(dm, H)
        s.q, s.k = nn.Linear(dm, H * dv, bias=False), nn.Linear(dm, H * dv, bias=False)
        s.v = nn.Linear(dm, H * dv, bias=False)
        s.out = nn.Linear(H * dv + 3 * H, dm)
        s.glob = nn.Linear(2 * dm, dm)
        s.ff = nn.Sequential(nn.Linear(dm, ff), nn.GELU(), nn.Linear(ff, dm))
        with torch.no_grad():
            s.beta.weight.mul_(0.3)
            b = torch.full((H, NC), -3.0)
            for h in range(H):                         # every head starts with its own view
                b[h, h % NV] = 1.0 + 0.7 * (h // NV)
                b[h, NV + h % NV] = 1.0
            s.beta.bias.copy_(b.flatten())
            s.trust.weight.mul_(0.1); s.trust.bias.zero_()
            nn.init.zeros_(s.ff[2].weight); nn.init.zeros_(s.ff[2].bias)
            s.out.weight.mul_(0.3); s.glob.weight.mul_(0.1)

    def forward(s, h, P, M, selfmask):
        B, N, _ = h.shape
        H, dv = s.H, s.dv
        x = s.n1(h)
        c = x[:, :M]
        o, lz, nb = DensityAttention.apply(
            P, F.softplus(s.beta(x)).view(B, N, H, NC), s.q(x).view(B, N, H, dv),
            s.k(c).view(B, M, H, dv), s.trust(c), s.v(c).view(B, M, H, dv), selfmask)
        return s._update(h, o, lz - math.log(M), nb, M)[0]

    def _update(s, h, o, f, nb, M, seen=None):
        mean, std, glob = seen or (f[:, :M].mean(1, True), f[:, :M].std(1, keepdim=True), None)
        z = (f - mean) / (std + 0.1)
        h = h + s.out(torch.cat([o.flatten(2), f * 0.25, nb * 0.25, z.clamp(-12, 12) * 0.5], -1))
        if glob is None:
            hc = h[:, :M]
            glob = s.glob(torch.cat([hc.mean(1), hc.std(1)], -1)).unsqueeze(1)
        h = h + glob
        return h + s.ff(s.n2(h)), (mean, std, glob)

    def infer(s, h, P, step, seen=None):
        """forward for one table (1,N,.) without gradients, see OddRowNet.infer"""
        n, M, D = h.shape[1], P.shape[-1], s.dv
        heads = lambda x: x.view(n, s.H, -1).transpose(0, 1)
        x = s.n1(h[0])
        beta, q = F.softplus(s.beta(x)).view(n, s.H, NC), heads(s.q(x)) / math.sqrt(D)
        if seen is None:
            k, t = heads(s.k(x)).transpose(1, 2), heads(s.trust(x)).transpose(1, 2)
            v = F.pad(heads(s.v(x)), (0, 1), value=1.0)
            E, r, lz = zip(*[_look(P[i:i + step], beta[i:i + step], q[:, i:i + step], k, t, v, i)
                             for i in range(0, n, step)])
            r, f = torch.cat(r, 1), torch.cat(lz, 1) - math.log(M)
            r = torch.cat([r[..., :D], torch.cat([torch.bmm(e, f) for e in E], 1), r[..., D:]], -1)
            v, stats = torch.cat([v[..., :D], f, v[..., D:]], -1), None
        else:
            k, t, v, stats = seen
            _, r, lz = _look(P, beta, q, k, t, v)
            f = lz - math.log(M)
        r = r / r[..., -1:]
        rows = lambda a: a.transpose(0, 1).unsqueeze(0)
        h, stats = s._update(h, rows(r[..., :D]), rows(f).flatten(2), rows(r[..., D:D + 1]).flatten(2), M, stats)
        return h, (k, t, v, stats)


class OddRowNet(nn.Module):
    def __init__(s, dm=64, H=8, dv=8, ff=128, layers=4, **_):
        super().__init__()
        s.cfg = dict(dm=dm, H=H, dv=dv, ff=ff, layers=layers)
        s.inp = nn.Sequential(nn.Linear(2 * NR + NG + 1, ff), nn.GELU(), nn.Linear(ff, dm))
        s.hint = nn.Embedding(3, dm)                   # 0 unknown, 1 known normal, 2 known outlier
        s.blocks = nn.ModuleList([Block(dm, H, dv, ff) for _ in range(layers)])
        s.norm = nn.LayerNorm(dm)
        s.head = nn.Linear(dm, 1)
        nn.init.zeros_(s.head.weight)

    def _start(s, R, g, hint, M, seen=None):
        c = R[:, :M]
        mean, std, g = seen or (c.mean(1, True), c.std(1, keepdim=True),
                                torch.cat([g, (hint[:, :M] == 1).float().mean(1, True)], -1).unsqueeze(1))
        z = ((R - mean) / (std + 0.02)).clamp(-10, 10)
        return s.inp(torch.cat([R, z * 0.5, g.expand(-1, R.shape[1], -1)], -1)) + s.hint(hint), (mean, std, g)

    def forward(s, P, R, g, hint, M, selfmask=True):
        h, _ = s._start(R, g, hint, M)
        for b in s.blocks:
            h = b(h, P, M, selfmask)
        return s.head(s.norm(h)).squeeze(-1)

    @torch.inference_mode()
    def infer(s, P, R, g, hint, step, seen=None):
        """
        forward for one table, much faster: the context is processed once, further rows only look at it.
        seen None: the rows are the context itself. Pass the returned seen to score further rows, step at a time.
        """
        new = [None] * (len(s.blocks) + 1)
        seen = seen or new
        h, new[0] = s._start(R, g, hint, P.shape[-1], seen[0])
        for i, b in enumerate(s.blocks):
            h, new[i + 1] = b.infer(h, P[0], step, seen[i + 1])
        return s.head(s.norm(h))[0, :, 0], new
