"""
The pictures of HOW_IT_WORKS.md, and a check of every formula in it.

    pip install matplotlib && python docs/idea.py
"""
import os
import sys

import matplotlib
import numpy as np
from scipy.special import logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

PAPER, INK, FAINT, MINT, GREEN, RED = "#FCFDF8", "#17301F", "#5F7A68", "#A9CBB3", "#1C4A34", "#C62F17"
SURE = LinearSegmentedColormap.from_list("", ["#F3F8F1", "#CFE3D2", "#8FBBA0", "#4B8767", "#1C4A34"])     # light: usual, dark: unusual
for f in font_manager.findSystemFonts():
    if os.path.basename(f) in ("Inter-Regular.otf", "Inter-SemiBold.otf", "Inter-Bold.otf"):
        font_manager.fontManager.addfont(f)
FONT = "Inter" if any(f.name == "Inter" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 11, "text.color": INK, "axes.labelcolor": FAINT, "figure.facecolor": PAPER,
                     "axes.facecolor": PAPER, "axes.edgecolor": "#B9D3BF", "xtick.color": FAINT, "ytick.color": FAINT,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 12, "axes.titleweight": 600,
                     "axes.titlelocation": "left"})
dist = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=-1)


def attend(l):
    lz = logsumexp(l, 1)
    return np.exp(l - lz[:, None]), lz


def formulas():
    r = np.random.default_rng(0)
    C, Q, b = r.normal(size=(400, 3)), r.normal(size=(50, 3)) * 2, 3.
    D = dist(Q, C); A, lz = attend(-b * D); f = lz - np.log(len(C))
    near = lambda x, y, eps=1e-9: np.abs(x - y).max() < eps
    assert near(attend(7 - b * D)[0], A)                                        # softmax ignores a shift of the whole row
    assert near(f, np.log(np.exp(-b * D).mean(1)))                              # f is a log kernel density
    assert near(lz, -(A * b * D).sum(1) - (A * np.log(A)).sum(1))               # minus mean distance, plus entropy
    assert near(-logsumexp(-1000 * D, 1) / 1000, D.min(1), 1e-3)                # narrow kernel: distance to the nearest row
    S = dist(C, C); np.fill_diagonal(S, np.inf); g = logsumexp(-b * S, 1) - np.log(len(C))
    assert near(np.exp(A @ g - f), np.prod(np.exp(g) ** A, 1) / np.exp(f), 1e-6)     # density of the neighbours over own density
    p0, p1 = r.random((2, 1000))
    s = np.linspace(-9, 9, 20001)                                               # balanced loss: the best score is the log density ratio
    for u, v in zip(p1[:20], p0[:20]):
        assert abs(s[np.argmin(u * np.logaddexp(0, -s) + v * np.logaddexp(0, s))] - np.log(u / v)) < 1e-3
    assert (np.argsort(p1 / p0) == np.argsort(p1 / (.8 * p0 + .2 * p1))).all()  # outliers in the reference keep the ideal order


def two_rows():
    """Two rows with identical attention weights, one of them far from everything."""
    r = np.random.default_rng(3); u = np.array([1, 1]) / 2 ** .5; v = np.array([1, -1]) / 2 ** .5
    C = np.sort(r.uniform(-3.6, 3.6, 34))[:, None] * u
    Q = np.array([.5 * u, .5 * u + 2.1 * v])
    A, lz = attend(-1.2 * dist(Q, C) ** 2)
    assert np.abs(A[0] - A[1]).max() < 1e-12
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(10.6, 3.7), width_ratios=[1.15, 1.5, .75])
    a.scatter(*C.T, s=26, color=MINT, zorder=2); a.set_aspect("equal")
    for q, col, n, dx in (Q[0], GREEN, "A", (-15, 7)), (Q[1], RED, "B", (9, -4)):
        for i in np.argsort(-A[0])[:7]:
            a.plot(*np.array([q, C[i]]).T, color=col, lw=.4 + 9 * A[0][i], alpha=.35, solid_capstyle="round", zorder=1)
        a.scatter(*q, s=95, color=col, edgecolor=PAPER, lw=2, zorder=4)
        a.annotate(n, q, dx, textcoords="offset points", color=INK, weight=700, size=13)
    a.set(title="Two rows and their neighbours", xlabel="column 1", ylabel="column 2", xticks=[], yticks=[], xlim=(-3, 3), ylim=(-3, 3))
    x = np.arange(len(C))
    for k, (col, n) in enumerate(((GREEN, "A"), (RED, "B"))):
        b.bar(x + (k - .5) * .42, A[k], .36, color=col, label=f"row {n}")
    s = np.where(A[0] > 1e-3)[0]
    b.set(title="Attention weights: the same", xlabel="row of the table", ylabel="weight", xlim=(s[0] - 1, s[-1] + 1), xticks=[])
    b.legend(frameon=False, loc="upper right", handlelength=1, labelcolor=INK)
    f = lz - np.log(len(C))
    c.bar([0, 1], f, .55, color=[GREEN, RED])
    for i in (0, 1):
        c.text(i, f[i] - .12, f"{f[i]:.1f}".replace("-", "−"), ha="center", va="top", weight=600)
        c.text(i, .12, f"row {'AB'[i]}", ha="center", color=FAINT)
    c.set(title="log Z: far apart", xticks=[], yticks=[], ylim=(f.min() - .7, .7)); c.spines["left"].set_visible(False); c.spines["bottom"].set_visible(False)
    fig.tight_layout(w_pad=2.2); fig.savefig(f"{ROOT}/docs/idea_logz.png", dpi=180); plt.close(fig)
    return f


def maps():
    """The same table seen by log Z, by the comparison with the neighbours, and by the trained network."""
    from oddrow import OddRow
    r = np.random.default_rng(1)
    rows = lambda k: np.r_[r.normal((-2.2, 0), .22, (220 * k, 2)), r.normal((1.9, 0), 1., (180 * k, 2))]
    C, fresh = rows(1), rows(5)                                                 # reference rows, and 2,000 new normal rows to rank against
    P = np.array([[-2.2, 1.25], [2.9, -1.35]])                                  # just outside the tight group, inside the loose one
    n = 110; gx, gy = np.linspace(-4, 5, n), np.linspace(-3.2, 3.2, n); G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    b = 5.
    S = dist(C, C); np.fill_diagonal(S, np.inf); g = logsumexp(-b * S, 1) - np.log(len(C))

    def views(X):
        A, lz = attend(-b * dist(X, C)); f = lz - np.log(len(C))
        return [-f, A @ g - f, -model.score_samples(X)]

    model = OddRow(random_state=0).fit(C, np.ones(len(C)))
    grid, own, pts = views(G), views(fresh), views(P)
    fig, axs = plt.subplots(1, 3, figsize=(10.6, 4.05), sharey=True)
    steps = [0, .5, .75, .9, .95, .98, .99, .995, 1.001]
    for ax, m, c, p, t in zip(axs, grid, own, pts, ("log Z alone", "log Z against the neighbours", "OddRow, trained")):
        share = lambda v: np.searchsorted(np.sort(c), v) / len(c)               # same colours in all maps: share of normal rows that are less unusual
        im = ax.contourf(gx, gy, share(m).reshape(n, n), steps, cmap=SURE, norm=BoundaryNorm(steps, 256))
        ax.scatter(*C.T, s=5, color=INK, alpha=.45, lw=0)
        for q, name in zip(P, "PQ"):
            ax.scatter(*q, s=70, color=RED if name == "P" else PAPER, edgecolor=INK if name == "Q" else PAPER, lw=1.6, zorder=4)
            ax.annotate(name, q, (0, 9), textcoords="offset points", ha="center", weight=700, size=10.5,
                        bbox=dict(boxstyle="round,pad=.25", fc=PAPER, ec="none", alpha=.9))
        a, b = 1 - share(p)
        ax.set(title=t, xticks=[], yticks=[]); [s.set_visible(False) for s in ax.spines.values()]
        ax.set_xlabel(f"P: top {a:.1%}     Q: top {b:.1%}", color=INK, weight=600, labelpad=7)
        print(t, "| P and Q among the most unusual", np.round([a, b], 4), "of 2,000 new normal rows")
    fig.tight_layout(w_pad=1.2, rect=(0, .13, 1, 1))
    bar = fig.colorbar(im, cax=fig.add_axes([.335, .115, .33, .03]), orientation="horizontal", spacing="uniform", ticks=steps[1:-1])
    bar.ax.set_xticklabels([f"{x:.1%}".replace(".0%", "%") for x in steps[1:-1]], size=9); bar.outline.set_visible(False); bar.ax.tick_params(length=0)
    fig.text(.325, .13, "more unusual than … of the normal rows", ha="right", va="center", size=9.5, color=FAINT)
    fig.savefig(f"{ROOT}/docs/idea_maps.png", dpi=180); plt.close(fig)


def training():
    """How a public table becomes an exercise. The rows are made up."""
    head = ["amount", "hour", "items", "days", "returned"]
    rows = [[24, 14, 2, 3, "no"], [31, 11, 1, 2, "no"], [18, 19, 1, 4, "yes"], [27, 16, 3, 3, "no"], [95, 3, 1, 1, "yes"],
            [22, 12, 2, 3, "no"], [29, 15, 2, 2, "no"], [88, 2, 1, 1, "yes"]]
    fig, ax = plt.subplots(figsize=(10.6, 3.9)); ax.set(xlim=(0, 106), ylim=(39, 0)); ax.axis("off")
    W, H, y = 5.7, 3.3, 8

    def table(x, keep, title, sub, hidden=False, mark=None):
        ax.text(x, y - 5.6, title, weight=700, size=12.5); ax.text(x, y - 3.1, sub, color=FAINT, size=10)
        ax.add_patch(plt.Rectangle((x + 4 * W, y - 1.6), W, H * (len(keep) + 1), fc="none" if hidden else "#DDEFE0", ec=FAINT if hidden else "none",
                                   ls=(0, (4, 3)), lw=1, zorder=0))
        for i in range(-1, len(keep)):
            yy = y + (i + 1) * H
            if i >= 0:
                ax.plot([x, x + 5 * W], [yy - H / 2] * 2, color="#D5E3D6", lw=.8, zorder=1)
            for j in range(5):
                v = head[j] if i < 0 else rows[keep[i]][j]
                v, yes = ("?" if i >= 0 else v) if hidden and j == 4 else v, v == "yes"
                ax.text(x + (j + .5) * W, yy, v, ha="center", va="center", size=8.4 if i < 0 else 10, weight=600 if i < 0 or v == "yes" else 400,
                        color=FAINT if i < 0 or v == "?" else RED if yes else INK)
            if i == mark:
                ax.add_patch(plt.Rectangle((x, yy - H / 2), 5 * W, H, fill=False, ec=RED, lw=1.8, zorder=5))

    keep = [0, 1, 3, 4, 5, 6]
    table(.8, range(8), "1  Take a real table", "and choose a column")
    table(38.7, keep, "2  Make one value rare", "by dropping most of its rows")
    table(76.6, keep, "3  Hide the column", "and ask for the rare rows", hidden=True, mark=3)
    for x in (30.6, 68.5):
        ax.annotate("", (x + 6.6, 19), (x + .6, 19), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, mutation_scale=16))
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f"{ROOT}/docs/idea_training.png", dpi=180); plt.close(fig)


def network():
    """Section 4 written out step by step, compared with the released network. -> its parameters, part by part"""
    import torch
    from torch.nn.functional import softplus
    from oddrow.estimator import load_model
    from oddrow.features import evidence, standardise
    net = load_model()
    count = lambda *parts: sum(p.numel() for m in parts for p in m.parameters())
    b = net.blocks[0]
    size = {"input": count(net.inp), "labels": count(net.hint), "attention": count(b.beta, b.trust, b.q, b.k, b.v, b.out), "summary": count(b.glob),
            "feed-forward": count(b.ff), "norms": count(b.n1, b.n2), "output": count(net.norm, net.head), "layers": len(net.blocks), "total": count(net)}
    M, X = 200, np.random.default_rng(0).normal(size=(230, 5))                  # 200 reference rows, 30 further rows
    Z, W, spec = standardise(X, M)
    P, R, g = evidence(torch.tensor(Z)[None], torch.tensor(W)[None], torch.tensor([spec]), M)
    label = torch.zeros(1, len(X), dtype=torch.long)
    with torch.no_grad():
        want = net(P, R, g, label, M)[0]
        P, R = P[0], R[0]                                                       # (rows, 12, M) and (rows, 60)
        rel = ((R - R[:M].mean(0)) / (R[:M].std(0) + .02)).clamp(-10, 10)
        table = torch.cat([g[0], torch.zeros(1)]).expand(len(X), -1)            # nine facts, and the share of rows known to be normal
        x = torch.cat([R, rel / 2, table], 1); assert x.shape[1] == 130
        h = net.inp(x) + net.hint(label[0])
        for b in net.blocks:
            x = b.n1(h); heads = lambda a: a.view(len(a), 16, -1)
            beta, q, k, v, t = heads(softplus(b.beta(x))), heads(b.q(x)), heads(b.k(x[:M])), heads(b.v(x[:M])), b.trust(x[:M])
            l = -torch.einsum("ihc,icj->ihj", beta, P) + torch.einsum("ihd,jhd->ihj", q, k) / 8 ** .5 + t.T
            l[range(M), :, range(M)] = -torch.inf                               # a row does not vouch for itself
            f = l.logsumexp(-1) - np.log(M); A = l.softmax(-1)
            o, L = torch.einsum("ihj,jhd->ihd", A, v).flatten(1), torch.einsum("ihj,jh->ih", A, f[:M])
            r = ((f - f[:M].mean(0)) / (f[:M].std(0) + .1)).clamp(-12, 12)
            u = torch.cat([o, f / 4, L / 4, r / 2], 1); assert u.shape[1] == 176
            h = h + b.out(u)
            h = h + b.glob(torch.cat([h[:M].mean(0), h[:M].std(0)]))
            h = h + b.ff(b.n2(h))
        assert (net.head(net.norm(h))[:, 0] - want).abs().max() < 1e-4
    assert size["total"] == size["input"] + size["labels"] + size["output"] + size["layers"] * sum(size[p] for p in ("attention", "summary", "feed-forward", "norms"))
    return size


def architecture():
    """The network from table to score, and one of its layers."""
    from matplotlib.patches import Circle, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10.6, 6.3)); ax.set(xlim=(0, 106), ylim=(63, 0)); ax.axis("off")
    PALE, ROSE = "#DDEFE0", "#FBE5DF"

    def box(x, y, w, h, title, *lines, fc=PALE, ec="none", col=INK, z=3):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=ec, lw=1.2, zorder=z))
        top = y + h / 2 - 1.45 * len(lines)
        ax.text(x + w / 2, top, title, ha="center", va="center", weight=700, size=12.5, color=col, zorder=z + 1)
        for i, t in enumerate(lines):
            ax.text(x + w / 2, top + 2.9 * (i + 1), t, ha="center", va="center", size=10.5, color=INK if fc != GREEN else PAPER, zorder=z + 1)

    def arrow(*p, col=INK, head=True):
        p = np.array(p, float)
        ax.plot(*p[:-1].T, color=col, lw=1.5, solid_joinstyle="round", zorder=2)
        ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>" if head else "-", color=col, lw=1.5, mutation_scale=13, shrinkA=0, shrinkB=0), zorder=2)

    # from table to score
    for i in range(6):
        for j in range(4):
            ax.add_patch(plt.Rectangle((2 + 3.3 * j, 3 + 2.3 * i + (i == 5) * 1.2), 3, 1.9, fc=MINT if i < 5 else RED, alpha=1 if i < 5 else .85, lw=0))
    ax.text(8.5, 20.6, "reference rows", ha="center", va="center", size=10.5, color=FAINT)
    ax.text(8.5, 23.1, "and a row to score", ha="center", va="center", size=10.5, color=RED)
    box(22, 3, 25, 15.3, "Describe", "60 numbers per row", "12 distances to every", "reference row")
    box(54, 3, 16, 8, "Embed", "60 → 128 numbers")
    for k in (2, 1):
        ax.add_patch(FancyBboxPatch((77 + k, 3 - .9 * k + 1), 15, 14.3, boxstyle="round,pad=0,rounding_size=1", fc=GREEN, ec=PAPER, lw=1.2, zorder=3 - .1 * k))
    box(77, 4, 15, 14.3, "8 layers", "16 heads", fc=GREEN, ec=PAPER, col=PAPER)
    box(97.5, 5.2, 7.5, 8, "Score", fc=ROSE, col=RED)
    arrow((16.2, 9.2), (21.6, 9.2)); arrow((47, 7), (53.6, 7)); arrow((70, 7), (76.6, 7)); arrow((47, 15), (76.6, 15)); arrow((94, 9.2), (97.1, 9.2))
    ax.text(61.8, 16.9, "the same distances for every layer", ha="center", va="center", size=10, color=FAINT)

    ax.text(34.5, 20.6, "fixed formulas, nothing learned", ha="center", va="center", size=10, color=FAINT)

    # one layer
    ax.add_patch(FancyBboxPatch((1, 28), 104, 34, boxstyle="round,pad=0,rounding_size=1.2", fc="#F3F8F1", ec="#CFE3D2", lw=1.2, zorder=0))
    for x in ((77.4, 1.6), (91.6, 104.4)):
        ax.plot(x, [18.3, 28], color="#CFE3D2", lw=1.2, zorder=0)
    ax.text(3, 31, "Inside one layer", va="center", weight=700, size=12.5)
    ax.text(103, 31, "red: not in standard attention", ha="right", va="center", size=10, color=RED)
    mid = 49.6
    ax.text(3, 35.4, "row: 128 numbers", va="center", size=10.5)
    arrow((16.8, 35.4), (84, 35.4), (84, mid - 1.6)); arrow((9, 37), (9, 42))
    box(3, 42.4, 24, 14.4, "Compare", "distances, weighted", "+ content  q · k", "+ trust in the other row")
    ax.text(30.3, mid - 1.5, "softmax", ha="center", va="center", size=9.5, color=FAINT)
    for y, name, ask, n, col, fc in ((38.4, "Σ A · v", "What are the near rows like?", "128", INK, PALE), (46.4, "log Z", "How near are they?", "16 + 16", RED, ROSE),
                                     (54.4, "Σ A · log Z", "How near are their neighbours?", "16", RED, ROSE)):
        c = y + 3.2
        arrow((27, mid), (33.2, mid), (33.2, c), (35.6, c), col=col); box(36, y, 28, 6.4, name, ask, fc=fc, col=col)
        arrow((64, c), (70.4, c), (70.4, mid), (71.6, mid), col=col); ax.text(67.2, c - 1.3, n, ha="center", va="center", size=9.5, color=FAINT)
    box(72, 45.4, 8.5, 8.4, "Linear", "176 → 128")
    arrow((80.5, mid), (82.3, mid)); arrow((84, 55.6), (84, mid + 1.8)); box(76, 55.8, 16, 5, "Table summary")
    arrow((85.6, mid), (87.6, mid)); box(88, 45.4, 9, 8.4, "MLP", "row by row"); arrow((97, mid), (98.4, mid))
    arrow((86.4, mid), (86.4, 42.4), (100, 42.4), (100, mid - 1.6)); arrow((101.6, mid), (104.6, mid))
    for x in (84, 100):
        ax.add_patch(Circle((x, mid), 1.5, fc=PAPER, ec=INK, lw=1.4, zorder=4)); ax.text(x, mid, "+", ha="center", va="center", size=13, zorder=5)
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f"{ROOT}/docs/architecture.png", dpi=180); plt.close(fig)


if __name__ == "__main__":
    formulas(); print("parameters:", network()); architecture(); print("log Z of rows A and B:", two_rows().round(2)); maps(); training()
