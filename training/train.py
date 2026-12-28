"""
Train OddRow on one GPU.

    python train.py --size base --hours 8

Everything is written to runs/<name>/: log.txt, metrics.jsonl, last.pt (for
--resume) and best.pt. Stop with Ctrl+C at any time, --resume continues.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # many data workers, one thread each
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import tasks as T
from oddrow.features import evidence, standardise
from oddrow.model import OddRowNet
from oddrow.scoring import score_rows

warnings.filterwarnings("ignore")
SIZES = dict(small=dict(dm=64, H=8, dv=8, ff=128, layers=4),
             base=dict(dm=128, H=16, dv=8, ff=384, layers=8),
             large=dict(dm=192, H=24, dv=8, ff=768, layers=12))
SYN = dict(gmm_wide=2, scm_noise=2, cop_wide=1.5, c_scatter=1.5, gmm_move=1.5, gmm_new=1.5,
           scm_target=1.5, c_cells=1, cop_shift=.5, scm_mech=.5, scm_shift=.5, cop_corr=.3,
           c_shuffle=.3, c_stuck=.2)

ap = argparse.ArgumentParser()
ap.add_argument("--name", default="")
ap.add_argument("--size", default="base", choices=SIZES)
ap.add_argument("--hours", type=float, default=8)
ap.add_argument("--lr", type=float, default=1.5e-3)
ap.add_argument("--p_real", type=float, default=1.0)
ap.add_argument("--p_unsup", type=float, default=0.6)
ap.add_argument("--p_clean", type=float, default=0.2)
ap.add_argument("--tables", default="tables.npz", help="tables.npz first, for example tables.npz,tables_openml.npz")
ap.add_argument("--thin", type=int, default=1, help="keep every n-th of the 519 nearly identical t-SNE demo tables")
ap.add_argument("--sep_power", type=float, default=0.0)
ap.add_argument("--max_context", type=int, default=1024)
ap.add_argument("--pairs", type=float, default=14e6, help="row pairs per micro-batch, lower it if memory is tight")
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
ap.add_argument("--eval_minutes", type=float, default=20)
ap.add_argument("--eval_tasks", type=int, default=0, help="limit the number of evaluation tables (tests only)")
ap.add_argument("--init", default="", help="start from the weights of this checkpoint")
ap.add_argument("--rank", type=float, default=0.0, help="share of the pairwise ranking loss, which optimises AUROC directly")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--all_tables", action="store_true", help="also train on the validation tables (final run)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def batches(a, wid, salt):
    r = np.random.default_rng([a.seed, wid, salt])
    w = np.array([SYN[k] for k in T.KINDS], float); w /= w.sum()
    while True:
        M = int(np.exp(r.uniform(np.log(40), np.log(a.max_context))))
        Q = int(np.clip(M // 3, 24, 256))
        d = int(np.exp(r.uniform(np.log(2), np.log(48)))) if r.random() < 0.8 else \
            int(np.exp(r.uniform(np.log(40), np.log(256))))
        B = int(np.clip(a.pairs / ((M + Q) * M), 1, 192))
        N = M + Q
        Z, W = np.empty((B, N, d), np.float32), np.empty((B, N, d), np.float32)
        Y, H = np.empty((B, N), np.float32), np.empty((B, N), np.int64)
        S, G = np.empty(B, np.float32), np.empty(B, np.int64)
        for b in range(B):
            g = int(r.choice(3, p=[a.p_unsup, a.p_clean, 1 - a.p_unsup - a.p_clean]))
            X, Y[b], H[b], _ = T.sample_task(r, M, Q, d, g, w, a.p_real)
            Z[b], W[b], S[b] = standardise(X, M)
            G[b] = g
        yield [torch.from_numpy(x) for x in (Z, W, S, Y, H, G)] + [M]


class Stream(torch.utils.data.IterableDataset):
    def __init__(s, a, salt):
        s.a, s.salt = a, salt

    def __iter__(s):
        w = torch.utils.data.get_worker_info()
        torch.set_num_threads(1)
        return batches(s.a, w.id if w else 0, s.salt)


def make_loader(a, salt):
    # "fork" lets all workers share the loaded tables. Python 3.14 no longer does that by default.
    return torch.utils.data.DataLoader(
        Stream(a, salt), batch_size=None, num_workers=a.workers, prefetch_factor=4 if a.workers else None,
        multiprocessing_context="fork" if a.workers else None, pin_memory=a.device == "cuda")


def balanced(l, y, m, rank=0.0):
    """
    Class-balanced BCE per table, so rare outliers count as much as the rest.
    rank mixes in the mean logistic loss over all pairs of an outlier and a normal row.
    """
    e = F.binary_cross_entropy_with_logits(l, y, reduction="none")
    p, n = m * y, m * (1 - y)
    a, b = p.sum(1), n.sum(1)
    t = 0.5 * (e * p).sum(1) / a.clamp(min=1) + 0.5 * (e * n).sum(1) / b.clamp(min=1)
    if rank:
        d = F.softplus(l[:, None] - l[:, :, None])                         # B, outlier, normal
        t = (1 - rank) * t + rank * torch.einsum("bij,bi,bj->b", d, p, n) / (a * b).clamp(min=1)
    w = ((a > 0) & (b > 0)).float() * (a / 4).clamp(max=1)
    return (t * w).sum(), w.sum()


def loss_of(net, batch, dev, rank=0.0):
    Z, W, S, Y, H, G, M = [x.to(dev, non_blocking=True) if torch.is_tensor(x) else x for x in batch]
    P, R, g = evidence(Z, W, S, M)
    with torch.autocast(dev, torch.bfloat16, enabled=dev == "cuda"):
        l = net(P, R, g, H, M)
    l = l.float()
    ctx = (H[:, :M] == 0).float() * (G != T.CLEAN).float()[:, None]
    s1, w1 = balanced(l[:, :M], Y[:, :M], ctx, rank)
    s2, w2 = balanced(l[:, M:], Y[:, M:], torch.ones_like(Y[:, M:]), rank)
    return (s1 + s2) / (w1 + w2).clamp(min=1)


# ------------------------------------------------------------ evaluation
def auroc(y, s):
    from scipy.stats import rankdata
    y = y.astype(bool); a, b = y.sum(), (~y).sum()
    return (rankdata(s)[y].sum() - a * (a + 1) / 2) / (a * b) if a and b else np.nan


def load_tasks(f):
    z = np.load(f)
    return [(str(n), z[f"X{i}"], z[f"y{i}"].astype(int)) for i, n in enumerate(z["names"])]


def evaluate(net, tasks, context):
    net.eval()
    out = {}
    for reg in ("unsup", "clean", "hints"):
        A, G = [], []
        for name, X, y in tasks:
            r = np.random.default_rng(0)
            if reg == "clean":
                i = np.random.default_rng(2000).permutation(np.where(y == 0)[0]); k = round(len(i) / 2)
                te = np.r_[i[k:], np.where(y == 1)[0]]
                s, yy = score_rows(net, X[i[:k]], X[te], np.ones(k, int), context), y[te]
            else:
                h = np.zeros(len(y), int)
                if reg == "hints":
                    h[r.choice(np.where(y == 1)[0], min(5, int(y.sum()) // 2), replace=False)] = 2
                s = score_rows(net, X, None, h, context)[h == 0]; yy = y[h == 0]
            A.append(auroc(yy, s)); G.append(name.split("|")[0])
        A, G = np.array(A), np.array(G)
        out[reg] = round(100 * float(np.nanmean([np.nanmean(A[G == g]) for g in np.unique(G)])), 2)
    net.train()
    return out


def main():
    a = ap.parse_args()
    a.name = a.name or a.size
    out = f"{HERE}/runs/{a.name}"
    os.makedirs(out, exist_ok=True)
    log = open(f"{out}/log.txt", "a")

    def say(*x):
        m = time.strftime("%H:%M:%S ") + " ".join(map(str, x))
        print(m, flush=True); log.write(m + "\n"); log.flush()

    torch.manual_seed(a.seed)
    dev = a.device
    net = OddRowNet(**SIZES[a.size]).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True)["ema"])
    ema = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), a.lr, betas=(0.9, 0.98), weight_decay=0.01,
                            fused=dev == "cuda")
    step, seen, used, best = 0, 0, 0.0, -1.0
    if a.resume and os.path.exists(f"{out}/last.pt"):
        c = torch.load(f"{out}/last.pt", map_location=dev, weights_only=False)
        net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"])
        step, seen, used, best = c["step"], c["seen"], c["used"], c["best"]
        say("resumed at step", step)
    say("model", a.size, sum(p.numel() for p in net.parameters()), "parameters | device",
        torch.cuda.get_device_name() if dev == "cuda" else "cpu", "| workers", a.workers, "|", vars(a))
    if dev == "cpu":
        say("training on the CPU, which is far slower. If there is a GPU, compare nvidia-smi with torch.version.cuda:"
            " an older driver needs a torch package built for an older CUDA version")
    T.Hidden.sep_power = a.sep_power
    # loaded once here, all workers share it. Every tenth table is kept for validation,
    # tables in exclude.txt also occur in a test suite (see overlap.py).
    drop = set(open(f"{HERE}/exclude.txt").read().split("\n")) if os.path.exists(f"{HERE}/exclude.txt") else set()
    files = [f"{HERE}/{f}" for f in a.tables.split(",")]
    names = [np.load(f)["names"] for f in files]
    copies = [i for i, n in enumerate(np.concatenate(names)) if "dash-tsne" in str(n)]
    drop = {i for i, n in enumerate(np.concatenate(names)) if str(n) in drop} | set(copies) - set(copies[::a.thin])
    say(len(drop), "tables left out because of exclude.txt and --thin")
    T.REAL = T.Hidden(*files, keep=lambda i: i not in drop and (a.all_tables or i >= len(names[0]) or i % 10 != 0))
    say(len(T.REAL.C), "hidden-column tasks from", len({c[0] for c in T.REAL.C}), "real tables")
    it = iter(make_loader(a, step))
    devset, valset = load_tasks(f"{HERE}/dev.npz"), load_tasks(f"{HERE}/val.npz")
    if a.eval_tasks:
        devset, valset = devset[:a.eval_tasks], valset[:a.eval_tasks]
    total = a.hours * 3600
    t0, nxt, run, wait = time.time(), used + a.eval_minutes * 60, [], 0.0
    ctx_eval = 1024 if dev == "cuda" else 512

    def save(name):
        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=step,
                        seen=seen, used=el, best=best, cfg=net.cfg), f"{out}/{name}.tmp")
        os.replace(f"{out}/{name}.tmp", f"{out}/{name}")

    def report():
        nonlocal best, t0
        te = time.time()
        d, v = evaluate(ema, devset, ctx_eval), evaluate(ema, valset, ctx_eval)
        m = (d["unsup"] + d["clean"] + v["unsup"] + v["clean"]) / 4
        if m > best:
            best = m; save("best.pt")
        save("last.pt")
        json.dump(dict(h=el / 3600, step=step, seen=seen, loss=float(np.mean(run[-500:] or [0])), dev=d, val=v),
                  open(f"{out}/metrics.jsonl", "a")); open(f"{out}/metrics.jsonl", "a").write("\n")
        say(f"{el / 3600:5.2f} h | step {step} | {seen / 1e3:.0f}k tables | loss {np.mean(run[-500:] or [0]):.4f}"
            f" | DEV {d} | VAL {v} | waiting for data {100 * wait / max(1, el - used):.0f}%")
        t0 += time.time() - te

    while True:
        el = used + time.time() - t0
        if el >= total:
            break
        lr = a.lr * min(1, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * el / total)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            w = time.time(); b = next(it); wait += time.time() - w
            try:
                l = loss_of(net, b, dev, a.rank)
                (l / a.accum).backward()
                run.append(l.item()); seen += len(b[0])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                say("out of memory for", tuple(b[0].shape), "- batch skipped, restart with a smaller --pairs if this repeats")
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        step += 1
        with torch.no_grad():
            k = min(0.9995, (step + 1) / (step + 20))
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1 - k)
        if step in (20, 100, 500):
            say(f"step {step}: {seen / max(1e-9, time.time() - t0):.0f} tables/s, loss {np.mean(run[-50:]):.4f}"
                + (f", {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB" if dev == "cuda" else ""))
        if el >= nxt:
            nxt += a.eval_minutes * 60
            report()
    report()
    say("done. best.pt is the model to send back.")


if __name__ == "__main__":
    main()
