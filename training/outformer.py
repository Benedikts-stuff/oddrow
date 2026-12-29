"""
OutFormer (Ding et al., ICML 2026, arXiv 2602.03018) on exactly the rows benchmark.py gives to OddRow.

    python outformer.py check        my forward pass against the original network code, expected in benchmarks/outformer/code
    python outformer.py dev          choose the inference variant on dev.npz and val.npz (not in the public repository)
    python outformer.py test ens oddbench clean 0 3/16   one variant, suite, setting, seed and part, results in benchmarks/outformer/
    python outformer.py summary ens  next to OddRow and the classical detectors, run benchmark.py first

Weights (MIT): https://huggingface.co/MacrOData-CMU/OutFormer, code: https://github.com/psorus/Outformer. Their eval.py is
empty, so inference follows appendix E.3 and data_priors/feature_transform.py: standardise by the reference rows, clip at
100, draw 100 columns or rescale by 100 / d and pad with zeros. It needs clean reference rows, so there is no unsup run.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
ROOT = f"{HERE}/benchmarks/outformer"
DIM = 100
VARIANTS = dict(single=(5000, 1, False), ens=(1000, 50, False), ens5000=(5000, 50, False), quantile=(5000, 1, True))    # rows, contexts, transform


def load(dev="cuda" if torch.cuda.is_available() else "cpu"):
    f = f"{ROOT}/outformer.ckpt"
    if not os.path.exists(f):
        from huggingface_hub import hf_hub_download
        f = hf_hub_download("MacrOData-CMU/OutFormer", "outformer.ckpt")
    w = torch.load(f, map_location=dev, weights_only=True, mmap=True)["state_dict"]   # shared by all processes
    return {k[6:]: v for k, v in w.items() if k.startswith("model.")}


def forward(w, C, Q, chunk=256):
    """C (E, M, 100) reference, Q (E, N, 100) rows to score -> log odds of being an outlier (E, N)"""
    lin = lambda x, n: F.linear(x, w[n + ".weight"], w[n + ".bias"])
    ln = lambda x, n: F.layer_norm(x, (512,), w[n + ".weight"], w[n + ".bias"])
    heads = lambda x: x.unflatten(-1, (8, 64)).transpose(1, 2)
    enter = lambda x: lin((x - .5) / (1 / 12) ** .5, "encoder.1")
    L = [f"transformer_encoder.layers.{i}." for i in range(10)]

    def rest(x, a, p):
        x = ln(x + a, p + "norm1")
        return ln(x + lin(F.gelu(lin(x, p + "linear1")), p + "linear2"), p + "norm2")

    x, seen = enter(C), []                                      # the reference rows do not depend on the rows to score
    for p in L:
        W, b = w[p + "self_attn.in_proj_weight"].chunk(3), w[p + "self_attn.in_proj_bias"].chunk(3)
        seen.append((W[0], b[0], heads(F.linear(x, W[1], b[1])), heads(F.linear(x, W[2], b[2]))))
        # The exchange between reference rows was frozen at zero, only its constant is left.
        assert not w[p + "router_att.att_recover.out_proj.weight"].any()
        x = rest(x, ln(x + w[p + "router_att.att_recover.out_proj.bias"], p + "router_att.ln1"), p)
    out = []
    for q in Q.split(chunk, 1):                                 # small blocks stay in the processor's cache
        q = enter(q)
        for p, (W, b, k, v) in zip(L, seen):
            a = F.scaled_dot_product_attention(heads(F.linear(q, W, b)), k, v).transpose(1, 2).flatten(2)
            q = rest(q, lin(a, p + "self_attn.out_proj"), p)
        o = lin(F.gelu(lin(q, "decoder_dict.standard.0")), "decoder_dict.standard.2")
        out.append(o[..., 1] - o[..., 0])
    return torch.cat(out, 1)


@torch.inference_mode()
def score(w, tr, te, seed, variant):
    rows, times, quantile = VARIANTS[variant]
    dev, r = w["encoder.1.weight"].device, np.random.default_rng(seed)
    n, d = tr.shape
    if quantile:
        from sklearn.preprocessing import QuantileTransformer
        t = QuantileTransformer(output_distribution="normal", n_quantiles=min(1000, n)).fit(tr)
        tr, te = t.transform(tr), t.transform(te)
    A, B = [torch.from_numpy(np.asarray(a, np.float64)).to(dev) for a in (tr, te)]
    times = times if n > rows or d > DIM else 1                 # otherwise every context is the same
    out = torch.zeros(len(te), dtype=torch.float64, device=dev)
    step = max(1, min(times, 60000 // (min(n, rows) + len(te)))) if dev.type == "cuda" else 1
    for a in range(0, times, step):
        C, Q = [], []
        for _ in range(min(step, times - a)):
            i = torch.from_numpy(r.choice(n, rows, replace=False) if n > rows else np.arange(n)).to(dev)
            j = torch.from_numpy(np.sort(r.choice(d, DIM, replace=False)) if d > DIM else np.arange(d)).to(dev)
            c, q = A[i][:, j], B[:, j]
            m, s = c.mean(0), c.std(0) + 1e-6
            f = lambda x: F.pad((((x - m) / s).clamp(-100, 100) * (DIM / len(j))).nan_to_num(0).float(), (0, DIM - len(j)))
            C.append(f(c)); Q.append(f(q))
        out += torch.sigmoid(forward(w, torch.stack(C), torch.stack(Q), 256 if dev.type == "cpu" else 10000).double()).sum(0)     # mean probability
    return (out / times).cpu().numpy()


def check():
    sys.path.insert(0, f"{ROOT}/code")
    import contextlib
    import io
    from pfns.encoders import Linear, get_normalized_uniform_encoder
    from pfns.transformer import TransformerModel
    with contextlib.redirect_stdout(io.StringIO()):
        net = TransformerModel(get_normalized_uniform_encoder(Linear)(DIM, 512), 512, 8, 1024, 10, y_encoder=Linear(1, 512),
                               decoder_dict={"standard": (None, 2)}, model_para_dict=dict(num_R=500, last_layer_no_R=False))
    w = load()
    print(net.load_state_dict({k: v for k, v in w.items() if not k.startswith("criterion")}))
    dev = w["encoder.1.weight"].device; net = net.to(dev).eval()
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters")
    x = torch.randn(700, 2, DIM, device=dev) * 2
    with torch.inference_mode():
        a = net((None, x, None), single_eval_pos=400).double().softmax(-1)[..., 1].T
        b = torch.sigmoid(forward(w, x[:400].transpose(0, 1), x[400:].transpose(0, 1)).double())
    print("largest difference in probability", float((a - b).abs().max()), "| range", float(a.min()), float(a.max()))


def dev():
    import pandas as pd
    from benchmark import auroc
    from compare import cases, classical, network
    from scipy.stats import wilcoxon
    from types import SimpleNamespace
    w, out = load(), []
    for part, name, tr, te, _, y in cases("clean"):
        out += [(v, "clean", part, name, auroc(y, score(w, tr, te, 0, v))) for v in VARIANTS]
    odd = network(f"{HERE}/runs/base/best.pt", SimpleNamespace(context=1024, bags=1)).assign(method="OddRow")
    D = pd.concat([pd.DataFrame(out, columns=["method", "regime", "part", "task", "auroc"]), odd, classical()])
    D = D[D.regime == "clean"]; D["table"] = D.task.str.split("|").str[0]
    G = (D.groupby(["part", "table", "method"]).auroc.mean() * 100).unstack()
    T = G.groupby("part").mean().T; T["both"] = T.mean(axis=1)
    print(T.sort_values("both", ascending=False).head(12).round(2).to_string())
    for v in VARIANTS:
        print(f"OddRow minus {v}: {(G.OddRow - G[v]).mean():+.2f}, better on {(G.OddRow > G[v]).mean():.0%} of {len(G)} tables, p = {wilcoxon(G.OddRow, G[v]).pvalue:.2g}")


def test(variant, suite, setting, seed, part="0/1"):
    import pandas as pd
    from benchmark import auprc, auroc, case, files
    k, of = map(int, part.split("/")); os.makedirs(ROOT, exist_ok=True)
    w, t0, out, csv = load(), time.time(), [], f"{ROOT}/{variant}_{suite}_{setting}_{seed}_{k}.csv"
    if os.path.exists(csv):                                     # continue after an interruption
        out = pd.read_csv(csv).to_dict("records")
    done = {(r["dataset"], r["file"]) for r in out}
    for name, f in files(suite)[k::of]:
        if (name, os.path.basename(f)) in done:
            continue
        tr, te, y = case(suite, f, setting, int(seed))
        t = time.time(); v = score(w, tr, te, int(seed), variant)
        out.append(dict(dataset=name, file=os.path.basename(f), seed=int(seed), method="OutFormer", auroc=auroc(y, v),
                        auprc=auprc(y, v), seconds=time.time() - t, ok=bool(np.isfinite(v).all())))
        pd.DataFrame(out).to_csv(csv + ".tmp", index=False); os.replace(csv + ".tmp", csv)
    print(f"{variant} {suite} {setting} {seed}: {len(out)} runs, {time.time() - t0:.0f} s", flush=True)


def summary(variant):
    import glob
    import pandas as pd
    from benchmark import report
    every = []
    for suite, setting in ("adbench", "published"), ("adbench", "clean"), ("oddbench", "clean"), ("ovrbench", "clean"):
        mine = glob.glob(f"{ROOT}/{variant}_{suite}_{setting}_*.csv")
        if not mine:
            continue
        F = pd.concat([pd.read_csv(f) for f in mine])
        odd = f"{HERE}/runs/base/{suite}_{setting}.csv"          # benchmark.py writes next to a .pt file, otherwise to benchmarks/
        rest = [pd.read_csv(f) for f in (odd if os.path.exists(odd) else f"{HERE}/benchmarks/{suite}_{setting}.csv", f"{HERE}/benchmarks/classical_{suite}_{setting}.csv") if os.path.exists(f)]
        D = pd.concat([F, *rest]).merge(F[["file", "seed"]])    # only what OutFormer has finished, same seeds for all
        report(D, f"{suite} {setting}, OutFormer {variant}", setting == "published")
        if setting == "published":
            R = pd.read_csv(f"{os.path.dirname(HERE)}/reference/outformer_auroc.csv").set_index("Dataset").OutFormer; R.index = R.index.str.lower()
            mine = F.groupby(["dataset", "file"]).auroc.mean().groupby("dataset").mean() * 100
            d = (mine - R).dropna()
            print(f"--- OutFormer, mine minus published: {d.mean():+.2f} on {len(d)} datasets, median distance {d.abs().median():.2f}, "
                  f"correlation {mine.corr(R):.3f}, largest: {d[d.abs().nlargest(6).index].round(1).to_dict()}")
        else:
            every.append(D.assign(dataset=suite + ":" + D.dataset))
    if len(every) > 1:
        report(pd.concat(every), f"all clean, OutFormer {variant}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
