"""
kNN and DTE-NP the way the OutFormer paper reports them (appendix E.2: mean over k = 5, 10, 20, 50, 100), on the same rows
as benchmark.py, with and without standardised columns. Seed 0, clean.   python outformer_grid.py
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from multiprocessing import Pool

import numpy as np
import pandas as pd

from baselines import neighbours
from benchmark import auprc, auroc, case, files

K = (5, 10, 20, 50, 100)


def one(job):
    suite, name, f = job
    tr, te, y = case(suite, f, "clean", 0)
    m, s = tr.mean(0), tr.std(0); s = np.where(s < 1e-8, 1, s)
    out = []
    for scaled, (A, B) in ((True, ((tr - m) / s, (te - m) / s)), (False, (tr, te))):
        d = np.nan_to_num(neighbours(A, B, False, 100), posinf=1e30).astype(np.float64)
        for k in K:
            e = d[:, :min(k, d.shape[1])]
            for method, v in (("kNN", e[:, -1]), ("DTE-NP", (e ** 2).mean(1))):
                out.append(dict(suite=suite, dataset=name, file=os.path.basename(f), scaled=scaled, k=k, method=method, auroc=auroc(y, v), auprc=auprc(y, v)))
    return out


if __name__ == "__main__":
    jobs = [(s, n, f) for s in ("adbench", "oddbench", "ovrbench") for n, f in files(s)]
    with Pool(14) as p:
        out = [r for i, rows in enumerate(p.imap_unordered(one, jobs, chunksize=4)) for r in rows]
    pd.DataFrame(out).to_csv("benchmarks/outformer/grid.csv", index=False)
    print("FERTIG", len(jobs), "Tabellen")
