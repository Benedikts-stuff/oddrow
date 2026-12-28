"""
Find training tables that also occur in the test suites, in dev.npz or among the
validation tables, judged by cell content.

    python overlap.py adbench oddbench ovrbench

Writes exclude.txt with one table name per line, train.py leaves those tables out.
Run this before a long training, otherwise results on these suites do not count.

Names play no role. Two columns count as the same if at least 80 % of their
distinctive values agree, either directly or after scaling both to 0..1. Evenly
spaced columns (years, ages, running numbers) and values that occur in many
places prove nothing and are ignored.

Measured on 150 tables with shuffled columns: 99 % of copies are found, 95 % if
half of the rows are missing, 99 % if the values were z-scored, but only 24 % if
both apply. About 1 % of unrelated tables are reported by mistake.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
KEEP = 1000                       # hashes per column, always the smallest ones


def digits(v, k):
    """Round to k significant digits."""
    with np.errstate(all="ignore"):
        s = 10.0 ** (k - 1 - np.floor(np.log10(np.abs(v))))
        r = np.round(v * s) / s
    return np.where(v == 0, 0.0, r)


def hashes(v):
    x = (np.unique(v.astype(np.float32)) + np.float32(0)).view(np.uint32).astype(np.uint64) + np.uint64(1 << 32)
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return np.sort(x ^ (x >> np.uint64(31)))


def fingerprints(X):
    """-> for each informative column: number, kind (0 raw, 1 scaled values), hashes, largest hash covered"""
    for j in range(min(500, X.shape[1])):
        v = np.unique(X[:, j][np.isfinite(X[:, j])].astype(np.float64))
        if len(v) < 25:
            continue
        g = np.diff(v)
        if (np.abs(g - np.median(g)) < 1e-3 * np.median(g)).mean() > 0.4:     # evenly spaced
            continue
        for kind, w in ((0, digits(v, 5)), (1, np.round((v - v[0]) / (v[-1] - v[0]), 6))):
            h = hashes(w)
            yield j, kind, h[:KEEP], (h[KEEP - 1] if len(h) > KEEP else np.uint64(2 ** 64 - 1))


class Index:
    def __init__(s, refs):
        """refs: iterable of (name, X)"""
        s.names, s.width, s.owner, s.cols, s.limit = [], [], ([], []), ([], []), ([], [])
        for n, X in refs:
            c = 0
            for _, k, h, t in fingerprints(X):
                s.owner[k].append(len(s.names)); s.cols[k].append(h); s.limit[k].append(t); c += k
            s.names.append(n); s.width.append(c)
        s.table = []
        for cols in s.cols:
            H = np.concatenate(cols); C = np.repeat(np.arange(len(cols)), [len(h) for h in cols])
            o = np.argsort(H, kind="stable"); H, C = H[o], C[o]
            size = np.unique(H, return_counts=True)[1]
            rare = np.repeat(size <= max(30, 10 * size.mean()), size)
            s.table.append((H[rare], C[rare]))

    def match(s, X):
        """
        -> {reference name: [matching columns, matching values]}
        A copy shares most of its informative columns, a coincidence only one or two.
        """
        out, mine = {}, set()
        for j, kind, h, t in fingerprints(X):
            mine.add(j)
            H, C = s.table[kind]
            a = np.searchsorted(H, h)
            m = np.searchsorted(H, h, side="right") - a
            if m.sum() < 20:
                continue
            i = np.repeat(a - np.r_[0, np.cumsum(m)[:-1]], m) + np.arange(m.sum())
            who, hv = C[i], np.repeat(h, m)
            c, n = np.unique(who, return_counts=True)
            for k in c[n >= 20]:
                lim = min(t, s.limit[kind][k])
                hit = int((hv[who == k] <= lim).sum())
                size = min(int((h <= lim).sum()), int((s.cols[kind][k] <= lim).sum()))
                if hit >= 20 and hit >= 0.8 * size:
                    r = out.setdefault(s.owner[kind][k], {})
                    r[j] = max(r.get(j, 0), hit)
        return {s.names[n]: [len(r), sum(r.values())] for n, r in out.items()
                if 2 * len(r) >= min(len(mine), s.width[n]) and sum(r.values()) >= (60 if len(r) > 2 else 150)}


def references(suites):
    """Everything that must stay out of the training: test suites, DEV and the sources of VAL."""
    from benchmark import files
    z = np.load(f"{HERE}/dev.npz")
    for i, n in enumerate(z["names"]):
        yield f"dev:{n}", z[f"X{i}"]
    for i, (n, X) in enumerate(tables(f"{HERE}/tables.npz")):
        if i % 10 == 0:
            yield f"val:{n}", X
    for s in suites:
        for name, f in files(s):
            z = np.load(f)
            X = z["X"] if "X" in z else np.concatenate([z["train"], z["test"]])
            yield f"{s}:{name}", X.astype(np.float32)


def tables(file):
    z = np.load(file)
    flat, off = z["flat"], z["off"]
    for n, i, j, (rows, cols) in zip(z["names"], off[:-1], off[1:], z["shape"]):
        yield str(n), flat[i:j].reshape(cols, rows).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="+", choices=["adbench", "oddbench", "ovrbench"])
    a = ap.parse_args()
    ix = Index(references(a.suites))
    print(len(ix.names), "tables to keep out,", len(ix.cols[0]), "informative columns", flush=True)
    out = []
    more = f"{HERE}/tables_openml.npz"                         # from openml_tables.py, no VAL tables inside
    todo = [(i, *t) for i, t in enumerate(tables(f"{HERE}/tables.npz"))]
    todo += [(1, *t) for t in tables(more)] if os.path.exists(more) else []
    for i, n, X in todo:
        m = {k: v for k, v in ix.match(X).items() if i % 10 or k[:4] != "val:"}      # VAL tables match themselves
        if m:
            k = max(m, key=lambda q: m[q])
            out.append(n)
            print(f"{n}  ->  {k}  ({m[k][0]} columns, {m[k][1]} values)" + (f" and {len(m) - 1} more" if len(m) > 1 else ""))
    f = f"{HERE}/exclude.txt"
    old = set(open(f).read().split("\n")) - {""} if os.path.exists(f) else set()
    with open(f, "w") as h:
        h.write("\n".join(sorted(old | set(out))) + "\n")
    print(len(out), "tables found. exclude.txt now lists", len(old | set(out)))


if __name__ == "__main__":
    main()
