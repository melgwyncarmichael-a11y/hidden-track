"""Hide some songs, see which models find them, and compare each with popularity."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from . import models as M

GRID = {
    "pop": (M.Popularity, [{}]),
    "item": (M.ItemItem, [{"k": 50}, {"k": 200}, {"k": 5000}]),
    "user": (M.UserUser, [{"k": 60}, {"k": 100}, {"k": 300}]),
    "clus": (M.Cluster, [{"groups": 20}, {"groups": 60}, {"groups": 150}]),
    "svd": (M.PureSVD, [{"factors": 30}, {"factors": 100}, {"factors": 300}]),
    "als": (M.ALS, [{"factors": f, "alpha": a, "reg": r} for f, a, r in
                    [(64, 1.0, 10.0), (128, 1.0, 10.0), (128, 5.0, 30.0)]]),
}


def split(plays, n_eval=10_000, share=0.2, seed=42):
    """Hide a share of some listeners' songs. Returns training plays, hidden songs, tuning rows, scoring rows."""
    rng = np.random.default_rng(seed)
    who = rng.permutation(plays.shape[0])[:n_eval]
    hide = np.zeros(plays.nnz, bool)
    for u in who:
        a, b = plays.indptr[u], plays.indptr[u + 1]
        hide[a + rng.permutation(b - a)[: max(1, round(share * (b - a)))]] = True
    rows = np.repeat(np.arange(plays.shape[0]), np.diff(plays.indptr))
    part = lambda m: sp.csr_matrix((plays.data[m], (rows[m], plays.indices[m])), shape=plays.shape)
    return part(~hide), part(hide), np.sort(who[: n_eval // 2]), np.sort(who[n_eval // 2:])


def metrics(top, hidden):
    """Per-listener hit, recall and NDCG. `hidden` has one row per row of `top`."""
    n = top.shape[1]
    found = np.asarray(hidden[np.repeat(np.arange(len(top)), n), top.ravel()]).reshape(top.shape) > 0
    size, gain = hidden.getnnz(axis=1), 1 / np.log2(np.arange(2, n + 2))
    ideal = np.r_[0, np.cumsum(gain)][np.minimum(size, n)]
    return {"hit": found.any(1).astype(float), "recall": found.sum(1) / size, "ndcg": found @ gain / ideal}


def paired_range(a, b, draws=2000, seed=0):
    """Average of a - b and its 95% bootstrap range over listeners."""
    d, rng = a - b, np.random.default_rng(seed)
    means = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]
    return float(d.mean()), *map(float, np.percentile(means, [2.5, 97.5]))


def run(job):
    root, name, params = job
    t = time.time()
    train, hidden, tune, test = split(sp.load_npz(root / "data/work/plays.npz"))
    model = GRID[name][0](**params).fit(train)
    tops = [np.vstack([M.top_n(model.score(p), train[p]) for p in np.array_split(rows, 10)]) for rows in (tune, test)]
    val, final = (metrics(top, hidden[rows]) for top, rows in zip(tops, (tune, test)))
    return {"name": name, "params": params, "tune": float(val["ndcg"].mean()), "final": final,
            "coverage": len(np.unique(tops[1])) / train.shape[1], "sec": round(time.time() - t)}


def main(root, names):
    """Score the named models and save one file each, so groups can run side by side."""
    for name in names:
        results = [run((root, name, p)) for p in GRID[name][1]]
        for r in results:
            print(name, r["params"], "tuning NDCG %.4f" % r["tune"], r["sec"], "s", flush=True)
        best = max(results, key=lambda r: r["tune"])
        final = best.pop("final")
        np.savez(root / f"data/work/eval_{name}.npz", **final)
        best |= {k: float(v.mean()) for k, v in final.items()}
        (root / f"data/work/eval_{name}.json").write_text(json.dumps(best))


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1], sys.argv[1:] or list(GRID))
