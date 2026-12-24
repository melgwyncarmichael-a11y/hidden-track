"""Save everything the page needs. `python -m pipeline.export recs item als` then `python -m pipeline.export site`."""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import models as M
from .evaluate import GRID, metrics, paired_range, split

NEIGHBOURS, SAMPLE = 50, 200
DAMPING = 0.3  # how far "Less obvious" tones down popular songs


def sample_rows(n, size=SAMPLE):
    return np.sort(np.random.default_rng(7).permutation(n)[:size])


def reasons(name, model, plays, rows, top):
    """One number per recommendation. The page turns it into a sentence."""
    if name == "pop":
        return plays.getnnz(axis=0)[top]
    if name == "clus":
        g = model.group[rows]
        return np.round(100 * model.players[g[:, None], top] / model.size[g][:, None]).astype(int)
    if name == "user":
        who, _ = model.nearest(rows)
        return np.array([plays[w][:, t].getnnz(axis=0) for w, t in zip(who, top)])
    out = np.zeros_like(top)  # otherwise: the song in their history that best explains it
    if name in ("svd", "als"):
        Q = model.Q / np.maximum(np.linalg.norm(model.Q, axis=1, keepdims=True), 1e-9)
    for r, u in enumerate(rows):
        have = plays[u].indices
        pull = model.S[have][:, top[r]] * model.W[u].data[:, None] if name == "item" else Q[have] @ Q[top[r]].T
        out[r] = have[pull.argmax(0)]
    return out


def save_recs(root, names):
    work = root / "data/work"
    plays = sp.load_npz(work / "plays.npz")
    rows = sample_rows(plays.shape[0])
    for name in names:
        best = json.loads((work / f"eval_{name}.json").read_text())
        model = GRID[name][0](**best["params"]).fit(plays)
        top = M.top_n(model.score(rows), plays[rows])
        np.savez(work / f"recs_{name}.npz", top=top, why=reasons(name, model, plays, rows, top))
        print("recommendations saved:", name, flush=True)


def write(path, key, value):
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    path.write_text(f"(window.DATA??={{}}).{key}={text};\n", encoding="utf-8")


def pack(a):
    return base64.b64encode(np.ascontiguousarray(a, "<u2").tobytes()).decode()


def neighbours(S):
    """The nearest songs to each song, and their similarity as a share of the largest."""
    near = np.argsort(-S, axis=1, kind="stable")[:, :NEIGHBOURS]
    sim = np.take_along_axis(S, near, 1)
    return {"song": pack(near), "sim": pack(np.round(sim / sim.max() * 65535))}


def three_pick_check(plays, seed=0):
    """Give each scoring listener's page three of their songs. How often does its top 10 hold another they play?"""
    train, _, _, rows = split(plays)
    S, rng = M.ItemItem(plays.shape[1]).fit(train).S, np.random.default_rng(seed)
    picks = np.concatenate([rng.permutation(train[u].indices)[:3] for u in rows])
    P = sp.csr_matrix((np.ones(len(picks), "float32"), picks, np.arange(0, len(picks) + 1, 3)),
                      shape=(len(rows), plays.shape[1]))
    played = (plays[rows] > 0).astype("float32")
    others = played - P
    others.eliminate_zeros()
    share = train.getnnz(axis=0)
    out = {}
    for name, damping in (("familiar", 0), ("deep", DAMPING)):
        top = M.top_n(P @ M.keep_largest(S / np.maximum(share, 1) ** damping, NEIGHBOURS), P)
        out[name] = {"hit": float(metrics(top, others)["hit"].mean()), "listeners": int(np.median(share[top]))}
    return out


def site(root):
    work, out = root / "data/work", root / "site/data"
    out.mkdir(parents=True, exist_ok=True)
    plays, songs = sp.load_npz(work / "plays.npz"), pd.read_csv(work / "songs.csv", keep_default_na=False)
    stats, rows = json.loads((work / "stats.json").read_text()), sample_rows(plays.shape[0])
    write(out / "songs.js", "songs", {
        "title": songs.title.tolist(), "artist": songs.artist.tolist(), "release": songs.release.tolist(),
        "year": songs.year.tolist(), "listeners": plays.getnnz(axis=0).tolist(),
        "plays": np.asarray(plays.sum(0)).ravel().astype(int).tolist()})

    S = M.ItemItem(plays.shape[1]).fit(plays).S
    write(out / "neighbours.js", "near", {"k": NEIGHBOURS, "familiar": neighbours(S),
                                          "deep": neighbours(S / plays.getnnz(axis=0) ** DAMPING)})

    recs = {n: np.load(work / f"recs_{n}.npz") for n in GRID}
    write(out / "listeners.js", "listeners", [
        {"songs": plays[u].indices.tolist(), "plays": plays[u].data.astype(int).tolist(),
         "recs": {n: [r["top"][i].tolist(), r["why"][i].tolist()] for n, r in recs.items()}}
        for i, u in enumerate(rows)])

    finals = {n: np.load(work / f"eval_{n}.npz") for n in GRID}
    write(out / "metrics.js", "metrics", {
        n: json.loads((work / f"eval_{n}.json").read_text())
        | {"vs": {m: paired_range(f[m], finals["pop"][m]) for m in ("hit", "recall", "ndcg")}}
        for n, f in finals.items()})

    edges = [1, 2, 3, 4, 5, 10, 20, np.inf]
    write(out / "summary.js", "summary", stats | {
        "used": {"listeners": plays.shape[0], "songs": plays.shape[1], "pairs": int(plays.nnz)},
        "scored": len(finals["pop"]["hit"]),
        "threePicks": three_pick_check(plays),
        "leadOverItem": paired_range(finals["als"]["hit"], finals["item"]["hit"]),
        "dist": np.histogram(plays.data, edges)[0].tolist(),
        "groupSize": json.loads((work / "eval_clus.json").read_text())["params"]["groups"],
        "nearest": json.loads((work / "eval_user.json").read_text())["params"]["k"]})
    size = sum(f.stat().st_size for f in out.glob("*.js"))
    assert size < 10e6, f"site data is {size / 1e6:.1f} MB"
    print(f"site data {size / 1e6:.1f} MB")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    save_recs(root, sys.argv[2:]) if sys.argv[1] == "recs" else site(root)
