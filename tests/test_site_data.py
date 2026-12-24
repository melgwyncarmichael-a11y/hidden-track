"""Checks on the real saved results. Run after run.py."""
import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site/data"
pytestmark = pytest.mark.skipif(not (DATA / "summary.js").exists(), reason="run run.py first")


def load(name):
    return json.loads((DATA / f"{name}.js").read_text().split("=", 2)[2].rstrip(";\n").replace("<\\/", "</"))


def test_size_and_no_original_ids():
    text = "".join(f.read_text() for f in DATA.glob("*.js"))
    assert len(text.encode()) < 10e6
    assert not re.search(r"\bSO[A-Z0-9]{16}\b|\b[0-9a-f]{40}\b", text)


def test_no_listener_gets_a_song_they_play():
    people = load("listeners")
    assert len(people) == 200
    for p in people:
        for top, why in p["recs"].values():
            assert len(set(top)) == len(why) == 10 and not set(top) & set(p["songs"])


def test_scores_match_the_evaluation():
    m = load("metrics")
    assert len(m) == 6
    for name, r in m.items():
        f = np.load(ROOT / f"data/work/eval_{name}.npz")
        for k in ("hit", "recall", "ndcg"):
            assert len(f[k]) == 5000 and r[k] == pytest.approx(f[k].mean())


@pytest.mark.parametrize("kind, damping", [("familiar", 0), ("deep", 0.3)])
def test_neighbours_match_a_direct_calculation(kind, damping):
    near, X = load("neighbours"), sp.load_npz(ROOT / "data/work/plays.npz").tocsc()
    song, sim = (np.frombuffer(base64.b64decode(near[kind][k]), "<u2").reshape(-1, near["k"]) for k in ("song", "sim"))

    def direct(j, i):
        a, b = (np.log1p(X[:, [c]].toarray().ravel().astype(float)) for c in (j, i))
        return a @ b / np.linalg.norm(a) / np.linalg.norm(b) / (b > 0).sum() ** damping

    base = direct(0, song[0, 0]) / sim[0, 0]
    for j in (0, 77, 4999):
        for c in (0, 49):
            assert sim[j, c] * base == pytest.approx(direct(j, song[j, c]), rel=5e-3)


def test_takeaway_numbers():
    s = load("summary")
    assert 0 < s["threePicks"]["deep"]["hit"] < s["threePicks"]["familiar"]["hit"] < 1
    assert s["threePicks"]["deep"]["listeners"] < s["threePicks"]["familiar"]["listeners"]
    als, item = (np.load(ROOT / f"data/work/eval_{n}.npz")["hit"] for n in ("als", "item"))
    assert s["leadOverItem"][0] == pytest.approx(als.mean() - item.mean())
