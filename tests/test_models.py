import numpy as np
import pytest
import scipy.sparse as sp
from pipeline import models as M
from pipeline.evaluate import metrics, paired_range, split

rng = np.random.default_rng(1)
X = sp.csr_matrix(rng.poisson(0.6, (80, 30)).astype("float32"))
ALL = [M.Popularity(), M.ItemItem(5), M.UserUser(10), M.Cluster(4), M.PureSVD(5), M.ALS(5, rounds=2)]


@pytest.mark.parametrize("model", ALL, ids=lambda m: type(m).__name__)
def test_never_recommends_a_known_song(model):
    rows = np.arange(80)
    top = M.top_n(model.fit(X).score(rows), X, 5)
    assert top.shape == (80, 5)
    assert all(len(set(t)) == 5 and not set(t) & set(X[u].indices) for u, t in enumerate(top))


def test_top_n_order():
    assert M.top_n([[1, 9, 5, 7]], sp.csr_matrix([[0, 1, 0, 0]]), 2).tolist() == [[3, 2]]


def test_item_similarity_by_hand():
    plays = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 1], [0, 0, 1]], "float32"))
    S = M.ItemItem(3).fit(plays).S
    assert S[0, 1] == pytest.approx(1 / np.sqrt(2)) and S[0, 2] == pytest.approx(0.5)
    assert S[1, 2] == 0 and S[0, 0] == 0


def test_als_step_matches_full_solve():
    m, F = M.ALS(4, reg=2.0), rng.normal(size=(30, 4)).astype("float32")
    C = M.weights(X)
    got = m._solve(C, F)
    c = C[3].toarray().ravel()
    want = np.linalg.solve(F.T @ np.diag(1 + c) @ F + 2 * np.eye(4), F.T @ ((1 + c) * (c > 0)))
    assert np.allclose(got[3], want, atol=1e-4)


def test_split_keeps_hidden_songs_out_of_training():
    train, hidden, tune, test = split(X, n_eval=40)
    assert train.multiply(hidden).nnz == 0 and train.nnz + hidden.nnz == X.nnz
    assert not set(tune) & set(test) and len(tune) == len(test) == 20
    assert set(np.flatnonzero(hidden.getnnz(axis=1))) == set(tune) | set(test)


def test_metrics_by_hand():
    hidden = sp.csr_matrix(np.array([[1, 1, 0, 0, 0], [0, 0, 0, 0, 1]]))
    m = metrics(np.array([[2, 0], [2, 3]]), hidden)
    assert m["hit"].tolist() == [1, 0] and m["recall"].tolist() == [0.5, 0]
    g = 1 / np.log2(3)
    assert m["ndcg"][0] == pytest.approx(g / (1 + g)) and m["ndcg"][1] == 0


def test_paired_range():
    mean, lo, hi = paired_range(np.ones(50), np.zeros(50))
    assert (mean, lo, hi) == (1, 1, 1)
