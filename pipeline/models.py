"""Six ways to rank songs. Each has fit(plays) and score(rows) -> one score per song."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd


def weights(plays):
    W = plays.astype("float32").copy()
    W.data = np.log1p(W.data)
    return W


def top_n(scores, known, n=10):
    """Best n songs per row, best first, never one the listener already plays."""
    s = np.array(scores, dtype="float32")
    known = known.tocsr()
    s[np.repeat(np.arange(s.shape[0]), np.diff(known.indptr)), known.indices] = -np.inf
    best = np.argpartition(-s, n, axis=1)[:, :n]
    return np.take_along_axis(best, np.argsort(-np.take_along_axis(s, best, 1), axis=1, kind="stable"), 1)


def keep_largest(S, k):
    """Zero all but the k largest values in each row of a dense array."""
    if k >= S.shape[1]:
        return S
    cut = np.partition(S, -k, axis=1)[:, -k][:, None]
    return np.where(S >= cut, S, 0)


class Popularity:
    def fit(self, plays):
        self.share = plays.getnnz(axis=0).astype("float32") / plays.shape[0]
        return self

    def score(self, rows):
        return np.tile(self.share, (len(rows), 1))


class ItemItem:
    """Songs that share listeners with yours (cosine similarity)."""
    def __init__(self, k=50):
        self.k = k

    def fit(self, plays):
        self.W = weights(plays)
        N = normalize(self.W, axis=0)
        S = (N.T @ N).toarray()
        np.fill_diagonal(S, 0)
        self.S = keep_largest(S, self.k)  # row j: the k songs most like song j
        return self

    def score(self, rows):
        return self.W[rows] @ self.S


class UserUser:
    """What the k most similar listeners play."""
    def __init__(self, k=200):
        self.k = k

    def fit(self, plays):
        self.W = weights(plays)
        self.N = normalize(self.W, axis=1).tocsr()
        self.NT = self.N.T.tocsr()
        return self

    def nearest(self, rows):
        sim = (self.N[rows] @ self.NT).toarray()
        sim[np.arange(len(rows)), rows] = 0
        who = np.argpartition(-sim, self.k, axis=1)[:, : self.k]
        return who, np.take_along_axis(sim, who, 1)

    def score(self, rows):
        out = []
        for part in np.array_split(np.asarray(rows), max(1, len(rows) // 500)):
            who, sim = self.nearest(part)
            pick = sp.csr_matrix((sim.ravel(), who.ravel(), np.arange(0, who.size + 1, self.k)),
                                 shape=(len(part), self.N.shape[0]))
            out.append((pick @ self.N).toarray())
        return np.vstack(out)


class PureSVD:
    """Hidden taste patterns from a matrix factorisation of the plays."""
    def __init__(self, factors=50):
        self.factors = factors

    def fit(self, plays):
        U, s, self.V = randomized_svd(normalize(weights(plays)), self.factors, n_iter=4, random_state=0)
        self.P, self.Q = U * s, self.V.T
        return self

    def score(self, rows):
        return self.P[rows] @ self.Q.T


class Cluster:
    """What is popular within the listener's taste group."""
    def __init__(self, groups=50):
        self.groups = groups

    def fit(self, plays):
        P = normalize(PureSVD(30).fit(plays).P)
        self.group = MiniBatchKMeans(self.groups, random_state=0, n_init=3, batch_size=4096).fit_predict(P)
        self.size = np.bincount(self.group, minlength=self.groups)
        G = sp.csr_matrix((np.ones(len(P), "float32"), (self.group, np.arange(len(P)))), shape=(self.groups, len(P)))
        self.players = (G @ (plays > 0).astype("float32")).toarray()
        overall = plays.getnnz(axis=0) / plays.shape[0]
        self.share = ((self.players + 20 * overall) / (self.size[:, None] + 20)).astype("float32")
        return self

    def score(self, rows):
        return self.share[self.group[rows]]


class ALS:
    """Implicit-feedback matrix factorisation (Hu, Koren and Volinsky, 2008)."""
    def __init__(self, factors=64, alpha=10.0, reg=10.0, rounds=8):
        self.factors, self.alpha, self.reg, self.rounds = factors, alpha, reg, rounds

    def _solve(self, C, F):
        """C holds each pair's extra confidence; every unplayed pair has confidence 1."""
        base = F.T @ F + self.reg * np.eye(F.shape[1], dtype="float32")
        out = np.zeros((C.shape[0], F.shape[1]), "float32")

        def some(rows):
            for r in rows:
                a, b = C.indptr[r], C.indptr[r + 1]
                if a < b:
                    f, c = F[C.indices[a:b]], C.data[a:b]
                    out[r] = np.linalg.solve(base + (f.T * c) @ f, f.T @ (1 + c))

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(some, np.array_split(np.arange(C.shape[0]), 16)))
        return out

    def fit(self, plays):
        C = weights(plays).tocsr() * np.float32(self.alpha)
        CT = C.T.tocsr()
        self.Q = np.random.default_rng(0).normal(0, 0.1, (C.shape[1], self.factors)).astype("float32")
        for _ in range(self.rounds):
            self.P = self._solve(C, self.Q)
            self.Q = self._solve(CT, self.P)
        self.P = self._solve(C, self.Q)
        return self

    def score(self, rows):
        return self.P[rows] @ self.Q.T
