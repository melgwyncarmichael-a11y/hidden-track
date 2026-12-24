"""Turn the raw downloads into a small, clean listeners x songs table."""
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

N_SONGS, MIN_SONGS, N_USERS, SEED = 5_000, 30, 50_000, 42


def bad_song_ids(path):
    """Song ids whose title and artist the dataset's authors say not to trust."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return set(re.findall(r"^ERROR: <(SO\w+) TR\w+>", text, flags=re.M))


def song_key(artist, title):
    return tuple(re.sub(r"[\W_]+", " ", s.casefold()).strip() for s in (artist, title))


LABEL = re.compile(r"\s*[(\[](?![^()\[\]]*\blive\b)[^()\[\]]*\b(?:(?:album|lp|single) version|radio edit|explicit|"
                   r"remaster(?:ed)?|amended|clean|edited)\b[^()\[\]]*[)\]]", re.I)


def drop_label(title):
    """Remove labels such as '(Album Version)', which hide repeats. Live versions keep theirs."""
    return LABEL.sub("", title).strip() or title


def tidy(text):
    """The source swaps some punctuation for underscores: 'Hey_ Soul Sister'."""
    return re.sub(r"_(?=\s)", ",", text.strip()).strip("_ ")


def read_songs(path):
    import h5py
    with h5py.File(path) as f:
        meta, year = f["metadata/songs"], f["musicbrainz/songs"]["year"]
        songs = pd.DataFrame({
            name: pd.Series(meta[col]).str.decode("utf-8", errors="replace")
            for name, col in [("song_id", "song_id"), ("title", "title"),
                              ("artist", "artist_name"), ("release", "release")]})
    songs["year"] = year
    return songs.drop_duplicates("song_id").set_index("song_id")


def read_plays(path):
    """Return listener number, song number, play count and the song ids. Listener ids are dropped."""
    index, users, items, counts = {}, [], [], []
    last, n = None, -1
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        for chunk in pd.read_csv(f, sep="\t", header=None, names=["u", "s", "c"],
                                 chunksize=4_000_000, dtype={"c": "int32"}):
            u = chunk.u.to_numpy()
            number = np.cumsum(np.r_[u[0] != last, u[1:] != u[:-1]]) + n  # each listener's rows are together
            n, last = number[-1], u[-1]
            codes, names = pd.factorize(chunk.s)
            items.append(np.array([index.setdefault(x, len(index)) for x in names], "int32")[codes])
            users.append(number.astype("int32"))
            counts.append(chunk.c.to_numpy())
    return *map(np.concatenate, (users, items, counts)), list(index)


def build(U, I, C, songs, bad, n_songs=N_SONGS, min_songs=MIN_SONGS, n_users=N_USERS, seed=SEED):
    """`songs` has one row per song number, indexed by song id."""
    plays_by, stats = np.bincount(I, minlength=len(songs)), {}
    ok = ~songs.index.isin(bad) & ~songs.artist.str.contains("karaoke", case=False).to_numpy()
    stats["songs_removed"] = int((~ok).sum())
    order = np.argsort(-plays_by, kind="stable")
    head, target = {}, np.full(len(songs), -1)
    songs = songs.assign(title=songs.title.map(drop_label))
    artist, title = songs.artist.to_numpy(), songs.title.to_numpy()
    for i in order[ok[order]]:  # the most played version stands for its repeats
        target[i] = head.setdefault(song_key(artist[i], title[i]), i)
    total = np.bincount(target[ok], weights=plays_by[ok], minlength=len(songs))
    keep = np.argsort(-total, kind="stable")[: int(n_songs * 1.3)]
    keep = keep[total[keep] > 0]
    small = np.full(len(songs), -1)
    small[keep] = np.arange(len(keep))
    col = np.where(target >= 0, small[target], -1)[I]
    m = col >= 0
    X = sp.csr_matrix((C[m].astype("float32"), (U[m], col[m])), shape=(U.max() + 1, len(keep)))
    X.sum_duplicates()
    best = np.argsort(-X.getnnz(axis=0), kind="stable")[:n_songs]
    X, keep = X[:, best].tocsr(), keep[best]
    active = np.flatnonzero(X.getnnz(axis=1) >= min_songs)
    stats["listeners_eligible"] = len(active)
    chosen = np.random.default_rng(seed).permutation(active)[:n_users]
    out = songs.iloc[keep].reset_index()
    known_year = pd.Series(np.where(songs.year > 0, songs.year, np.nan)).groupby(target).min()
    out["year"] = known_year.reindex(keep).fillna(0).astype(int).to_numpy()
    for c in ("title", "artist", "release"):
        out[c] = out[c].map(tidy)
    X = X[chosen].tocsr()
    X.sort_indices()
    return X, out, stats


def main(root):
    raw, work = root / "data/raw", root / "data/work"
    work.mkdir(parents=True, exist_ok=True)
    source, cache = raw / "train_triplets.txt.zip", work / "raw.npz"
    if not cache.exists() or cache.stat().st_mtime < source.stat().st_mtime:
        U, I, C, ids = read_plays(source)
        np.savez(cache, U=U, I=I, C=C, ids=np.array(ids))
    saved = np.load(cache)
    U, I, C, ids = saved["U"], saved["I"], saved["C"], saved["ids"].tolist()
    songs = read_songs(raw / "msd_summary_file.h5").reindex(ids)
    stats = {"listeners": int(U.max() + 1), "songs": len(ids), "pairs": len(U), "once": float((C == 1).mean())}
    X, songs, more = build(U, I, C, songs, bad_song_ids(raw / "sid_mismatches.txt"))
    sp.save_npz(work / "plays.npz", X)
    songs.to_csv(work / "songs.csv", index=False)
    pd.Series(stats | more).to_json(work / "stats.json")
    print("prepared", X.shape, X.nnz, stats | more)


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
