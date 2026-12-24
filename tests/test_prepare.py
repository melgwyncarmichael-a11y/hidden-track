import numpy as np
import pandas as pd
from pipeline.prepare import bad_song_ids, build, drop_label, song_key, tidy

SONGS = pd.DataFrame(
    [["Hey_ You", "Ann", "A", 0], ["HEY YOU", "ann", "B", 1999], ["Wrong", "X", "C", 2000],
     ["Solo", "Bob", "D", 0], ["Rare", "Cy", "E", 1980]],
    columns=["title", "artist", "release", "year"], index=pd.Index(list("abcde"), name="song_id"))
# (listener, song, plays)
T = np.array([(0, 0, 2), (0, 1, 3), (0, 3, 1), (1, 0, 1), (1, 3, 4), (2, 2, 9), (2, 3, 1), (3, 4, 1), (3, 0, 5), (3, 3, 2)])


def run(**k):
    return build(*T.T, SONGS, {"c"}, **{"n_songs": 2, "min_songs": 2, "n_users": 10, "seed": 0, **k})


def test_reads_wrong_and_unverified_ids(tmp_path):
    p = tmp_path / "m.txt"
    p.write_text("ERROR: <SOAA1 TRB2> A  -  B  !=  C  -  D\nERROR: <SOCC3 TRD4>   -    !=  E  -  F\n")
    assert bad_song_ids(p) == {"SOAA1", "SOCC3"}


def test_repeats_combine_and_bad_songs_go():
    X, songs, stats = run()
    assert set(songs.song_id) == {"a", "d"}  # c is listed, e is too rare, b joins a
    a = list(songs.song_id).index("a")
    assert sorted(X[:, a].toarray().ravel()) == [1, 5, 5]  # 2 + 3 combined
    assert songs.year[a] == 1999 and songs.title[a] == "Hey, You"


def test_karaoke_acts_go():
    songs = SONGS.assign(artist=["Ann", "ann", "X", "Karaoke Kings", "Cy"])
    assert "d" not in set(build(*T.T, songs, {"c"}, 5, 1, 10, 0)[1].song_id)


def test_listener_cutoffs():
    X, _, stats = run()
    assert X.shape[0] == stats["listeners_eligible"] == 3  # listener 2 has one usable song
    assert run(n_users=2)[0].shape[0] == 2


def test_text_helpers():
    assert song_key("Björk", "Undo!") == song_key("björk", "undo")
    assert song_key("A", "Same") != song_key("B", "Same")
    assert tidy("Who Are You_") == "Who Are You"


def test_version_labels():
    assert drop_label("Creep (Explicit)") == drop_label("Creep (Album Version)") == "Creep"
    assert drop_label("The Remedy (I Won't Worry) (New EQ'd LP Version)") == "The Remedy (I Won't Worry)"
    assert drop_label("Harvest (1991 Live LP Version)") == "Harvest (1991 Live LP Version)"
    assert drop_label("(Explicit)") == "(Explicit)"
