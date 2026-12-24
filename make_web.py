"""Make web/, the copy that is safe to share by link: python3 make_web.py

It is the same page as site/, without anyone's full listening history.
"""
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SITE, WEB = ROOT / "site", ROOT / "web"
ABOUT = ('<meta name="claude:search" content="Hidden Track, a music recommender. Pick songs you like and get ten more, each with a reason, '
         'then switch between Familiar and Less obvious. Also compares six recommendation models on real, anonymous listening data. Lilac page with drawn record sleeves.">')

(WEB / "data").mkdir(parents=True, exist_ok=True)
for name in ("songs", "neighbours", "metrics", "summary"):
    shutil.copy(SITE / f"data/{name}.js", WEB / "data")

head, body = (SITE / "data/listeners.js").read_text().split("=[", 1)
people = json.loads("[" + body.rstrip().rstrip(";"))
kept = [{"count": len(p["songs"]), "recs": p["recs"]} for p in people]
(WEB / "data/listeners.js").write_text(f"{head}={json.dumps(kept, separators=(',', ':'))};\n")

page = (SITE / "index.html").read_text()
assert page.count("</title>") == 1
(WEB / "index.html").write_text(page.replace("</title>", "</title>\n" + ABOUT))

# the same page as one file, to send or host anywhere
one = (WEB / "index.html").read_text()
for name in ("songs", "neighbours", "listeners", "metrics", "summary"):
    tag, data = f'<script src="data/{name}.js"></script>', (WEB / f"data/{name}.js").read_text()
    assert one.count(tag) == 1 and "</script" not in data.lower() and "<!--" not in data
    one = one.replace(tag, f"<script>{data}</script>")
(ROOT / "hidden-track.html").write_text(one)
print("Saved", WEB, "and hidden-track.html")
