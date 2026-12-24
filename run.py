"""Raw files to finished page: python run.py"""
import os
import subprocess
import sys

GROUPS = [["pop", "item", "svd"], ["user", "clus"], ["als"]]
ENV = os.environ | {k: "2" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}


def together(*commands):
    jobs = [subprocess.Popen([sys.executable, "-m", *c], cwd=os.path.dirname(os.path.abspath(__file__)), env=ENV)
            for c in commands]
    if any([j.wait() for j in jobs]):
        sys.exit("A step failed. See the message above.")


if __name__ == "__main__":
    together(["pipeline.prepare"])
    together(*(["pipeline.evaluate", *g] for g in GROUPS))
    together(*(["pipeline.export", "recs", *g] for g in GROUPS))
    together(["pipeline.export", "site"])
    print("Done. Open site/index.html")
