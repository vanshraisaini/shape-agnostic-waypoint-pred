"""Paired comparison of two closed_loop runs over the same episodes (same seeds, worlds and robots).

  python tools/compare_runs.py outputs/a_300 outputs/b_300
  python tools/compare_runs.py outputs/bench_v1/plain outputs/bench_v1/guided     # a folder of runs (benchmark.sh)

Prints success with 95% Wilson intervals, and an exact McNemar test: of the episodes that only one of the
two policies solved, is the split more lopsided than a fair coin? Then success per shape family and world.
"""
import csv
import sys
from math import comb, sqrt
from pathlib import Path


def load(run):
    """One run (episodes.csv), or a folder of runs (one per sub-folder, e.g. a benchmark's parts)."""
    run = Path(run)
    files = [run / "episodes.csv"] if (run / "episodes.csv").exists() else sorted(run.glob("*/episodes.csv"))
    if not files:
        raise SystemExit(f"no episodes.csv in {run} or its sub-folders")
    rows = {}
    for p in files:
        part = "" if p.parent == run else p.parent.name
        with open(p) as f:
            for r in csv.DictReader(f):
                r["part"] = part
                rows[(part, r["episode"], r["seed"], r["world"], r["family"], r["length"], r["width"])] = r
    return {k: r for k, r in rows.items() if r["outcome"] != "infeasible"}


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    A, B = load(sys.argv[1]), load(sys.argv[2])
    keys = [k for k in A if k in B]
    if not keys:
        raise SystemExit("the runs share no episodes")
    if len(keys) < max(len(A), len(B)):
        print(f"WARNING: comparing the {len(keys)} shared episodes only (runs have {len(A)} and {len(B)})")
    ok = [[r[k]["outcome"] == "success" for k in keys] for r in (A, B)]
    n = len(keys)
    for tag, run, r, s in zip("AB", sys.argv[1:], (A, B), ok):
        lo, hi = wilson(sum(s), n)
        bad = {o: sum(r[k]["outcome"] == o for k in keys) for o in ("collision", "stuck", "timeout")}
        spl = sum(float(r[k]["spl"]) for k in keys) / n
        print(f"{tag} {Path(run).name}: success {sum(s)}/{n} = {sum(s) / n:.1%} [{lo:.1%}, {hi:.1%}]  SPL {spl:.3f}  "
              + "  ".join(f"{o} {c}" for o, c in bad.items()))
    only_a = sum(a and not b for a, b in zip(*ok))
    only_b = sum(b and not a for a, b in zip(*ok))
    print(f"only A solved {only_a}, only B solved {only_b}, McNemar p = {mcnemar(only_a, only_b):.3f}")
    groups = (("part", 0), ("family", 4), ("world", 3)) if any(k[0] for k in keys) else (("family", 4), ("world", 3))
    for name, i in groups:
        for g in sorted({k[i] for k in keys}):
            idx = [j for j, k in enumerate(keys) if k[i] == g]
            a, b = sum(ok[0][j] for j in idx), sum(ok[1][j] for j in idx)
            oa = sum(ok[0][j] and not ok[1][j] for j in idx)
            ob = sum(ok[1][j] and not ok[0][j] for j in idx)
            print(f"  {name:6s} {g:10s} n {len(idx):3d}  A {a / len(idx):6.1%}  B {b / len(idx):6.1%}"
                  f"   only A {oa:2d}  only B {ob:2d}  p {mcnemar(oa, ob):.3f}")


if __name__ == "__main__":
    main()
