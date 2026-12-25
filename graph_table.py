"""graph_table.py - statistics of the networks for Table datasets_statistics.

Uses the same instances as experiments.py (same seeds, rho, sizes and cache). BA and WS: mean over
the graph seeds; LANL: one graph, distances estimated from a sample of BFS sources.

Usage: python graph_table.py --sizes 100 500 1000 --graph-seeds 10
"""
import argparse
import numpy as np

import experiments as X
from graphs import get_instance, graph_stats

COLS = ["V", "E", "D", "max_in", "max_out", "CC", "APL", "density", "SDD", "reciprocity", "dist"]
HEAD = [r"$|V|$", r"$|E|$", r"$D$", r"$M_{in}$", r"$M_{out}$", r"$C_C$", r"$A_{PL}$", r"$N_D$",
        r"$S_{DD}$", r"$r$", r"$d$"]


def stats_of(name, n, seeds, cache, lanl_edges, lanl_sources):
    rows = []
    for s in seeds:
        G, entry, target, dist = get_instance(name, seed=s, rho=X.RHO, n=n, cache_dir=cache,
                                              lanl_edges=lanl_edges)
        st = graph_stats(G, n_sources=lanl_sources if name.startswith("LANL") else None)
        st["dist"] = dist                                   # entry-target distance d
        rows.append(st)
    return {c: float(np.mean([r[c] for r in rows])) for c in COLS}


def fmt(c, v):
    if c in ("V", "E", "max_in", "max_out"):
        return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"
    if c in ("D", "dist"):
        return f"{v:.1f}" if not float(v).is_integer() else f"{v:.0f}"
    return f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", default=["BA", "WS", "LANL"])     # LANL: both targets
    ap.add_argument("--sizes", nargs="+", type=int, default=[X.N0])
    ap.add_argument("--graph-seeds", type=int, default=10)
    ap.add_argument("--cache", default="graphs_cache")
    ap.add_argument("--lanl-edges", default="lanl_edges.txt")
    ap.add_argument("--lanl-sources", type=int, default=500, help="BFS sources sampled on LANL")
    args = ap.parse_args()

    print(r"\begin{tabular}{l" + "c" * len(COLS) + "}")
    print(r"\toprule")
    print("Graph & " + " & ".join(HEAD) + r" \\")
    print(r"\midrule")
    graphs = []
    for g in args.graphs:                                   # LANL: one row per target
        graphs += [f"LANL-{x}" for x in X.LANL_TARGETS] if g == "LANL" else [g]
    for g in graphs:
        lanl = g.startswith("LANL")
        for n in ([None] if lanl else args.sizes):
            seeds = [0] if lanl else range(args.graph_seeds)
            st = stats_of(g, n or X.N0, seeds, args.cache, args.lanl_edges, args.lanl_sources)
            label = g if lanl else f"{g} ({n})"
            print(label + " & " + " & ".join(fmt(c, st[c]) for c in COLS) + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


if __name__ == "__main__":
    main()