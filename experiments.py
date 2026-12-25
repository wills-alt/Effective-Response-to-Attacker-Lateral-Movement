"""experiments.py - raw results of scenarios S1-S6.

Only generates data: one CSV row per run (configuration + metrics). Figures, tables and the
Wilcoxon tests are produced by analysis.py from this CSV.

A configuration is (n, defender, attacker, full, q, m0, T); a run adds (graph, graph_seed, seed).
Runs shared by several scenarios are computed once. Paired runs: the same (graph, graph_seed, seed)
for every defender. The script is resumable: runs already in the CSV are skipped.

  S1  price of incomplete information: ODS vs ODS-full, equilibrium attacker,
      |V| = N0, q in Q_SWEEP x m0 in M0_SWEEP
  S2  ODS vs fixed heuristics, equilibrium attacker, T sweep  (|V| = N0, q = Q0, m0 = M0)
  S3  ODS vs fixed heuristics, adaptive attacker, T sweep
  S4  ODS vs randomized heuristics, equilibrium attacker, T sweep
  S5  ODS vs randomized heuristics, adaptive attacker, T sweep
  S6  full knowledge, ODS, ODS-LP, ODS-C (C instead of 2C), NOU, |V| in N_FULL (comparison with [18])
  S7  LAYERED graphs, K entries into sigma: ODS vs GCS, GCS-R, DDS, MTDS, RDS, both attackers;
      and ODS vs NOU under full knowledge

Usage:
  python experiments.py --graphs BA WS --graph-seeds 10 --runs 100 --out results.csv
  python experiments.py --graphs BA --scenarios S6 --runs 20      # e.g. fewer runs for S6
LANL (two targets, complete information, ODS vs GCS/DDS/MTDS and NOU): python experiments.py --graphs LANL
S7: python experiments.py --graphs LAYERED --graph-seeds 10 --runs 100 --out results_layered.csv
"""
import argparse, csv, os, time
from multiprocessing import Pool

from graphs import get_instance
from episode import run_episode
from metrics import episode_metrics, METRICS

# ----------------------------------------------------------------------------- settings
PARAMS = {"a_c": 0.5, "r_c": 0.65}
T0 = 2.0                                  # default T (set to the paper's value)
T_SWEEP = [0.5, 1.0, 2.0, 4.0, 8.0]
Q0, M0 = 0.02, 1                          # default incomplete information
Q_SWEEP, M0_SWEEP = [0.0, 0.02, 0.05, 0.1], [0, 1, 2]
N0 = 100                                  # default size of BA/WS (S1-S5)
N_FULL = [100, 150, 200, 300, 350, 400, 500]  # size sweep with full knowledge (S6)
RHO = 0.3                                 # BA/WS: fraction of reciprocal edges (LANL uses its real edges)
# LANL targets: the most connected server at distance >= 3 from the red-team entry (1,274 incoming
# authentications) and a top-1% server at distance 5 (51 incoming, median 3)
LANL_TARGETS = ["C3395", "C14551"]

K_SWEEP = [1, 2, 4, 8, 16]                # S7: number of entries into sigma (LAYERED graphs)

FIXED = ["GCS", "DDS", "MTDS"]
RANDOMIZED = ["GCS-R", "DDS-R", "MTDS-R", "RDS"]


def scenarios() -> dict:
    """{scenario: list of configurations (n, defender, attacker, full, q, m0, T)}."""
    S = {}
    S["S1"] = [(N0, d, "equilibrium", full, q, m0, T0)
               for q in Q_SWEEP for m0 in M0_SWEEP for d, full in (("ODS", False), ("ODS", True))]
    sweep = lambda defs, att: [(N0, d, att, False, Q0, M0, T) for T in T_SWEEP for d in defs]
    S["S2"] = sweep(["ODS"] + FIXED, "equilibrium")
    S["S3"] = sweep(["ODS"] + FIXED, "best_response")
    S["S4"] = sweep(["ODS"] + RANDOMIZED, "equilibrium")
    S["S5"] = sweep(["ODS"] + RANDOMIZED, "best_response")
    S["S6"] = [(n, d, "equilibrium", True, 0.0, 0, T0) for n in N_FULL for d in ("ODS", "ODS-LP", "ODS-C", "NOU")]
    # S7 (LAYERED graphs only; n = K entries into sigma): ODS vs heuristics, both attackers
    S["S7"] = ([(K, d, a, False, Q0, M0, T0) for K in K_SWEEP for a in ("equilibrium", "best_response")
                for d in ["ODS", "GCS", "GCS-R", "DDS", "MTDS", "RDS"]]
               # comparison with NOU [18] on the same graphs, in its setting (full knowledge)
               + [(K, d, "equilibrium", True, 0.0, 0, T0) for K in K_SWEEP for d in ("ODS", "ODS-LP", "ODS-C", "NOU")])
    return S


def lanl_configurations(selected=None) -> list:
    """LANL (each target separately): complete information; ODS and the fixed heuristics (GCS, DDS,
    MTDS) against the equilibrium and the adaptive attacker, NOU against its own equilibrium
    attacker; T sweep. Stored at size N0."""
    confs = set()
    for T in T_SWEEP:
        for d in ["ODS"] + FIXED:
            for a in ("equilibrium", "best_response"):
                confs.add((N0, d, a, True, 0.0, 0, T))
        confs.add((N0, "NOU", "equilibrium", True, 0.0, 0, T))
        # computation time on LANL: our game by LP, and the C variant (closed form)
        confs.add((N0, "ODS-LP", "equilibrium", True, 0.0, 0, T))
        confs.add((N0, "ODS-C", "equilibrium", True, 0.0, 0, T))
    return sorted(confs)


def configurations(selected=None, lanl: bool = False, layered: bool = False) -> list:
    """Distinct configurations of the selected scenarios. With full knowledge, q does not matter
    and is set to 0, so identical runs are not repeated; m0 is kept, since it sets the attacker's
    true initial position (drawn from b_0), and ODS and ODS-full must face the same intrusions.
    LANL: see lanl_configurations (complete information only)."""
    if lanl:
        return lanl_configurations(selected)
    confs = set()
    for name, lst in scenarios().items():
        if selected and name not in selected:
            continue
        if (name == "S7") != layered:                  # S7 only on LAYERED graphs, and only S7
            continue
        for n, d, a, full, q, m0, T in lst:
            confs.add((n, d, a, full, 0.0, m0, T) if full else (n, d, a, full, q, m0, T))
    return sorted(confs)


FIELDS = ["graph", "n", "graph_seed", "entry", "target", "distance", "defender", "attacker", "full",
          "q", "m0", "T", "seed", "outcome", "stages", "wall_time"] + METRICS


def _key(graph, n, gseed, d, a, full, q, m0, T, seed) -> tuple:
    return (graph, int(n), int(gseed), d, a, str(full) == "True", float(q), int(m0), float(T), int(seed))


def run_one(task: tuple) -> dict:
    """One episode and its metrics (executed in a worker process)."""
    graph, gseed, (n, d, a, full, q, m0, T), seed, cache_dir = task
    G, entry, target, dist = get_instance(graph, seed=gseed, rho=RHO, n=n, cache_dir=cache_dir)
    t0 = time.perf_counter()
    out = run_episode(G, entry, target, d, dict(PARAMS, T=T, q=q, m0=m0), seed=seed,
                      attacker_name=a, full_knowledge=full)
    wall = time.perf_counter() - t0
    m = episode_metrics(out, G, target)
    return {"graph": graph, "n": n if graph == "LAYERED" else G.number_of_nodes(),
            "graph_seed": gseed, "entry": entry,
            "target": target, "distance": dist, "defender": d, "attacker": a, "full": full,
            "q": q, "m0": m0, "T": T, "seed": seed, "outcome": out["outcome"],
            "stages": out["stages"], "wall_time": wall, **m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", nargs="+", default=["BA", "WS"])
    ap.add_argument("--graph-seeds", type=int, default=10)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--scenarios", nargs="*", default=None, help="e.g. S1 S6 (default: all)")
    ap.add_argument("--sizes", nargs="*", type=int, default=None,
                    help="restrict to these |V| (e.g. --sizes 100); default: all")
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--cache", default="graphs_cache")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    done = set()
    if os.path.exists(args.out):
        # resume: keep the complete rows only (an interruption can leave a half-written last line)
        with open(args.out, newline="") as f:
            rows = list(csv.DictReader(f))
        good = []
        header = list(rows[0].keys()) if rows else FIELDS
        for r in rows:
            try:
                # LANL rows store the real graph size; they are keyed on the default size N0
                k = _key(r["graph"], N0 if r["graph"].startswith("LANL") else r["n"], r["graph_seed"],
                         r["defender"], r["attacker"], r["full"], r["q"], r["m0"], r["T"], r["seed"])
                if any(r.get(c) in (None, "") for c in header if c != "delay"):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                continue
            done.add(k); good.append(r)
        if len(good) < len(rows):
            print(f"removed {len(rows) - len(good)} incomplete row(s) from {args.out}")
            with open(args.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=header); w.writeheader(); w.writerows(good)

    graphs = []
    for g in args.graphs:                             # "LANL": one instance per target
        graphs += [f"LANL-{t}" for t in LANL_TARGETS] if g == "LANL" else [g]
    tasks = []
    for g in graphs:
        lanl = g.startswith("LANL")
        for gs in ([0] if lanl else range(args.graph_seeds)):
            for c in configurations(args.scenarios, lanl, layered=(g == "LAYERED")):
                if args.sizes and not lanl and c[0] not in args.sizes:
                    continue
                for s in range(args.runs):
                    if _key(g, c[0], gs, *c[1:], s) not in done:
                        tasks.append((g, gs, c, s, args.cache))
    print(f"{len(tasks)} runs to do ({len(done)} already in {args.out})")

    for t in {(g, gs, c[0]) for g, gs, c, _, _ in tasks}:    # build the cached instances first
        get_instance(t[0], seed=t[1], rho=RHO, n=t[2], cache_dir=args.cache)

    new = not os.path.exists(args.out)
    fields = FIELDS
    if not new:                                       # append with the existing file's columns
        with open(args.out, newline="") as f:
            fields = next(csv.reader(f), FIELDS)
        if set(FIELDS) - set(fields):
            print(f"note: {args.out} has no column {sorted(set(FIELDS) - set(fields))}; "
                  "new rows are written without it (use a new --out file to keep it)")
    with open(args.out, "a", newline="") as f, Pool(args.workers) as pool:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        t0 = time.perf_counter()
        for i, row in enumerate(pool.imap_unordered(run_one, tasks, chunksize=4), 1):
            w.writerow(row)
            if i % 500 == 0 or i == len(tasks):
                f.flush()
                print(f"{i}/{len(tasks)} runs, {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()