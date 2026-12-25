"""metrics.py - evaluation metrics from the outputs of run_episode.

episode_metrics   metrics of one run, at the end or at a horizon H (period H, from the log)
summarize         mean and 95% confidence interval of each metric over N runs
paired_compare    ODS vs another defender on the same seeds: mean difference, 95% CI, Wilcoxon p-value
"""
import numpy as np
import networkx as nx
from scipy import stats

from game import sigma_centrality

METRICS = ["target_reached", "contained", "min_dist", "infected", "delay", "isolated",
           "unnecessary", "connectivity", "decision_time", "support", "payoff", "first_capture"]


def episode_metrics(out: dict, G0: nx.DiGraph, target, H: int = None) -> dict:
    """Metrics of one run (output of run_episode) on its initial graph G0.

    H: horizon; None = end of the run. A run that ended before H is evaluated at its end.
      target_reached  1 if the attacker compromised sigma within the horizon
      contained       1 if the run ended, within the horizon, with the attacker cut off from sigma
      min_dist        smallest C^sigma, on the initial graph, over the compromised nodes
                      (0 if sigma was reached): how close the attacker came to the target
      infected        number of compromised nodes (extent of infection)
      delay           (k - d) / d * 100, k = periods needed to reach sigma, d = initial distance
                      (Noureddine et al.); defined only if sigma is reached (NaN otherwise)
      isolated        number of isolated nodes; unnecessary: of which outside the attacker's
                      true frontier S_z (she could not attack them; 0 under full knowledge)
      connectivity    largest weakly connected component of the remaining graph / |V|
      decision_time   mean time per defender decision (s); support: mean size of his support
      payoff          defender's mean stage payoff (Table 1), the quantity the equilibrium optimizes
      first_capture   C^sigma (initial graph) of the node where the attacker is blocked for the
                      first time: how far from the target she is intercepted (NaN if never)
    """
    log = out["log"] if H is None else out["log"][:H]
    k = len(log)
    ended = H is None or out["stages"] <= H                  # run finished within the horizon
    reached = any(r["target_reached"] for r in log)

    compromised = set(out["initial_compromised"]) | {r["newly"] for r in log if r["newly"] is not None}
    n0 = G0.number_of_nodes()
    C0 = sigma_centrality(G0, target, n0)
    isolated = [r["d"] for r in log if r["d"] is not None]

    G = G0.copy()
    G.remove_nodes_from(isolated)
    lwcc = max((len(c) for c in nx.weakly_connected_components(G)), default=0)
    d0 = out["initial_dist"]
    return {"target_reached": int(reached),
            "contained": int(ended and out["outcome"] == "contained"),
            "min_dist": 0 if reached else min(C0[u] for u in compromised),
            "infected": len(compromised),
            "delay": 100.0 * (k - d0) / d0 if reached and d0 > 0 else float("nan"),
            "isolated": len(isolated),
            "unnecessary": sum(not r["d_in_frontier"] for r in log if r["d"] is not None),
            "connectivity": lwcc / n0,
            "decision_time": float(np.mean([r["decision_time"] for r in log])) if log else 0.0,
            "support": float(np.mean([r["support"] for r in log])) if log else 0.0,
            "payoff": float(np.mean([r["payoff"] for r in log])) if log else 0.0,
            "first_capture": next((float(C0[r["w"]]) for r in log if r["blocked"]), float("nan"))}


def _ci95(x: np.ndarray):
    """Mean and half-width of the 95% confidence interval (Student t), ignoring NaN values
    (delay of runs in which sigma was not reached)."""
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return float("nan"), float("nan")
    if n < 2:
        return float(np.mean(x)), 0.0
    return float(np.mean(x)), float(stats.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n))


def summarize(runs: list) -> dict:
    """{metric: (mean, half-width of the 95% CI)} over the runs (list of episode_metrics dicts)."""
    return {m: _ci95(np.array([r[m] for r in runs], dtype=float)) for m in METRICS}


def paired_compare(runs_a: list, runs_b: list, metric: str) -> dict:
    """Paired comparison on the same seeds: differences a - b (e.g. ODS - GCS).

    runs_a, runs_b: lists of (seed, metrics dict). Returns the mean difference, its 95% CI
    half-width, and the p-value of the Wilcoxon signed-rank test (1.0 if all differences are 0).
    """
    a, b = dict(runs_a), dict(runs_b)
    seeds = sorted(set(a) & set(b))
    diff = np.array([a[s][metric] - b[s][metric] for s in seeds], dtype=float)
    diff = diff[~np.isnan(diff)]                 # delay: only seeds where both reached sigma
    if len(diff) == 0:
        return {"n": 0, "mean_diff": float("nan"), "ci95": float("nan"), "p_wilcoxon": float("nan")}
    mean, half = _ci95(diff)
    p = 1.0 if np.all(diff == 0) else float(stats.wilcoxon(diff).pvalue)
    return {"n": len(diff), "mean_diff": mean, "ci95": half, "p_wilcoxon": p}