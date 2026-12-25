"""episode.py - simulation of one intrusion.

play_stage   one period: centralities, frontiers, moves, isolation, alerts, information update
run_episode  periods until the target is reached, the attacker cannot advance, or max_stages

Information kept during an episode (dict info):
  info["belief"]    equilibrium belief b (Bayes update with the equilibrium attacker's strategies).
                    It defines S_b at equilibrium: ODS isolates from it, and the equilibrium attacker
                    responds to pi1*(S_b). Kept when the defender is ODS/ODS-LP or the attacker is
                    the equilibrium one.
  info["possible"]  possibility set (states consistent with the observations, no probabilities):
                    candidate set of the heuristic defenders.
  info["full"]      True with full knowledge: both use the true frontier S_z (minus the target).
"""
import time
import numpy as np
import networkx as nx

from game import sigma_centrality, attacker_frontier, defender_frontier, closed_form_equilibrium
from alerts import generate_alerts
from belief import init_belief, attacker_strategies, update_belief, update_possible, BeliefOverflow
from policies import DEFENDERS, BELIEF_DEFENDERS, ATTACKERS, sample, nou_attacker, ods_c_attacker


def _dist_to_target(C: dict, G: nx.DiGraph, compromised: set, n_initial: int) -> int:
    """Attacker's distance to the target: smallest C^sigma over her active footholds
    (n_initial if every foothold has been isolated or cut off)."""
    return min((C[u] for u in compromised if u in G), default=n_initial)


def _frontier_of(G, states, C, n0, target) -> list:
    """S_b for a collection of states (belief support or possibility set)."""
    return defender_frontier(G, sorted(states, key=lambda V: sorted(V)), C, n0, target)


def play_stage(G: nx.DiGraph, target, compromised: set, info: dict, defender_name: str,
               attacker, params: dict, rng: np.random.Generator, check: bool = False) -> dict:
    """One period. Modifies G (isolation), compromised (new compromise) and info in place.

    Order: (1) C^sigma on the graph at the beginning of the period; (2) attacker's frontier S_z,
    S_b at equilibrium and pi1*(S_b); defender's candidates; (3) defender's distribution pi_1,
    then attacker's distribution (equilibrium: response to pi1*(S_b); adaptive: response to pi_1);
    both moves sampled; (4) resolution; (5) alerts; (6) information update (graph before the
    isolation); (7) isolation of d.
    """
    T, a_c, n0, q = params["T"], params["a_c"], params["n_initial"], params["q"]
    defender = DEFENDERS[defender_name]

    # (1)-(2) graph at the beginning of the period
    C = sigma_centrality(G, target, n0)
    S_z = attacker_frontier(G, compromised, C, n0)
    if info["full"]:
        S_b_eq = S_b = [v for v in S_z if v != target]
    else:
        S_b_eq = _frontier_of(G, info["belief"], C, n0, target) if "belief" in info else []
        S_b = S_b_eq if defender_name in BELIEF_DEFENDERS else _frontier_of(G, info["possible"], C, n0, target)
    pi1_eq = closed_form_equilibrium({v: C[v] for v in S_b_eq}, T, a_c)["pi1"] if S_b_eq else {}
    if "belief" in info:
        strategies = attacker_strategies(G, info["belief"], C, n0, T, target, pi1_eq)
    dist = _dist_to_target(C, G, compromised, n0)

    # (3) moves
    ctx = {"T": T, "a_c": a_c, "r_c": params["r_c"], "n_initial": n0, "G": G,
           "target": target, "compromised": compromised}
    t0 = time.perf_counter()
    pi1 = defender(S_b, C, ctx) if S_b else {}                   # no candidate: no isolation
    decision_time = time.perf_counter() - t0
    d = sample(pi1, rng) if pi1 else None
    w = sample(attacker(S_z, C, params, target, pi1, pi1_eq), rng)

    # (4) resolution
    blocked = (w == d)
    newly = None if blocked else w
    d_in_frontier = d is not None and d in S_z            # she could have attacked d
    if newly is not None:
        compromised.add(newly)
    target_reached = (newly == target)
    # defender's stage payoff (Table 1): -r_c + a_c + 2 C_w if blocked, -r_c + a_c + C_w - T otherwise
    r_c = params["r_c"]
    payoff = -r_c + a_c + (2 * C[w] if blocked else C[w] - T)

    # (5) alerts on the defender's candidates; (6) information update (graph before the isolation)
    F = generate_alerts(S_b, target, d, newly, q, rng)
    if not target_reached and not info["full"]:
        if "belief" in info:
            info["belief"] = update_belief(info["belief"], strategies, d, blocked, F, q)
        if "possible" in info:
            info["possible"] = update_possible(G, info["possible"], C, n0, target, d, blocked, F, q)
        if check:
            for key in ("belief", "possible"):
                if key in info:
                    assert frozenset(compromised) in info[key], f"true state left the {key} support"

    # (7) isolation: all services of d are cut (d is never the target)
    if d is not None:
        G.remove_node(d)

    own = "belief" if defender_name in BELIEF_DEFENDERS else "possible"
    return {"d": d, "w": w, "blocked": blocked, "newly": newly, "dist": dist,
            "S_z": len(S_z), "S_b": len(S_b),
            "support": 1 if info["full"] else len(info[own]),
            "alerts": len(F), "decision_time": decision_time,
            "d_in_frontier": d_in_frontier, "target_reached": target_reached, "payoff": payoff,
            "infected": len(compromised)}


def run_episode(G0: nx.DiGraph, entry, target, defender_name: str, params: dict, seed: int,
                attacker_name: str = "equilibrium", full_knowledge: bool = False,
                max_stages: int = None, check: bool = False) -> dict:
    """Simulate one intrusion.

    params: T, a_c, r_c, q (spurious-alert probability), m0 (initial uncertainty).
    attacker_name: "equilibrium" (equilibrium attacker of the defender's game: ours, or that of [18]
    when the defender is NOU) or "best_response"
    (adaptive, responds to the defender's actual pi_1).
    full_knowledge: the defender knows the compromised set (required for NOU).
    The true initial compromised set is drawn from b_0. Stops when the target is reached, when the
    attacker cannot advance (empty frontier), or after max_stages periods (default: |V|).
    """
    if defender_name in ("NOU", "ODS-C") and not full_knowledge:
        raise ValueError(f"{defender_name} is defined under complete information: use full_knowledge=True.")

    rng = np.random.default_rng(seed)
    G = G0.copy()
    n0 = G0.number_of_nodes()
    params = dict(params, n_initial=n0)
    max_stages = max_stages or n0
    attacker = ATTACKERS[attacker_name]
    if defender_name == "NOU" and attacker_name == "equilibrium":
        attacker = nou_attacker              # NOU is evaluated at the equilibrium of its own game
    if defender_name == "ODS-C" and attacker_name == "equilibrium":
        attacker = ods_c_attacker            # so is the C variant

    C0 = sigma_centrality(G, target, n0)
    b0 = init_belief(G, entry, target, C0, n0, params["m0"])
    states0 = sorted(b0, key=lambda V: sorted(V))                # reproducible draw of the true state
    compromised = set(states0[rng.choice(len(states0), p=[b0[V] for V in states0])])
    initial_compromised = sorted(compromised)
    initial_dist = _dist_to_target(C0, G, compromised, n0)

    info = {"full": full_knowledge}
    if not full_knowledge:
        if defender_name in BELIEF_DEFENDERS or attacker_name == "equilibrium":
            info["belief"] = b0
        if defender_name not in BELIEF_DEFENDERS:
            info["possible"] = set(b0)

    log, outcome = [], "max_stages"
    for t in range(max_stages):
        C = sigma_centrality(G, target, n0)
        if not attacker_frontier(G, compromised, C, n0):
            outcome = "contained"                                # attacker can no longer advance
            break
        try:
            rec = play_stage(G, target, compromised, info, defender_name, attacker, params, rng, check)
        except BeliefOverflow:
            outcome = "belief_overflow"                          # run stopped, excluded from the analysis
            break
        rec["t"] = t
        log.append(rec)
        if rec["target_reached"]:
            outcome = "target_reached"
            break

    C = sigma_centrality(G, target, n0)
    final_dist = 0 if outcome == "target_reached" else _dist_to_target(C, G, compromised, n0)
    isolated = [r["d"] for r in log if r["d"] is not None]
    return {"defender": defender_name, "attacker": attacker_name, "full_knowledge": full_knowledge,
            "seed": seed, "outcome": outcome, "stages": len(log),
            "initial_dist": initial_dist,
            "final_dist": final_dist,                            # minimum distance from the target
            "infected": len(compromised),                        # extent of infection
            "initial_compromised": initial_compromised,
            "isolated": isolated,
            "unnecessary": sum(not r["d_in_frontier"] for r in log if r["d"] is not None),
            "final_graph": G, "log": log}