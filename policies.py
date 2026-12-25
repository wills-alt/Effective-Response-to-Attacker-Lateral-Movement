"""policies.py - one decision per period for each player.

Every policy returns a probability distribution {node: probability} over its candidates;
episode.py samples the actual move with sample().

Attacker (her own frontier S_z, true state; the target is played with probability 1 if in S_z)
  equilibrium_attacker    pi_2*(. | z): best response to pi1*(S_b) at equilibrium, restricted to S_z
  best_response_attacker  adaptive: best response to the defender's actual strategy pi_1
  Both minimize phi_2(v) = a_c + C_v - T + pi_1(v)(C_v + T) on S_z, weights 1/(C_v+T) on ties
  (game.attacker_response).

Defender (common signature: policy(S_b, C, ctx) -> {node: probability}; the target is never in S_b)
  ODS      closed-form equilibrium pi_1* on S_b (Props. 3-5)
  ODS-LP   same stage game solved by linear programming (validation, timing)
  ODS-C    variant with C instead of 2C (constant blocking value T), closed form, complete information
  NOU      Noureddine et al. [18]: complete information (true S_z), Eq. (11), solved by LP
  GCS      Greedy Closest: smallest sigma-centrality
  DDS      Degree-based: largest out-degree (targeted immunization)
  MTDS     Mean Threshold: centrality closest to the mean centrality of the candidates
  RDS      Random: uniform over the candidates
  Fixed baselines (GCS, DDS, MTDS): one node of the rule's set, deterministic tie-break
  (first node in sorted order), so the adaptive attacker knows the isolated node.
  Randomized baselines (GCS-R, DDS-R, MTDS-R): uniform over the same rule's set.

ctx: T, a_c, r_c, n_initial, G (current graph), target, compromised (true compromised set,
used only by NOU, which assumes complete information).
"""
import numpy as np
from game import (attacker_frontier, attacker_response, closed_form_equilibrium, closed_form_equilibrium_c,
                  payoff_matrix_ours,
                  payoff_matrix_nou, solve_lp)

TOL = 1e-12


def sample(dist: dict, rng: np.random.Generator):
    """Draw one node from {node: probability}; keys sorted for reproducibility, tiny negative
    LP/rounding values clipped, probabilities renormalized."""
    nodes = sorted(dist)
    p = np.clip(np.array([dist[v] for v in nodes], dtype=float), 0.0, None)
    return nodes[rng.choice(len(nodes), p=p / p.sum())]


def _uniform(nodes: list) -> dict:
    return {v: 1.0 / len(nodes) for v in nodes}


def _best_set(nodes: list, score: dict, largest: bool) -> list:
    """Nodes with the smallest (or largest) score (the rule's set), sorted."""
    best = max(score[v] for v in nodes) if largest else min(score[v] for v in nodes)
    return sorted(v for v in nodes if abs(score[v] - best) <= TOL)


# ----------------------------------------------------------------------------- attacker
# Both attackers apply attacker_response on her true frontier S_z; they differ only
# in the defender's strategy they respond to.
def equilibrium_attacker(S_z: list, C: dict, params: dict, target, pi1: dict, pi1_eq: dict) -> dict:
    """Equilibrium attacker: responds to pi1*(S_b) at equilibrium (S_b of the equilibrium belief),
    whatever the defender actually plays (she does not adapt)."""
    return attacker_response(S_z, C, params["T"], target, pi1_eq)


def best_response_attacker(S_z: list, C: dict, params: dict, target, pi1: dict, pi1_eq: dict) -> dict:
    """Adaptive attacker: responds to the defender's actual strategy pi1 (known, not its realization)."""
    return attacker_response(S_z, C, params["T"], target, pi1)


def nou_attacker(S_z: list, C: dict, params: dict, target, pi1: dict, pi1_eq: dict) -> dict:
    """Equilibrium attacker of the game of Noureddine et al. [18] (Eq. 11), complete information:
    pi_2 of the LP on her frontier S_z (minus the target); the target is played if reachable.
    Used when NOU defends, so that NOU is evaluated at the equilibrium of its own game."""
    if target in S_z:
        return {target: 1.0}
    M = payoff_matrix_nou(S_z, C, params["T"], params["n_initial"])
    pi2 = solve_lp(M)["pi2"]
    return {v: float(x) for v, x in zip(S_z, pi2) if x > 1e-12}


def ods_c_attacker(S_z: list, C: dict, params: dict, target, pi1: dict, pi1_eq: dict) -> dict:
    """Equilibrium attacker of the C variant (constant blocking value), complete information:
    uniform on SL_2 of the variant on her frontier S_z; the target is played if reachable."""
    if target in S_z:
        return {target: 1.0}
    eq = closed_form_equilibrium_c({v: C[v] for v in S_z}, params["T"], params["a_c"])
    return {v: x for v, x in eq["pi2"].items() if x > 0}


ATTACKERS = {"equilibrium": equilibrium_attacker, "best_response": best_response_attacker}


# ----------------------------------------------------------------------------- defender
def ods_policy(S_b: list, C: dict, ctx: dict) -> dict:
    """ODS: closed-form equilibrium pi_1* on S_b."""
    return closed_form_equilibrium({v: C[v] for v in S_b}, ctx["T"], ctx["a_c"])["pi1"]


def ods_c_policy(S_b: list, C: dict, ctx: dict) -> dict:
    """ODS-C: closed-form equilibrium of the C variant (blocking value T instead of C + T)."""
    return closed_form_equilibrium_c({v: C[v] for v in S_b}, ctx["T"], ctx["a_c"])["pi1"]


def ods_lp_policy(S_b: list, C: dict, ctx: dict) -> dict:
    """Same stage game as ODS (Table 1), solved numerically by linear programming."""
    M = payoff_matrix_ours(S_b, C, ctx["T"], ctx["a_c"], ctx["r_c"])
    return dict(zip(S_b, map(float, solve_lp(M)["pi1"])))


def nou_policy(S_b: list, C: dict, ctx: dict) -> dict:
    """Noureddine et al. [18]: complete information. Candidates = attacker's true frontier S_z
    (S_b is not used), minus the target. Payoff of their Eq. (11), solved by LP."""
    S_z = [v for v in attacker_frontier(ctx["G"], ctx["compromised"], C, ctx["n_initial"])
           if v != ctx["target"]]
    M = payoff_matrix_nou(S_z, C, ctx["T"], ctx["n_initial"])
    return dict(zip(S_z, map(float, solve_lp(M)["pi1"])))


# rule's sets of the heuristic baselines
def gcs_set(S_b, C, ctx):
    """Candidates closest to the target (smallest C^sigma)."""
    return _best_set(S_b, C, largest=False)


def dds_set(S_b, C, ctx):
    """Candidates with the largest out-degree in the current graph."""
    G = ctx["G"]
    return _best_set(S_b, {v: G.out_degree(v) for v in S_b}, largest=True)


def mtds_set(S_b, C, ctx):
    """Candidates whose C^sigma is closest to the mean C^sigma of S_b (proxy for theta_1)."""
    mean = sum(C[v] for v in S_b) / len(S_b)
    return _best_set(S_b, {v: abs(C[v] - mean) for v in S_b}, largest=False)


def fixed(rule):
    """Fixed baseline: first node of the rule's set (deterministic tie-break)."""
    return lambda S_b, C, ctx: {rule(S_b, C, ctx)[0]: 1.0}


def randomized(rule):
    """Randomized baseline: uniform over the rule's set."""
    return lambda S_b, C, ctx: _uniform(rule(S_b, C, ctx))


def rds_policy(S_b: list, C: dict, ctx: dict) -> dict:
    """Random: uniform over all candidates."""
    return _uniform(S_b)


DEFENDERS = {"ODS": ods_policy, "ODS-LP": ods_lp_policy, "ODS-C": ods_c_policy, "NOU": nou_policy,
             "GCS": fixed(gcs_set), "DDS": fixed(dds_set), "MTDS": fixed(mtds_set),
             "GCS-R": randomized(gcs_set), "DDS-R": randomized(dds_set),
             "MTDS-R": randomized(mtds_set), "RDS": rds_policy}

# defenders that hold a belief (Bayes update with pi_2*); the others use the possibility set
BELIEF_DEFENDERS = {"ODS", "ODS-LP"}