"""belief.py - defender's belief over network states (Belief update).

A belief is a dict {frozenset(V_z): probability}: each state z is represented by its set V_z of
compromised nodes, and only states of positive probability are stored.

Functions
  init_belief          b_0: uniform over the sets reachable in at most m0 moves from the entry point
  attacker_strategies  pi_2(. | z) for every state z (response to pi1*(S_b) on S_z)
  mean_attacker_strategy  pi2_bar(v) = sum_z b(z) pi_2(v | z)  (reporting / defender's coefficient)
  update_belief        exact Bayes update from (blocked?, alerts F)
  update_possible      possibility set: states consistent with the observations (no probabilities),
                       candidate set of the heuristic defenders (they hold no belief)
"""
import networkx as nx
from game import attacker_frontier, attacker_response


def init_belief(G: nx.DiGraph, entry, target, C: dict, n_initial: int, m0: int) -> dict:
    """Initial belief b_0: uniform over every compromised set the attacker could have reached
    in at most m0 moves from the entry point (detection-response gap).

    A move adds one successor of the current compromised set that can still reach the target
    (same rule as the attacker's frontier). Sets containing the target are excluded, since the
    game would already be over. m0 = 0 gives b_0 = {entry} with probability 1.
    """
    level = {frozenset([entry])}          # sets reached after k moves (k = 0: the entry point)
    states = set(level)                   # all sets reached after 0..m0 moves
    for _ in range(m0):
        nxt = set()
        for V in level:
            for u in V:
                for v in G.successors(u):                     # directed edges u -> v
                    if v not in V and v != target and C[v] < n_initial:
                        nxt.add(V | {v})                      # one more compromised node
        states |= nxt
        level = nxt
    p = 1.0 / len(states)
    return {V: p for V in states}         # uniform over all possible sets


def attacker_strategies(G: nx.DiGraph, belief: dict, C: dict, n_initial: int,
                        T: float, target, pi1: dict) -> dict:
    """pi_2(. | z) for every state z of the belief: {V_z: {node: probability}}.

    In state z, the attacker responds to the defender's strategy pi1 (pi1*(S_b) at equilibrium)
    on her own frontier S_z (game.attacker_response), as in the simulation.
    A state whose frontier is empty (she cannot advance from it) gets {} ('stuck' state).
    """
    strategies = {}
    for V_z in belief:
        S_z = attacker_frontier(G, V_z, C, n_initial)
        strategies[V_z] = attacker_response(S_z, C, T, target, pi1) if S_z else {}
    return strategies


def mean_attacker_strategy(belief: dict, strategies: dict) -> dict:
    """pi2_bar(v) = sum_z b(z) pi_2(v | z): the attacker's strategy as it enters the defender's
    problem (coefficient phi_1). Stuck states contribute nothing."""
    pi2_bar = {}
    for V_z, b in belief.items():
        for v, p in strategies[V_z].items():
            pi2_bar[v] = pi2_bar.get(v, 0.0) + b * p
    return pi2_bar


MAX_STATES = 50_000          # safety limit: above it the run is stopped (BeliefOverflow), never truncated


class BeliefOverflow(Exception):
    """The exact belief (or possibility set) exceeds MAX_STATES states."""


def update_belief(belief: dict, strategies: dict, d, blocked: bool, F: set, q: float) -> dict:
    """Exact Bayes update of the belief over states.

    belief     : {V_z: b_t(z)}
    strategies : {V_z: pi_2(. | z)}, computed at the beginning of the period
    d          : node isolated by the defender
    blocked    : True if the attacker's attempt on d was observed
    F          : candidate nodes that raised an alert during the period
    q          : probability of a spurious alert on each candidate
    """
    numerator = {}                       # unnormalized b_{t+1}

    if blocked:
        # b_{t+1}(z) = b_t(z) pi_2(d|z) / sum_z' b_t(z') pi_2(d|z')      (state unchanged)
        for V_z, b in belief.items():
            p_d = strategies[V_z].get(d, 0.0)                         # pi_2(d | z)
            if p_d > 0:
                numerator[V_z] = numerator.get(V_z, 0.0) + b * p_d

    elif not F:
        # Not blocked and no alert: since beta = 1, she made no move, so she is stuck:
        # b_{t+1}(z') = b_t(z') 1{S_z' empty} / sum_z b_t(z) 1{S_z empty}
        for V_z, b in belief.items():
            if not strategies[V_z]:                                   # S_z empty
                numerator[V_z] = numerator.get(V_z, 0.0) + b

    else:
        # Not blocked, F non-empty:
        # b_{t+1}(z') = [ sum_z sum_{a2 in F} 1{z' = z (+) a2} b_t(z) pi_2(a2|z)  +  q b_t(z') 1{S_z' empty} ]
        #               / sum_z b_t(z) [ sum_{a2 in F} pi_2(a2|z) + q 1{S_z empty} ]
        # Computed by going through every pair (z, a2) once and adding its weight to the state
        # z (+) a2 it leads to: this is the indicator, and '+=' sums the pairs leading to the same z'.
        for V_z, b in belief.items():
            strat = strategies[V_z]                                   # pi_2(. | z)
            if not strat:
                # stuck state: no move, the f alerts are all spurious -> weight q b_t(z)
                numerator[V_z] = numerator.get(V_z, 0.0) + b * q
                continue
            for w in F:                                               # she compromised w in F
                p_w = strat.get(w, 0.0)                               # pi_2(w | z)
                if p_w > 0:
                    V_new = V_z | {w}                                 # z (+) w
                    numerator[V_new] = numerator.get(V_new, 0.0) + b * p_w
            if len(numerator) > MAX_STATES:
                raise BeliefOverflow(f"belief above {MAX_STATES} states")

    denominator = sum(numerator.values())
    if denominator <= 0:
        raise RuntimeError("Observation impossible under the current belief "
                           "(the true state is not in the support).")
    return {V: x / denominator for V, x in numerator.items() if x > 0}


def update_possible(G: nx.DiGraph, possible: set, C: dict, n_initial: int, target,
                    d, blocked: bool, F: set, q: float) -> set:
    """States consistent with the observations, whatever the attacker's strategy.

    possible : set of compromised sets V_z (frozensets) that are possible at the start of the period
    C        : centralities at the start of the period (graph before the isolation of d)
    A state z with the target in S_z is excluded once the game continues (she would have taken it).
      blocked        : she attacked d             -> {z : d in S_z}
      not blocked, F : she compromised w in F     -> {z (+) w : w in F, w in S_z}
                       or she was stuck and every alert is spurious (needs q > 0) -> {z : S_z empty}
      not blocked, no alert: she was stuck        -> {z : S_z empty}
    """
    new = set()
    for V_z in possible:
        S_z = attacker_frontier(G, V_z, C, n_initial)
        if target in S_z:
            continue                                   # she would have reached the target
        if blocked:
            if d in S_z:
                new.add(V_z)
        elif not S_z:                                  # stuck state
            if not F or q > 0:
                new.add(V_z)
        else:
            for w in F:
                if w in S_z:
                    new.add(V_z | {w})
            if len(new) > MAX_STATES:
                raise BeliefOverflow(f"possibility set above {MAX_STATES} states")
    if not new:
        raise RuntimeError("Observation impossible: the true state is not in the possibility set.")
    return new