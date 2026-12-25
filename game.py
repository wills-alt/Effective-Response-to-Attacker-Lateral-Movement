"""game.py - stage game of the centrality game.

sigma_centrality, frontiers, closed-form equilibrium, payoff matrices, LP solver.
"""
import networkx as nx
import numpy as np
from scipy.optimize import linprog


def sigma_centrality(G: nx.DiGraph, target, n_initial: int) -> dict:
    """Target-relative centrality C^sigma on the current directed graph G.

    C^sigma_u = length of the shortest directed path u -> ... -> sigma (0 for the target),
                n_initial if no such path exists (node cut off from the target).

    Smaller values = more critical nodes. One BFS from the target on the reversed graph
    (edges followed backwards): O(|V| + |E|).
    """
    if target not in G:
        raise ValueError("The target must remain in the graph (it is never isolated).")
    R = G.reverse(copy=False) if G.is_directed() else G
    dist = nx.single_source_shortest_path_length(R, target)
    return {u: dist.get(u, n_initial) for u in G.nodes}


def attacker_frontier(G: nx.Graph, compromised: set, C: dict, n_initial: int) -> list:
    """S_z: uncompromised neighbours of ALL compromised nodes that can still reach the target.

    - Built from every foothold, so the attacker can continue after a dead end.
    - Nodes with C^sigma = n_initial (cut off at the start of the stage) are excluded;
      an empty frontier means she can no longer advance (stopping rule).
    - The target is included as soon as it is adjacent to a compromised node (C = 0).
    Returned sorted for reproducibility.
    """
    frontier = set()
    for u in compromised:
        if u in G:                                   # an isolated foothold has no edges left anyway
            for v in G.neighbors(u):
                if v not in compromised and C[v] < n_initial:
                    frontier.add(v)
    return sorted(frontier)


def defender_frontier(G: nx.DiGraph, states: list, C: dict, n_initial: int, target) -> list:
    """S_b = union of the attacker's frontiers S_z over the states z in supp(b), minus the target.

    states: list of compromised sets V_z (frozensets) with positive belief (or possible states).
    The target is never a candidate: it cannot be isolated (availability requirement), and an
    attacker who can reach it does so.
    With full knowledge (a single state), S_b equals the attacker's frontier S_z minus sigma.
    """
    S_b = set()
    for V_z in states:
        S_b.update(attacker_frontier(G, V_z, C, n_initial))
    S_b.discard(target)
    return sorted(S_b)


def closed_form_equilibrium(C_S: dict, T: float, a_c: float, eps: float = 1e-12) -> dict:
    """Closed-form equilibrium of the stage game on the candidate set S (Props. 3-5).

    C_S: {node: C^sigma} for the candidate nodes.  Returns a dict with
      theta1, theta2, s (game value without the -r_c shift), pi1 {node: prob}, pi2 {node: prob}.
    Defender: prefix scan over increasing C^sigma (O(k log k)); SL1 = {C <= theta1}.
    Attacker: SL2 = {C <= theta2} is her set of best responses (phi2 = s); SL1 is a subset of SL2,
      and they differ only in the knife-edge case a_c + c - T = s (Prop. 3, item 2).
      Her equilibrium strategy must (a) stay within SL2, (b) make the defender indifferent on SL1,
      i.e. pi2(v)(C_v + T) = kappa on SL1, and (c) give him no strict incentive outside SL1.
      She plays on the whole SL2: pi2(v) = kappa / (C_v + T) on SL2, 0 elsewhere, so that
      pi2(v)(C_v + T) = kappa on SL2 and (a)-(c) hold.
    """
    if not C_S:
        raise ValueError("Empty candidate set.")
    values = sorted(set(C_S.values()))
    A = B = 0.0
    theta1 = s = None
    for i, c in enumerate(values):
        group = [v for v in C_S if C_S[v] == c]          # nodes sharing this value enter together
        A += len(group) / (c + T)
        B += len(group) * (a_c - T + c) / (c + T)
        s_m = (1 + B) / A
        ok_in = s_m - a_c + T - c >= -eps                    # pi1 >= 0 for the last included value
        ok_out = i + 1 == len(values) or a_c + values[i + 1] - T >= s_m - eps  # next not worth attacking
        if ok_in and ok_out:
            theta1, s = c, s_m
            break
    SL1 = [v for v in C_S if C_S[v] <= theta1]
    pi1 = {v: (s - a_c + T - C_S[v]) / (C_S[v] + T) if v in SL1 else 0.0 for v in C_S}
    # Attacker's best responses (Prop. 3): theta2 = theta1, unless the next value c' makes her
    # indifferent (a_c + c' - T = s), in which case theta2 = c'. No value lies strictly between.
    nxt = [c for c in values if c > theta1]
    theta2 = nxt[0] if nxt and abs(a_c + nxt[0] - T - s) <= eps else theta1
    SL2 = [v for v in C_S if C_S[v] <= theta2]
    kappa = 1.0 / sum(1.0 / (C_S[v] + T) for v in SL2)
    pi2 = {v: kappa / (C_S[v] + T) if v in SL2 else 0.0 for v in C_S}
    return {"theta1": theta1, "theta2": theta2, "s": s, "pi1": pi1, "pi2": pi2}



def attacker_response(S_z: list, C: dict, T: float, target, pi1: dict, tol: float = 1e-9) -> dict:
    """Attacker's strategy in state z against a defender's strategy pi1.

    She minimizes phi_2(v | pi1) = a_c + C_v - T + pi1(v)(C_v + T) over her own frontier S_z
    (a_c - T is common to all v and dropped), and weights her minimizers by 1/(C_v + T).
    Against pi1 = pi1*(S_b), her minimizers are SL_2(S_b) & S_z (if not empty), so this is pi_2*
    restricted to the nodes she can reach and renormalized. The target is played for sure.
    """
    if target in S_z:
        return {target: 1.0}
    phi2 = {v: C[v] + pi1.get(v, 0.0) * (C[v] + T) for v in S_z}
    best = min(phi2.values())
    BR = [v for v in S_z if phi2[v] - best <= tol]
    w = {v: 1.0 / (C[v] + T) for v in BR}
    total = sum(w.values())
    return {v: x / total for v, x in w.items()}


def payoff_matrix_ours(S: list, C: dict, T: float, a_c: float, r_c: float) -> np.ndarray:
    """Defender's payoff (Table 1). Rows: node isolated v; columns: node attacked w (both in S)."""
    n = len(S)
    M = np.empty((n, n))
    for i, v in enumerate(S):
        for j, w in enumerate(S):
            M[i, j] = -r_c + a_c + (2 * C[w] if v == w else C[w] - T)
    return M


def closed_form_equilibrium_c(C_S: dict, T: float, a_c: float, eps: float = 1e-12) -> dict:
    """Closed-form equilibrium of the variant with a constant blocking value (C instead of 2C):
    defender's payoff -r_c + a_c + C_w if the attacker targets the isolated node, -r_c + a_c + C_w - T
    otherwise. Attacker's indifference on SL_1 (k nodes): a_c + C_v - T + pi_1(v) T = s, so
      pi_1(v) = (s - a_c + T - C_v) / T,   s = a_c - T + (T + sum_{SL_1} C_v) / k.
    SL_1 is the smallest prefix (in increasing C) such that the next value c' satisfies
    a_c + c' - T >= s; SL_2 adds the knife-edge values a_c + c' - T = s; pi_2 is uniform on SL_2."""
    values = sorted(set(C_S.values()))
    for i, c in enumerate(values):
        S1 = [v for v in C_S if C_S[v] <= c]
        s = a_c - T + (T + sum(C_S[v] for v in S1)) / len(S1)
        nxt = values[i + 1] if i + 1 < len(values) else None
        if s - a_c + T - c >= -eps and (nxt is None or a_c + nxt - T >= s - eps):
            break
    pi1 = {v: (max(0.0, (s - a_c + T - C_S[v]) / T) if C_S[v] <= c else 0.0) for v in C_S}
    tot = sum(pi1.values()); pi1 = {v: p / tot for v, p in pi1.items()}
    SL2 = [v for v in C_S if C_S[v] <= c or abs(a_c + C_S[v] - T - s) <= eps]
    pi2 = {v: (1.0 / len(SL2) if v in SL2 else 0.0) for v in C_S}
    return {"theta1": c, "s": s, "pi1": pi1, "pi2": pi2}


def payoff_matrix_c(S: list, C: dict, T: float, a_c: float, r_c: float) -> np.ndarray:
    """Defender's payoff of the C variant: -r_c + a_c + C_w if v == w, -r_c + a_c + C_w - T otherwise."""
    n = len(S)
    M = np.empty((n, n))
    for i, v in enumerate(S):
        for j, w in enumerate(S):
            M[i, j] = -r_c + a_c + C[w] - (0.0 if v == w else T)
    return M


def payoff_matrix_nou(S: list, C: dict, T: float, n_initial: int) -> np.ndarray:
    """Defender's payoff of Noureddine et al. [18], Eq. (11), one column per attacked node w:
    sp(w) if v == w (0 if w is cut off), sp(w) - T otherwise. No costs."""
    n = len(S)
    M = np.empty((n, n))
    for i, v in enumerate(S):
        for j, w in enumerate(S):
            if v == w:
                M[i, j] = 0.0 if C[w] >= n_initial else C[w]
            else:
                M[i, j] = C[w] - T
    return M


def solve_lp(M: np.ndarray) -> dict:
    """Exact equilibrium of the zero-sum matrix game M (row player maximizes).
    Returns value, pi1 (rows), pi2 (columns) as arrays."""
    n, m = M.shape
    # Defender: max u  s.t.  p^T M[:, j] >= u  for all j,  sum p = 1, p >= 0
    res1 = linprog(np.r_[np.zeros(n), -1.0],
                   A_ub=np.hstack([-M.T, np.ones((m, 1))]), b_ub=np.zeros(m),
                   A_eq=np.r_[np.ones(n), 0.0][None, :], b_eq=[1.0],
                   bounds=[(0, None)] * n + [(None, None)], method="highs")
    # Attacker: min u  s.t.  M[i, :] q <= u  for all i,  sum q = 1, q >= 0
    res2 = linprog(np.r_[np.zeros(m), 1.0],
                   A_ub=np.hstack([M, -np.ones((n, 1))]), b_ub=np.zeros(n),
                   A_eq=np.r_[np.ones(m), 0.0][None, :], b_eq=[1.0],
                   bounds=[(0, None)] * m + [(None, None)], method="highs")
    if not (res1.success and res2.success):
        raise RuntimeError("LP failed: " + res1.message + " / " + res2.message)
    return {"value": -res1.fun, "pi1": res1.x[:n], "pi2": res2.x[:m]}