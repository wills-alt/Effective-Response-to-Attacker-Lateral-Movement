"""alerts.py - IDS model of the environment (Observation model).

beta = 1: the node compromised during the period raises an alert.
Spurious alerts: every other candidate of S_b, except the target and the isolated node,
raises an alert independently with probability q, whatever its true status.
"""
import numpy as np


def generate_alerts(S_b: list, target, d, newly_compromised, q: float,
                    rng: np.random.Generator) -> set:
    """Alerts raised during one period, restricted to the candidate set S_b.

    S_b               : defender's candidate set at this period (sorted list)
    target            : sigma, never raises a spurious alert
    d                 : node isolated by the defender (removed, cannot alert)
    newly_compromised : node compromised during the period, or None if the attack was blocked
    q                 : probability of a spurious alert on each other candidate
    """
    alerts = set()
    if newly_compromised is not None:
        alerts.add(newly_compromised)                 # real alert (beta = 1)
    for v in S_b:                                     # sorted -> reproducible draws
        if v in (target, d, newly_compromised):
            continue
        if rng.random() < q:
            alerts.add(v)                             # spurious alert
    return alerts