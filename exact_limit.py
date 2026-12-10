"""The exact limit eps -> 0 of the learning dynamic of simulate.py with a constant eps 
in Table 3 in Section 5.4.

usage: python exact_limit.py uniform|loss priority, with priority such as 012
Output: |NE0| and |Y|, then the limit probability of every assignment, written as the
houses of buyers 1, 2, 3 (0: none), such as [312] for the efficient assignment.
"""
import sys
from array import array
from collections import Counter
from itertools import product

import numpy as np
from numba import njit
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components

import market
from market import is_absorbing, moves, payoff, payoff_after, setup, winner


def equilibria():
    """NE0. At a profile in NE0 every bid for a house equals its ask, so it suffices to
    check the asks of the houses with bids, and every ask of the others."""
    result = []
    buyer_actions = [market.ACTIONS[k, :market.N_ACTIONS[k]] for k in range(3, 6)]
    for bids in product(*buyer_actions):
        asks = []
        for i in range(3):
            prices = {bid for house, bid in bids if house == i}
            if not prices:
                asks.append(range(market.COST[i], market.VALUE.max() + 2))
            elif len(prices) == 1 and min(prices) >= market.COST[i]:
                asks.append(prices)
            else:
                break
        else:
            for ask in product(*asks):
                s = np.array([(i, a) for i, a in enumerate(ask)] + list(bids))
                if is_absorbing(s):
                    result.append(s)
    return result


def experiments(s, loss_dependent):
    """The experiments of resistance one at s in NE0, with their weights."""
    for k in range(6):
        for action in market.ACTIONS[k, :market.N_ACTIONS[k]]:
            if (action != s[k]).any() and not (loss_dependent and payoff_after(s, k, action) < payoff(s, k)):
                yield k, action, 1 / (6 * market.N_ACTIONS[k])


def p0_moves(s):
    """The moves of P_0 at s, with their probabilities."""
    options = [(k, moves(s, k)) for k in range(6)]
    options = [(k, m) for k, m in options if m]
    for k, m in options:
        for action in m:
            yield k, action, 1 / (len(options) * len(m))


def transition_matrix(ne0, loss_dependent):
    """The profiles of the graph, NE0 first, the transition matrix P on them, and the total
    weight r(pi) of the experiments of resistance one at every pi in NE0. From pi in NE0, P
    gives the probabilities of these experiments conditional on one of them occurring. From
    every other profile, P gives the probabilities of the moves of P_0."""
    profiles = [s.tobytes() for s in ne0]
    index = {p: n for n, p in enumerate(profiles)}
    rows, cols, probs = array("q"), array("q"), array("d")
    for n, p in enumerate(profiles):  # profiles grows while the loop runs
        s = np.frombuffer(p, np.int64).reshape(6, 2)
        for k, action, prob in experiments(s, loss_dependent) if n < len(ne0) else p0_moves(s):
            t = s.copy()
            t[k] = action
            q = t.tobytes()
            if q not in index:
                index[q] = len(profiles)
                profiles.append(q)
            rows.append(n)
            cols.append(index[q])
            probs.append(prob)
    weights = coo_matrix((probs, (rows, cols)), shape=(len(profiles),) * 2).tocsr()
    r = np.asarray(weights[:len(ne0)].sum(axis=1)).ravel()
    scale = np.ones(len(profiles))
    scale[:len(ne0)] = 1 / r
    return profiles, (diags(scale) @ weights).tocsr(), r


@njit
def gauss_seidel(indptr, indices, data, tol=1e-13):
    """The invariant distribution of the chain whose transitions into state h come from
    the states indices[e] with probabilities data[e], for indptr[h] <= e < indptr[h + 1]."""
    n = len(indptr) - 1
    nu = np.full(n, 1 / n)

    def inflow(h):
        x = 0.0
        for e in range(indptr[h], indptr[h + 1]):
            x += data[e] * nu[indices[e]]
        return x

    error = 1.0
    while error > tol:
        for _ in range(10):
            for h in range(n):
                nu[h] = inflow(h)
            nu /= nu.sum()
        error = np.abs(np.array([inflow(h) for h in range(n)]) - nu).sum()
    return nu


if __name__ == "__main__":
    rule, priority = sys.argv[1:]
    setup(1, priority)
    ne0 = equilibria()
    profiles, P, r = transition_matrix(ne0, rule == "loss")
    _, component = connected_components(P, connection="strong")
    source, target = P.nonzero()
    closed = set(component) - set(component[source[component[source] != component[target]]])
    Y = [n for n in range(len(ne0)) if component[n] in closed]
    print(f"{rule} {priority}: |NE0| = {len(ne0)}, closed classes = {len(closed)}, |Y| = {len(Y)}")
    if len(closed) == 1:
        states = np.flatnonzero(component == component[Y[0]])  # Y first
        incoming = P[states][:, states].T.tocsr()
        nu = gauss_seidel(incoming.indptr, incoming.indices, incoming.data)
        mu = nu[:len(Y)] / r[Y]
        limit = Counter()
        for n, x in zip(Y, mu / mu.sum()):
            house = ["0"] * 3
            for i in range(3):
                if (j := winner(ne0[n], i)) >= 0:
                    house[j] = str(i + 1)
            limit["[" + "".join(house) + "]"] += x
        for assignment in sorted(limit):
            print(f"{limit[assignment]:.10e} {assignment}")
