"""Simulations of Table 2 in Section 5.4: the learning dynamic under loss-dependent
experimentation, with the data multiplied by 4 and the priority order 012.

Each period one of the six traders is drawn with equal probability. With probability eps
she draws an action with equal probability and adopts it with probability eps^L, where
L = max(0, U_k(pi) - U_k(pi')) is her loss. Otherwise she draws a move of P_0 with equal
probability, and keeps her action if she has none.

usage: python simulate.py decreasing beta window seed [seed ...]
    eps_t = exp(-beta t). One run for every seed, which starts at a profile drawn with
    equal probability and stops when the profile has not changed for `window` periods.
    One line per run: eps_t at the last change, whether the final profile is absorbing
    for P_0, and the winner (-1: unsold) and ask of houses 0, 1, 2.
usage: python simulate.py constant eps periods seed [seed ...]
    One run of `periods` periods for every seed. One line per outcome: the number of
    periods spent at it in all runs, and the winner and ask of houses 0, 1, 2 (-1 0: unsold).
"""
import sys
from collections import Counter

import numpy as np
from numba import njit, types
from numba.typed import Dict

from market import is_absorbing, moves, outcome, payoff, payoff_after, random_action, setup

OUTCOME = types.UniTuple(types.int64, 6)


@njit
def period(s, eps):
    """One period of the dynamic at profile s, which it changes in place. Returns whether
    the profile changed."""
    k = np.random.randint(6)
    before = s[k].copy()
    if np.random.random() < eps:
        action = random_action(k)
        loss = payoff(s, k) - payoff_after(s, k, action)
        if loss <= 0 or np.random.random() < eps ** loss:
            s[k] = action
    else:
        options = moves(s, k)
        if len(options) > 0:
            s[k] = options[np.random.randint(len(options))]
    return (s[k] != before).any()


@njit
def seed(n):
    np.random.seed(n)


@njit
def random_profile():
    s = np.empty((6, 2), np.int64)
    for k in range(6):
        s[k] = random_action(k)
    return s


@njit
def decreasing_run(beta, window):
    """A run with eps_t = exp(-beta t). Returns the final profile and eps_t at its last change."""
    s = random_profile()
    t = last = 0
    while t - last < window:
        if period(s, np.exp(-beta * t)):
            last = t
        t += 1
    return s, np.exp(-beta * last)


@njit
def constant_run(eps, periods):
    """A run with constant eps. Returns the number of periods spent at every outcome."""
    count = Dict.empty(key_type=OUTCOME, value_type=types.int64)
    s = random_profile()
    for _ in range(periods):
        period(s, eps)
        o = outcome(s)
        count[o] = count.get(o, 0) + 1
    return count


if __name__ == "__main__":
    mode, rate, length, *seeds = sys.argv[1:]
    setup(4, "012")
    total = Counter()
    for n in map(int, seeds):
        seed(n)
        if mode == "decreasing":
            s, eps = decreasing_run(float(rate), int(length))
            print(f"{eps:.6g} {int(is_absorbing(s))}", *outcome(s), flush=True)
        else:
            total.update(dict(constant_run(float(rate), int(length))))
    for o in sorted(total):
        print(total[o], *o)
