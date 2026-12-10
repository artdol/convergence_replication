"""The market game for the housing market of Shapley and Shubik (1971, Table 1).

Seller i = 0, 1, 2 owns house i, and the buyers are j = 0, 1, 2. Trader k is seller k for
k < 3 and buyer k - 3 for k >= 3. Every action is a pair (house, price): seller i chooses
(i, ask), and a buyer chooses (house, bid), or NO_BID. A profile is a 6 x 2 array whose
row k is the action of trader k.

The functions are compiled with numba, which reads the data as constants when it first
compiles them, so setup() must be called first.
"""
import numpy as np
from numba import njit

NO_BID = (-1, 0)
COST = VALUE = RANK = ACTIONS = N_ACTIONS = None


def setup(scale, priority):
    """Costs and values of Table 1 multiplied by scale, and the priority order of the buyers
    from the highest, such as "021" for b1, b3, b2. Seller i asks from her cost to the
    largest value plus one, and a buyer bids from 1 to her value of the house."""
    global COST, VALUE, RANK, ACTIONS, N_ACTIONS
    COST = scale * np.array([18, 15, 19])
    VALUE = scale * np.array([[23, 26, 20], [22, 24, 21], [21, 22, 17]])  # VALUE[i, j]: buyer j's value of house i
    RANK = np.array([priority.index(str(j)) for j in range(3)])
    actions = [[(i, ask) for ask in range(COST[i], VALUE.max() + 2)] for i in range(3)]
    actions += [[NO_BID] + [(i, bid) for i in range(3) for bid in range(1, VALUE[i, j] + 1)] for j in range(3)]
    N_ACTIONS = np.array([len(a) for a in actions])
    ACTIONS = np.zeros((6, N_ACTIONS.max(), 2), np.int64)
    for k, a in enumerate(actions):
        ACTIONS[k, :len(a)] = a


@njit
def winner(s, i):
    """The buyer assigned house i, or -1 if it is unsold: the highest bid of at least the
    ask, with ties broken by priority."""
    best = -1
    for j in range(3):
        house, bid = s[3 + j]
        if house == i and bid >= s[i, 1]:
            if best < 0 or (bid, -RANK[j]) > (s[3 + best, 1], -RANK[best]):
                best = j
    return best


@njit
def payoff(s, k):
    house, price = s[k]
    if k < 3:
        return price - COST[k] if winner(s, k) >= 0 else 0
    return VALUE[house, k - 3] - price if house >= 0 and winner(s, house) == k - 3 else 0


@njit
def payoff_after(s, k, action):
    """Trader k's payoff if she switches to action."""
    t = s.copy()
    t[k] = action
    return payoff(t, k)


@njit
def unsuccessful(s, j):
    """Buyer j bids below the ask or below another bid for the same house."""
    house, bid = s[3 + j]
    if house < 0:
        return False
    return bid < s[house, 1] or np.any((s[3:, 0] == house) & (s[3:, 1] > bid))


@njit
def moves(s, k):
    """The moves of P_0 for trader k: her strict better responses, in increasing order of
    house and price, and the cancellation of her bid if it is unsuccessful."""
    u = payoff(s, k)
    if k < 3:
        # She sells at every ask up to the highest bid for her house.
        bids = s[3:, 1][s[3:, 0] == k]
        highest = bids.max() if len(bids) > 0 else 0
        return [(k, ask) for ask in range(COST[k] + u + 1, highest + 1)]
    # Buyer j wins house i with any bid of at least the ask and of at least the other bids
    # for it, and above those from buyers with priority over her.
    j = k - 3
    lowest = np.maximum(1, s[:3, 1])
    for l in range(3):
        house, bid = s[3 + l]
        if l != j and house >= 0:
            lowest[house] = max(lowest[house], bid + (RANK[l] < RANK[j]))
    result = [(i, bid) for i in range(3) for bid in range(lowest[i], VALUE[i, j] - u)]
    if unsuccessful(s, j):
        result.append(NO_BID)
    return result


@njit
def is_absorbing(s):
    """Absorbing for P_0: a Nash equilibrium without unsuccessful bids."""
    for k in range(6):
        if len(moves(s, k)) > 0:
            return False
    return True


@njit
def random_action(k):
    return ACTIONS[k, np.random.randint(N_ACTIONS[k])]


@njit
def outcome(s):
    """The winner (-1 if unsold) and price (0 if unsold) of houses 0, 1, 2."""
    price = [s[i, 1] if winner(s, i) >= 0 else 0 for i in range(3)]
    return winner(s, 0), price[0], winner(s, 1), price[1], winner(s, 2), price[2]
