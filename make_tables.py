"""Reproduces Tables 2 and 3 of Section 5.4.

usage: python make_tables.py OUTDIR [JOBS] [simulations|exact]

Runs, with JOBS parallel processes (default 4), every computation whose output file is not
yet in OUTDIR, and prints the rows of Table 2, the support results and Table 3. A third
argument restricts the runs to one of the two tables.

Houses and buyers are numbered from 0 in the files. An assignment is written as in the
paper, as the houses of buyers 1, 2, 3 with 0 for none, so that x* = [312] and y = [210].
"""
import glob
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
C = [18, 15, 19]
H = [[23, 26, 20], [22, 24, 21], [21, 22, 17]]  # H[i][j]: buyer j's valuation of house i
XSTAR = [1, 2, 0]  # the buyer of each house under x*
OPT = 16
ORDERS = ["012", "021", "102", "120", "201", "210"]
ROWS = ["[210]", "[312]", "[310]", "[320]", "[120]", "[010]", "[020]"]


def in_C(o, m=4, priority="012"):
    """Whether outcome o = (winner, ask) of houses 0, 1, 2 is that of a profile in C
    (Definition 4), with the data multiplied by m."""
    win, p = o[0::2], o[1::2]
    if list(win) != XSTAR:
        return False
    rank = {int(b): r for r, b in enumerate(priority)}
    house = {j: i for i, j in enumerate(win)}
    if any(not m * C[i] < p[i] < m * H[i][j] for i, j in enumerate(win)):
        return False
    for j in range(3):
        u = m * H[house[j]][j] - p[house[j]]
        for i in range(3):
            d = 1 if rank[win[i]] < rank[j] else 0  # d_ij(x*)
            if i != house[j] and m * H[i][j] - p[i] - d >= u:
                return False
    return True


def computations():
    """Every computation as (table, output file, program and arguments). Every simulation
    file holds 10 runs, one for each of 10 consecutive seeds, so that numba compiles the
    code once for 10 runs."""
    seeds = lambda first: [str(n) for n in range(first, first + 10)]
    for rule in ("loss", "uniform"):
        for o in ORDERS:
            yield "exact", f"exact_{rule}_{o}.txt", ["exact_limit.py", rule, o]
    for k, beta, window in ((2, "4e-7", "30000000"), (1, "4e-6", "10000000")):
        for c in range(10):
            yield "simulations", f"decay_{k}_{c}.txt", ["simulate.py", "decreasing", beta, window, *seeds(1000 * k + 10 * c)]
    for l, eps in enumerate(("0.005", "0.01", "0.02", "0.05"), 3):
        for c in range(10):
            yield "simulations", f"const_{eps}_{c}.txt", ["simulate.py", "constant", eps, "10000000", *seeds(1000 * l + 10 * c)]


def run(name, args):
    path = os.path.join(OUT, name)
    with open(path + ".part", "w") as f:
        subprocess.run([sys.executable, os.path.join(HERE, args[0]), *args[1:]], stdout=f, check=True)
    os.replace(path + ".part", path)


def read(pattern):
    num = lambda x: float(x) if "." in x or "e" in x else int(x)
    return [list(map(num, line.split())) for f in glob.glob(os.path.join(OUT, pattern)) for line in open(f) if line.strip()]


def simulation_table():
    print("Simulations: at x* (%), in C (%), median eps_t at the last change")
    for k, beta in ((1, "4e-6"), (2, "4e-7")):
        runs = read(f"decay_{k}_*.txt")  # eps at the last change, absorbing, outcome
        if runs:
            x = sum(list(r[2::2]) == XSTAR for r in runs) / len(runs)
            c = sum(r[1] == 1 and in_C(r[2:]) for r in runs) / len(runs)
            print(f"  beta {beta}: {len(runs)} runs  {100 * x:.0f}  {100 * c:.0f}  {statistics.median(r[0] for r in runs):.2g}")
    for eps in ("0.05", "0.02", "0.01", "0.005"):
        rows = read(f"const_{eps}_*.txt")  # periods, outcome
        if rows:
            n = sum(r[0] for r in rows)
            x = sum(r[0] for r in rows if list(r[1::2]) == XSTAR) / n
            c = sum(r[0] for r in rows if in_C(r[1:])) / n
            print(f"  eps {eps}: {n:.3g} periods  {100 * x:.1f}  {100 * c:.1f}")


def surplus(a):
    return sum(H[int(i) - 1][j] - C[int(i) - 1] for j, i in enumerate(a[1:4]) if i != "0")


def limit_table():
    data = {}
    for rule in ("loss", "uniform"):
        for o in ORDERS:
            path = os.path.join(OUT, f"exact_{rule}_{o}.txt")
            if not os.path.exists(path):
                return
            lines = open(path).read().split("\n")
            if "closed classes = 1," not in lines[0]:
                sys.exit(f"{path}: {lines[0]}")
            data[rule, o] = (lines[0], {a: float(p) for p, a in (l.split() for l in lines[1:] if l)})
    print("\nSupport: |NE0|, |Y|, and the limit probability of no trade if it is stochastically stable")
    for (rule, o), (head, probs) in data.items():
        print(f"  {head}  {probs.get('[000]', '')}")
    print("\nLimit probabilities (%): loss-dependent by priority order, mean, uniform mean")
    print(" " * 11 + "".join(f"{'<'.join(str(int(b) + 1) for b in o):>7s}" for o in ORDERS) + "   mean uniform")

    def row(name, f):
        v = [f(data["loss", o][1]) for o in ORDERS]
        u = [f(data["uniform", o][1]) for o in ORDERS]
        print(f"  {name:9s}" + "".join(f"{100 * x:7.1f}" for x in v) + f"{100 * sum(v) / 6:7.1f}{100 * sum(u) / 6:8.1f}")

    for a in ROWS:
        row(a, lambda p, a=a: p.get(a, 0.0))
    row("Other", lambda p: sum(x for a, x in p.items() if a not in ROWS))
    row("Efficiency", lambda p: sum(x * surplus(a) for a, x in p.items()) / OPT)


if __name__ == "__main__":
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    part = sys.argv[3] if len(sys.argv) > 3 else None
    os.makedirs(OUT, exist_ok=True)
    todo = [(name, args) for table, name, args in computations()
            if part in (None, table) and not os.path.exists(os.path.join(OUT, name))]
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(lambda job: run(*job), todo))
    simulation_table()
    limit_table()
