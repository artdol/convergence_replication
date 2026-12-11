# Replication code for "How to Clear a Market": the Shapley–Shubik 3x3 market (Section 5.4)

This folder reproduces Tables 2 and 3 of Section 5.4 for the housing market of Shapley and Shubik (1971, Table 1). It requires Python 3 with `numpy`, `scipy` and `numba`. The following command, run in this folder, reproduces every number in Section 5.4.

```
python make_tables.py OUT 7
```

It runs every computation with the seeds of the paper in 7 parallel processes, stores the results in the folder `OUT`, and prints the rows of Table 2, the support results in the text, and Table 3 with the priority orders as columns. A computation whose output file is already in `OUT` is not repeated. Use the third argument `simulations` or `exact` to restrict the runs to one of the two tables.

| File | Contents |
|---|---|
| `market.py` | The market game: payoffs, action sets and the moves of $P_0$ |
| `simulate.py` | The dynamic of Section 5.4 with decreasing or constant $\epsilon$ (Table 2) |
| `exact_limit.py` | The stochastically stable profiles and the limit distribution (Table 3) |
| `make_tables.py` | Runs the two programs and prints the tables |

In the programs, houses and buyers are numbered from 0. A priority order such as `021` lists the buyers from the highest priority, so it stands for $b_1\prec_B b_3\prec_B b_2$.

## The exact computation

For each experimentation rule and priority order, `exact_limit.py` proceeds in three steps.

1. For every $\pi\in\mathcal{NE}^\circ$, it follows every experiment of resistance one at $\pi$ and every path of $P_0$ from the resulting profile until the path reaches $\mathcal{NE}^\circ$. This gives every one-shot transition of resistance one and its probability.
2. It computes the closed classes of the graph of these transitions on $\mathcal{NE}^\circ$, that is, the strongly connected components of the graph that no transition leaves. In every case there is a single closed class $Y$, and $Y$ is the set of stochastically stable profiles, since every profile in $\mathcal{NE}^\circ$ reaches $Y$ by these transitions and every transition from $Y$ to $\mathcal{NE}^\circ\setminus Y$ has resistance at least two.
3. Let $\mu^{\ast}=\lim_{\eta\to0}\mu_\eta$ denote the limit distribution. Let $P$ denote the transition matrix of the following chain on $Y$ and the profiles reached from $Y$ by an experiment of resistance one followed by moves of $P_0$. From every $\pi\in Y$, the chain follows an experiment of resistance one at $\pi$, conditional on such an experiment occurring. From every other profile, it follows a move of $P_0$, conditional on a move occurring. Let $\nu$ denote the invariant distribution of $P$. By the Markov chain tree theorem (Freidlin and Wentzell 1984), $\mu^{\ast}(\pi)$ is proportional to $\nu(\pi)/r(\pi)$ for all $\pi\in Y$, where $r(\pi)$ is the sum of $1/(6|\Omega_k|)$ over all experiments of resistance one at $\pi$ and $k$ is the experimenting trader. The function `gauss_seidel` computes $\nu$ by Gauss–Seidel iteration, until $\lVert\nu P-\nu\rVert_1<10^{-13}$.
