"""CRR binomial tree pricer extracted from hw/binomial-tree.ipynb."""

import numpy as np


def crr_binomial(
    callput,
    S0,
    K,
    r,
    time,
    vola,
    divrate=0.0,
    borrow_cost=0.0,
    nsteps=100,
    exercise="european",
):
    """CRR binomial tree price. callput is +1 for calls, -1 for puts."""
    if exercise not in ("european", "american"):
        raise ValueError(
            f"exercise must be 'european' or 'american', got {exercise!r}"
        )
    q = divrate + borrow_cost
    dt = time / nsteps
    u = np.exp(vola * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc = np.exp(-r * dt)
    xi = 1 if callput >= 0 else -1

    # One lattice of underlying prices, indexed by the exponent of u, running
    # from -nsteps to nsteps. Level n holds exponents -n, -n+2, ..., n, which is
    # a stride-2 slice of that lattice, so no level array is ever rebuilt.
    S_lattice = S0 * u ** np.arange(-nsteps, nsteps + 1)

    def level(n):
        return S_lattice[nsteps - n : nsteps + n + 1 : 2]

    V = np.maximum(xi * (level(nsteps) - K), 0.0)
    for step in range(nsteps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if exercise == "american":
            V = np.maximum(V, xi * (level(step) - K))
    return float(V[0])
