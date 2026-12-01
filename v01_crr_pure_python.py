"""Step 1: Pure-Python CRR binomial tree baseline (no NumPy in pricing loop).

Implements standard 1D backward induction from step N down to 0 in plain Python
using a single 1D list updated in place, checking early exercise at every node.
"""

import math
from typing import Sequence


def crr_pure_python(
    callput: int,
    S0: float,
    K: float,
    r: float,
    time: float,
    vola: float,
    divrate: float = 0.0,
    borrow_cost: float = 0.0,
    nsteps: int = 100,
    exercise: str = "american",
) -> float:
    """Price a European or American option with a pure-Python CRR binomial tree.

    Parameters
    ----------
    callput : int
        +1 for a call, -1 for a put (non-negative treated as call).
    S0 : float
        Initial underlying price.
    K : float
        Strike price.
    r : float
        Continuously compounded risk-free interest rate.
    time : float
        Time to expiration in years.
    vola : float
        Annualized volatility (sigma).
    divrate : float, default 0.0
        Continuous dividend yield.
    borrow_cost : float, default 0.0
        Continuous borrow cost added to divrate to form total yield q.
    nsteps : int, default 100
        Number of binomial time steps N.
    exercise : {"american", "european"}, default "american"
        Exercise style.
    """
    if nsteps < 1:
        raise ValueError(f"nsteps must be at least 1, got {nsteps}")
    if exercise not in ("american", "european"):
        raise ValueError(
            f"exercise must be 'american' or 'european', got {exercise!r}"
        )

    q = divrate + borrow_cost
    dt = time / nsteps
    u = math.exp(vola * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError(
            f"risk-neutral probability {p} outside (0, 1); increase nsteps"
        )

    one_minus_p = 1.0 - p
    disc = math.exp(-r * dt)
    xi = 1.0 if callput >= 0 else -1.0
    is_american = exercise == "american"

    # Precompute all 2*N + 1 distinct underlying prices S0 * u^m for m in [-N, N].
    # At time step n, node k (0 <= k <= n) has exponent 2*k - n, which sits at
    # index (nsteps - n) + 2*k in S_lattice.
    S_lattice = [S0 * (u**m) for m in range(-nsteps, nsteps + 1)]

    # Terminal payoffs at step N (nodes k = 0..N, exponents -N, -N+2, ..., N).
    V = [0.0] * (nsteps + 1)
    for k in range(nsteps + 1):
        payoff = xi * (S_lattice[2 * k] - K)
        V[k] = payoff if payoff > 0.0 else 0.0

    # 1D backward induction from step N - 1 down to 0, updating V in place.
    for step in range(nsteps - 1, -1, -1):
        offset = nsteps - step
        if is_american:
            for k in range(step + 1):
                cont = disc * (p * V[k + 1] + one_minus_p * V[k])
                intrinsic = xi * (S_lattice[offset + 2 * k] - K)
                V[k] = intrinsic if intrinsic > cont else cont
        else:
            for k in range(step + 1):
                V[k] = disc * (p * V[k + 1] + one_minus_p * V[k])

    return V[0]


def price_batch_pure_python(
    callput: Sequence[int],
    S: Sequence[float],
    K: Sequence[float],
    r: Sequence[float],
    T: Sequence[float],
    sigma: Sequence[float],
    q: Sequence[float],
    nsteps: int = 100,
    exercise: str = "american",
) -> list[float]:
    """Price a batch of options sequentially using crr_pure_python."""
    n = len(S)
    out = [0.0] * n
    for i in range(n):
        out[i] = crr_pure_python(
            int(callput[i]),
            float(S[i]),
            float(K[i]),
            float(r[i]),
            float(T[i]),
            float(sigma[i]),
            divrate=float(q[i]),
            nsteps=nsteps,
            exercise=exercise,
        )
    return out
