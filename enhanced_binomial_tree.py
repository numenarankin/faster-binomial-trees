"""Enhanced CRR binomial tree (3-node Greeks + control variates) extracted from hw/enhanced-binomial-tree.ipynb."""

import math

import numpy as np
import pandas as pd

VALUE_NAMES = [
    "bs_value",
    "bs_delta",
    "bs_gamma",
    "eu_value",
    "eu_delta",
    "eu_gamma",
    "am_value",
    "am_delta",
    "am_gamma",
    "cv_value",
    "cv_delta",
    "cv_gamma",
]


def black_scholes_greeks(
    callput, S0, K, r, time, vola, divrate=0.0, borrow_cost=0.0
):
    """European value, delta and gamma from the Black-Scholes formulas.

    callput is +1 for calls, -1 for puts. divrate and borrow_cost are continuous
    yields on S and enter only through their sum q.
    """
    q = divrate + borrow_cost
    xi = 1 if callput >= 0 else -1
    sqt = vola * math.sqrt(time)
    d1 = (math.log(S0 / K) + (r - q + 0.5 * vola**2) * time) / sqt
    d2 = d1 - sqt
    N = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
    phi = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

    value = xi * (
        S0 * math.exp(-q * time) * N(xi * d1)
        - K * math.exp(-r * time) * N(xi * d2)
    )
    delta = xi * math.exp(-q * time) * N(xi * d1)
    gamma = math.exp(-q * time) * phi(d1) / (S0 * sqt)
    return value, delta, gamma


def crr_tree(
    callput, S0, K, r, time, vola, divrate=0.0, borrow_cost=0.0, nsteps=100
):
    """CRR binomial tree started on 3 nodes. Returns 12 values as a pandas Series.

    European and American exercise are backwardated together on one lattice, so
    both see identical discretization, which is what makes the control variate
    correction work. callput is +1 for calls, -1 for puts.
    """
    if nsteps < 1:
        raise ValueError(f"nsteps must be at least 1, got {nsteps}")
    q = divrate + borrow_cost
    dt = time / nsteps
    u = math.exp(vola * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"risk-neutral probability {p} outside (0, 1), tree is unusable"
        )
    disc = math.exp(-r * dt)
    xi = 1 if callput >= 0 else -1

    # One lattice of underlying prices, indexed by the exponent of u, running from
    # -(nsteps+2) to nsteps+2. Time level t holds exponents -(t+2), ..., t+2 in
    # steps of 2, so every level is a stride-2 slice and nothing is rebuilt.
    S_lattice = S0 * u ** np.arange(-(nsteps + 2), nsteps + 3)
    level = lambda t: S_lattice[nsteps - t : nsteps + t + 5 : 2]

    euro = np.maximum(xi * (level(nsteps) - K), 0.0)
    amer = euro.copy()
    for t in range(nsteps - 1, -1, -1):
        euro = disc * (p * euro[1:] + (1.0 - p) * euro[:-1])
        amer = disc * (p * amer[1:] + (1.0 - p) * amer[:-1])
        amer = np.maximum(amer, xi * (level(t) - K))  # early exercise check

    S_dn, S_mid, S_up = level(0)
    h = 0.5 * ((S_up - S_mid) + (S_mid - S_dn))

    def greeks(V):
        return (
            float(V[1]),
            float(V[2] - V[0]) / (2.0 * h),
            float(V[2] - 2.0 * V[1] + V[0]) / (h * h),
        )

    eu = greeks(euro)
    am = greeks(amer)
    bs = black_scholes_greeks(
        callput, S0, K, r, time, vola, divrate, borrow_cost
    )
    cv = tuple(a + (b - e) for a, b, e in zip(am, bs, eu))  # rho = 1
    return pd.Series(bs + eu + am + cv, index=VALUE_NAMES)
