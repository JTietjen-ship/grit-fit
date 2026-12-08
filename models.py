# type: ignore
from memo import memo
from jax.scipy.stats.norm import pdf as normal_pdf
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

# Measured Variables
G = jnp.linspace(0, 1, 11) # grit
C = jnp.linspace(0, 1, 11) # competence
S = jnp.linspace(0, 1, 11) # stakes


# Vignette Variables
P = jnp.linspace(0, 1, 11) # pain
O = jnp.linspace(0, 1, 11) # obstruction
A = jnp.array([0, 1]) # 0 = quit, 1 = compete

# TODO: log relation
# def f3(g, k): return jnp.log(g * k)
# def U3(a, c, s, g, p, o, k): return a * (c * s - (p + o) * f3(g, k))


# additive model
def U1(a, c, s, g, p, o, k): return a * (c * s - jnp.maximum(0, p + o - g * k))
@memo
def infer_grit[p: P, o: O](kappa, k):
    obs: thinks[
        ath: given(g in G, wpp=1),
        ath: given(c in C, wpp=1),
        ath: given(s in S, wpp=1),
        ath: chooses(a in A, wpp=exp(U1(a, c, s, g, p, o, k) / kappa)),
    ]
    obs: observes [ath.a] is 1
    return obs[E[ath.g]], obs[E[ath.c]], obs[E[ath.s]]


# discount model
def f2(g, k): return 1 - g * k
def U2(a, c, s, g, p, o, k): return a * (c * s - (p + o) * f2(g, k)) 
@memo
def infer_grit[p: P, o: O](kappa, k):
    obs: thinks[
        ath: given(g in G, wpp=1),
        ath: given(c in C, wpp=1),
        ath: given(s in S, wpp=1),
        ath: chooses(a in A, wpp=exp(U2(a, c, s, g, p, o, k) / kappa)),
    ]
    obs: observes [ath.a] is 1
    return obs[E[ath.g]], obs[E[ath.c]], obs[E[ath.s]]


# ignorant model
def U3(a, c, s, g, p, o, k): return 0.0 * a
@memo
def infer_grit[p: P, o: O](kappa, k):
    obs: thinks[
        ath: given(g in G, wpp=1),
        ath: given(c in C, wpp=1),
        ath: given(s in S, wpp=1),
        ath: chooses(a in A, wpp=exp(U3(a, c, s, g, p, o, k) / kappa)),
    ]
    obs: observes [ath.a] is 1
    return obs[E[ath.g]], obs[E[ath.c]], obs[E[ath.s]]


def run_fitting():
    pass

if __name__ == "__main__":
    # Test that E[0] (grit) is 0.5 where p = o = 0.5
    E = additive(kappa=0.3, k=0.8) # shape (3, len(P), len(O))
    print(E.shape)