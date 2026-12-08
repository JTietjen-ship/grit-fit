# type: ignore
from memo import memo
import jax.numpy as jnp
import jax
import numpy as np
from data_processing import load_experiment_data, split, LEVEL_TO_IDX

jax.config.update("jax_enable_x64", True)

data = load_experiment_data("summary_by_condition.csv")

### NOTE ###
# In the writeup, we use the term "fitness". With this code, we use
# the naming convention "competence" as to not confuse the variables
# for the various f functions used in U1, U2, etc.

# Variable defs
# grit, competence, stakes, pain, obstruction
G = C = S = P = O = jnp.linspace(0, 1, 10) 
A = jnp.array([0, 1]) # 0 = quit, 1 = compete
T = jnp.array([0, 1, 2]) # 0 = grit, 1 = competence, 2 = stakes


def pick(t, g, c, s):
    return jnp.where(t == 0, g, jnp.where(t == 1, c, s))
def U1(a, c, s, g, p, o, k):
    return a * (c * s - jnp.maximum(0, p + o - g * k))
def f2(g, k):
    return 1 - g * k
def U2(a, c, s, g, p, o, k):
    return a * (c * s - (p + o) * f2(g, k)) 
def U3(a, c, s, g, p, o, k):
    return a * (c * s - (p + o))


@memo
def additive_model[t: T, p: P, o: O, ao: A](kappa, k):
    obs: knows(t, p, o)
    obs: thinks[
        ath: knows(p, o),
        ath: given(g in G, wpp=1),
        ath: given(c in C, wpp=1),
        ath: given(s in S, wpp=1),
        ath: chooses(a in A, wpp=exp(U1(a, c, s, g, p, o, k) / kappa))
    ]
    obs: observes [ath.a] is ao
    return obs[E[pick(t, ath.g, ath.c, ath.s)]] # expected grit


@memo
def discount_model[t: T, p: P, o: O, ao: A](kappa, k):
    obs: knows(t, p, o)
    obs: thinks[
        ath: knows(p, o),
        ath: given(g in G, wpp=1),
        ath: given(c in C, wpp=1),
        ath: given(s in S, wpp=1),
        ath: chooses(a in A, wpp=exp(U2(a, c, s, g, p, o, k) / kappa))
    ]
    obs: observes [ath.a] is ao
    return obs[E[pick(t, ath.g, ath.c, ath.s)]]


@memo
def ignorant_model[t: T, p: P, o: O, ao: A](kappa, k):
    obs: knows(t, p, o)
    obs: thinks[
        ath: knows(p, o),
        ath: given(g in G, wpp=1),
        ath: given(c in C, wpp=1),
        ath: given(s in S, wpp=1),
        ath: chooses(a in A, wpp=exp(U3(a, c, s, g, p, o, k) / kappa))
    ]
    obs: observes [ath.a] is ao
    return obs[E[pick(t, ath.g, ath.c, ath.s)]]


# keep only ao = 1 (compete) -> shape (3, 10, 10)
models = {"additive": additive_model, "discount": discount_model, "ignorant": ignorant_model}

K_BOUNDS = {"additive": (0.0, 5.0), "discount": (0.0, 1.0), "ignorant": (0.0, 1.0)}
# additive: 0 = grit has no effect, 5 = ?
# discount: 0 = grit has no effect, 1 = grit negates all cost
# ignorant: only exists for iteration purposes

# keep "gives up" (0) in every outcome split
SPLITS = {"wins": [0, 3], "loses": [1, 3], "ties": [2, 3], "all": [0, 1, 2, 3]}

# Grid search:
def profile_nll(kappa, k, model_fn, d):
    preds = np.asarray(model_fn(kappa, k))
    mu = preds[np.asarray(d["q_idx"]), np.asarray(d["p_idx"]), # question idx, pain level
               np.asarray(d["o_idx"]), np.asarray(d["a_idx"])] # obstruction level, action (quit or compete)
    y = np.asarray(d["y"]) # grit rating
    s2 = max(np.mean((y - mu) ** 2), 1e-6) # noise level that fits best
    return 0.5 * len(y) * (np.log(2 * np.pi * s2) + 1), np.sqrt(s2)


def grid_fit(name, d, n=25):
    kappas = np.logspace(np.log10(0.005), np.log10(5.0), n)
    ks = np.linspace(*K_BOUNDS[name], n)
    best = (np.inf, None, None, None)
    for kappa in kappas:
        for k in ks:
            val, sigma = profile_nll(kappa, k, models[name], d)
            if val < best[0]: best = (val, kappa, k, sigma)
    return best # (NLL, kappa, k, sigma)


def show_predictions(name, kappa, k):
    preds = np.asarray(models[name](kappa, k))
    df = data["df"]
    traits = ["Grit", "Competence", "Stakes"]
    print(f"\n=== {name}  kappa={kappa:.3f}  k={k:.3f}   (pred / observed, 1-10 scale) ===")
    print(f"{'pain':<6}{'obst':<6}{'action':<9}" + "".join(f"{t:>16}" for t in traits))
    for pain in ["Low", "High"]:
        for obst in ["Low", "High"]:
            for action, outs in [(1, ["wins", "loses", "ties"]), (0, ["gives up"])]:
                cells = []
                for q, t in enumerate(traits):
                    pred = preds[q, LEVEL_TO_IDX[pain], LEVEL_TO_IDX[obst], action] * 9 + 1
                    obs = df[(df.Question == t) & (df.Pain == pain) & (df.Obstruction == obst)
                             & (df.Outcome.str.lower().isin(outs))]["Mean"].mean()
                    cells.append(f"{pred:5.2f} / {obs:5.2f}")
                label = "compete" if action else "quit"
                print(f"{pain:<6}{obst:<6}{label:<9}" + "".join(f"{c:>16}" for c in cells))


if __name__ == "__main__":
    # sanity check, should equal 0.5
    # E = models["additive"](0.3, 0.8)
    # print(E.shape, "grit at p=o=0, competed:", E[0, 0, 0, 1])

    # grid search among candidate k and kappa values
    for label, outs in SPLITS.items():
        d = split(data, outs, traits=(0,1,2)) # change this tuple to altar which measured variables are fit
        for name in models:
            if name == "ignorant":
                nll_val, sigma = profile_nll(0.5, 0.5, models[name], d)  # params are irrelevant here
                print(label, name, "NLL", round(nll_val, 1), "sigma", round(sigma, 3))
            else:
                nll_val, kappa, k, sigma = grid_fit(name, d)
                print(label, name, "NLL", round(nll_val, 1),
                      "kappa", round(kappa, 3), "k", round(k, 3), "sigma", round(sigma, 3))
    
    # print results
    d_all = split(data, SPLITS["all"], traits=(0,1,2)) # and here
    for name in ["additive", "discount"]:
        _, kappa, k, _ = grid_fit(name, d_all)
        show_predictions(name, kappa, k)
    show_predictions("ignorant", 0.5, 0.5)