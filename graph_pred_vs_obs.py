# fig4_predictions.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from models import data, models, SPLITS, split, grid_fit
from data_processing import LEVEL_TO_IDX

FIT_SPLIT = "all"      # which split's fitted parameters to plot: "all", "wins", "loses", or "ties"
TRAITS = ["Grit", "Competence", "Stakes"]
MODEL_STYLE = {"additive": ("o", "C0"), "discount": ("s", "C1"), "ignorant": ("^", "C2")}
# the 8 conditions: pain x obstruction x action (1 = compete, 0 = quit)
CONDS = [(p, o, a) for p in ["Low", "High"] for o in ["Low", "High"] for a in [1, 0]]


def fit_models(split_name):
    """Best (kappa, k) per model, fitted to all ratings."""
    d = split(data, SPLITS[split_name], traits=(0,1,2))
    fits = {}
    for name in models:
        if name == "ignorant":
            fits[name] = (0.5, 0.5)                      # parameters are irrelevant here
        else:
            _, kappa, k, _ = grid_fit(name, d)
            fits[name] = (kappa, k)
    return fits


def observed(trait, pain, obst, action):
    """Observed mean and standard error on the 1-10 scale.
    Compete = average of wins, loses, and ties; quit = gives up."""
    df = data["df"]
    outs = ["wins", "loses", "ties"] if action else ["gives up"]
    sub = df[(df.Question == trait) & (df.Pain == pain) & (df.Obstruction == obst)
             & (df.Outcome.str.lower().isin(outs))]
    mean = sub["Mean"].mean()
    se = np.sqrt((sub["SD"] ** 2 / sub["n"]).sum()) / len(sub)
    return mean, se


fits = fit_models(FIT_SPLIT)
x = np.arange(len(CONDS))
bar_colors = ["lightgray" if a else "#e3c4c4" for _, _, a in CONDS]

fig, axd = plt.subplot_mosaic(
    [["A", "A", "B", "B"],
     [".", "C", "C", "."]],
    figsize=(12, 8.5),
    sharey=True,
)
axes = [axd["A"], axd["B"], axd["C"]]

for q, (ax, trait) in enumerate(zip(axes, TRAITS)):
    obs = [observed(trait, p, o, a) for p, o, a in CONDS]
    ax.bar(x, [m for m, _ in obs], yerr=[1.96 * s for _, s in obs],
           color=bar_colors, edgecolor="gray", capsize=3)
    for name, (kappa, k) in fits.items():
        preds = np.asarray(models[name](kappa, k))        # (3, 10, 10, 2)
        y = [preds[q, LEVEL_TO_IDX[p], LEVEL_TO_IDX[o], a] * 9 + 1 for p, o, a in CONDS]
        marker, color = MODEL_STYLE[name]
        ax.scatter(x, y, marker=marker, color=color, s=55, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"P:{p[0]} O:{o[0]}\n{'compete' if a else 'quit'}" for p, o, a in CONDS],
                       rotation=45, ha="right", fontsize=8)
    ax.set_title(f"{trait} ({'fitted' if q == 0 else 'fitted'})") # hard coded to fit all vars like script does
    ax.set_ylim(1, 10)

axes[0].set_ylabel("rating (1-10)")
axes[2].set_ylabel("rating (1-10)")
axes[2].tick_params(labelleft=True)
handles = [Patch(facecolor="lightgray", edgecolor="gray", label="observed: compete (wins/loses/ties pooled)"),
           Patch(facecolor="#e3c4c4", edgecolor="gray", label="observed: gives up")]
for name, (kappa, k) in fits.items():
    marker, color = MODEL_STYLE[name]
    label = name if name == "ignorant" else f"{name} (kappa={kappa:.3f}, k={k:.2f})"
    handles.append(plt.Line2D([], [], marker=marker, color=color, linestyle="", label=label))
axes[0].legend(handles=handles, fontsize=7.5, loc="upper left")

fig.suptitle(f"Model predictions vs. observed ratings (parameters fitted to all latents on the '{FIT_SPLIT}' split)")
fig.tight_layout()
fig.savefig("figures/fig4_predictions.png", dpi=150)
plt.show()