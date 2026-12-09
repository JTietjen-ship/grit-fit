# plots.py
import numpy as np
import matplotlib.pyplot as plt

from models import data, models, SPLITS, split, grid_fit, profile_nll

COLORS = {"additive": "C0", "discount": "C1", "ignorant": "C2"}


def fit_split(split_name):
    """Best NLL per model, fitted to grit only."""
    d = split(data, SPLITS[split_name], traits=(0,))
    nlls = {}
    for name in models:
        if name == "ignorant":
            nlls[name] = profile_nll(0.5, 0.5, models[name], d)[0]   # params are irrelevant here
        else:
            nlls[name] = grid_fit(name, d)[0]
    return nlls


def fig_nll(all_nlls, fname="fig_nll.png", output_path="figures"):
    """NLL per model within each split (lower is better)."""
    splits = list(all_nlls)
    width = 0.25
    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(models):
        ax.bar(x + (i - 1) * width, [all_nlls[s][name] for s in splits],
               width, label=name, color=COLORS[name])
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("NLL (lower is better)")
    ax.set_title("Model comparison on grit ratings (compare within a split only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / fname, dpi=150)


if __name__ == "__main__":
    all_nlls = {s: fit_split(s) for s in SPLITS}
    for s, nlls in all_nlls.items():
        print(s, {name: round(v, 1) for name, v in nlls.items()})
    fig_nll(all_nlls)
    plt.show()