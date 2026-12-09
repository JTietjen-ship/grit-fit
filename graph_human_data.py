# fig1_human_data.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

CSV = "summary_by_condition.csv"
OUTCOMES = ["wins", "loses", "ties", "gives up"]
TRAITS = ["Grit", "Competence", "Stakes"]
CONDS = [("Low", "Low"), ("Low", "High"), ("High", "Low"), ("High", "High")]  # (pain, obstruction)
COLORS = {"Grit": "C3", "Competence": "C0", "Stakes": "C2"}

df = pd.read_csv(CSV)
df["Outcome"] = df["Outcome"].str.lower()
df["ci"] = 1.96 * df["SD"] / np.sqrt(df["n"])        # 95% CI of each cell mean

fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
x = np.arange(len(CONDS))
width = 0.26

for ax, outcome in zip(axes.flat, OUTCOMES):
    for i, trait in enumerate(TRAITS):
        vals, cis = [], []
        for pain, obst in CONDS:
            sub = df[(df.Outcome == outcome) & (df.Question == trait)
                     & (df.Pain == pain) & (df.Obstruction == obst)]
            assert len(sub) == 1, f"expected 1 row for {outcome}/{trait}/{pain}/{obst}"
            vals.append(sub["Mean"].iloc[0])
            cis.append(sub["ci"].iloc[0])
        ax.bar(x + (i - 1) * width, vals, width, yerr=cis, capsize=3,
               color=COLORS[trait], label=trait)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Pain {p}\nObst. {o}" for p, o in CONDS], fontsize=8)
    ax.set_title(outcome)
    ax.set_ylim(1, 10)

for row in range(2):
    axes[row, 0].set_ylabel("mean rating (1-10)")
axes[0, 0].legend(fontsize=8, loc="upper left")
fig.suptitle("Human ratings by outcome, pain, and obstruction (error bars: 95% CI)")
fig.tight_layout()
fig.savefig("figures/fig1_human_data.png", dpi=150)
plt.show()