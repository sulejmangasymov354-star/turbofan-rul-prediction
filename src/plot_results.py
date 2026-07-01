"""
plot_results.py

Generates the predicted-vs-actual RUL plot used in the project README.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results/predictions.csv")

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True, sharex=True)
model_cols = [
    ("pred_linear", "Linear Regression (baseline)"),
    ("pred_rf_baseline", "Random Forest (baseline)"),
    ("pred_rf_improved", "Random Forest + rolling/slope features"),
]

for ax, (col, title) in zip(axes, model_cols):
    ax.scatter(df["RUL"], df[col], alpha=0.6, s=22, color="#2C5FE0", edgecolor="none")
    ax.plot([0, 125], [0, 125], color="#D9531E", linewidth=1.2, linestyle="--", label="Perfect prediction")
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 130)

axes[0].set_ylabel("Predicted RUL (cycles)")
axes[0].legend(fontsize=8, loc="upper left")
fig.suptitle("Predicted vs. Actual Remaining Useful Life — FD001 test set (100 engines)")
fig.tight_layout()
fig.savefig("figures/predicted_vs_actual.png", dpi=140)
print("Saved figures/predicted_vs_actual.png")
