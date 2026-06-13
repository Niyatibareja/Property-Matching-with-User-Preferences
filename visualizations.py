
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

results_df = pd.read_csv("match_scores_full.csv")


pivot = results_df.pivot(index="User ID", columns="Property ID", values="Match Score")
subset = pivot.loc[pivot.index[:10], pivot.columns[:15]]

fig, ax = plt.subplots(figsize=(14, 6))
cmap = LinearSegmentedColormap.from_list("match", ["#f7fbff", "#2171b5"])
im = ax.imshow(subset.values, cmap=cmap, aspect="auto", vmin=0, vmax=100)
ax.set_xticks(range(len(subset.columns)))
ax.set_xticklabels([f"P{c}" for c in subset.columns], fontsize=8)
ax.set_yticks(range(len(subset.index)))
ax.set_yticklabels([f"U{u}" for u in subset.index], fontsize=9)
ax.set_xlabel("Property ID", fontsize=11)
ax.set_ylabel("User ID", fontsize=11)
ax.set_title("Match Score Heatmap (Users 1–10 × Properties 1–15)", fontsize=13, pad=12)
for i in range(subset.shape[0]):
    for j in range(subset.shape[1]):
        val = subset.values[i, j]
        ax.text(j, i, f"{val:.0f}", ha="center", va="center",
                fontsize=7, color="white" if val > 50 else "black")
plt.colorbar(im, ax=ax, label="Match Score (0–100)", shrink=0.85)
plt.tight_layout()
plt.savefig(r"heatmap.png", dpi=150)
plt.close()
print("Saved heatmap.png")


top3 = pd.read_csv("match_scores_top3.csv")
sample_users = [1, 2, 3, 4, 5, 6]
sample = top3[top3["User ID"].isin(sample_users)].reset_index(drop=True)

colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.flatten()

for idx, uid in enumerate(sample_users):
    ax = axes[idx]
    udata = sample[sample["User ID"] == uid].reset_index(drop=True)
    bars = ax.bar(
        [f"P{int(r['Property ID'])}" for _, r in udata.iterrows()],
        udata["Match Score"],
        color=colors[:len(udata)],
        edgecolor="white", linewidth=0.5
    )
    for bar, (_, row) in zip(bars, udata.iterrows()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{row['Match Score']:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(f"User {uid} – Top 3 Matches", fontsize=11)
    ax.set_ylabel("Match Score", fontsize=9)
    ax.set_ylim(0, 75)
    ax.set_xlabel("Property ID", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)

plt.suptitle("Top-3 Property Matches per User (Sample)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(r"top3_bar_chart.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved top3_bar_chart.png")


fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(results_df["Match Score"], bins=30, color="#2171b5", edgecolor="white", linewidth=0.4)
ax.set_xlabel("Match Score (0–100)", fontsize=11)
ax.set_ylabel("Count (User-Property Pairs)", fontsize=11)
ax.set_title("Distribution of All Match Scores", fontsize=13)
ax.spines[["top","right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(r"score_distribution.png", dpi=150)
plt.close()
print("Saved score_distribution.png")
