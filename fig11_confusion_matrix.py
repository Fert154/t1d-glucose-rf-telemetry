import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from mdpi_figure_style import SQ, BLUE, INK, save

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=os.path.join("cv_results", "matrices_confusion.csv"))
ap.add_argument("--model", default="RF-delta-tuned")
ap.add_argument("--decision", default="calibrated")
ap.add_argument("--horizon", type=int, default=45)
ap.add_argument("--out", default=".")
args = ap.parse_args()
if not os.path.exists(args.csv) and os.path.exists("matrices_confusion.csv"):
    args.csv = "matrices_confusion.csv"
t = pd.read_csv(args.csv)
t = t[(t.model == args.model) & (t.decision == args.decision) & (t.horizon_min == args.horizon)]
t = t.set_index("true_class").loc[["hypo", "normo", "hyper"]]
cm = t[["pred_hypo", "pred_normo", "pred_hyper"]].to_numpy()
rown = cm / cm.sum(axis=1, keepdims=True)
cmap = LinearSegmentedColormap.from_list("mdpi_blue", ["#ffffff", BLUE])

fig, ax = plt.subplots(figsize=(SQ * 1.18, SQ))
ax.grid(False)
im = ax.imshow(rown, cmap=cmap, vmin=0, vmax=1)
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]:,}\n({100 * rown[i, j]:.1f}%)", ha="center", va="center",
                color="white" if rown[i, j] > 0.75 else INK)
labels = ["Hypo", "Normo", "Hyper"]
ax.set_xticks(range(3), labels)
ax.set_yticks(range(3), labels)
ax.tick_params(length=0)
ax.set(xlabel="Predicted class", ylabel="True class")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("Row-normalized rate")
cb.outline.set_linewidth(0.6)
save(fig, f"fig11_confusion_{args.horizon}min", outdir=args.out)
print(np.round(100 * rown, 1))
