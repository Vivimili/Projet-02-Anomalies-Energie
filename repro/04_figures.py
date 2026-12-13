"""Generate publication-quality figures from real experimental data."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

# IEEE-style figure settings
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "figure.dpi": 150,
})

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Load arrays
d = np.load(ROOT / "results" / "uq_test.npz")
uq_score = d["uq_score"]; uq_eps = d["uq_eps"]
dae_score = d["dae_score"]; pi_score = d["pi_score"]
y_test = d["y_test"]; ft_test = d["ft_test"]
tau_uq = float(d["tau_uq"]); tau_pi = float(d["tau_pi"]); tau_dae = float(d["tau_dae"])

results = json.load(open(ROOT / "results" / "final.json"))
ablation = json.load(open(ROOT / "results" / "ablation_lambda.json"))


# ============================================================
# Figure 1: Score distributions (key visual showing AE works)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2))
for ax, (name, score, tau) in zip(axes, [
    ("DAE", dae_score, tau_dae),
    ("PI-AE", pi_score, tau_pi),
    ("UQ-PI-AE", uq_score, tau_uq)
]):
    # Use log scale for visibility
    s_h = score[y_test == 0]
    s_f = score[y_test == 1]
    bins = np.logspace(np.log10(max(score.min(), 1e-6)), np.log10(score.max()*1.05), 60)
    ax.hist(s_h, bins=bins, alpha=0.6, color="#2b8cbe", label="Healthy",
            density=True, edgecolor="none")
    ax.hist(s_f, bins=bins, alpha=0.6, color="#e34a33", label="Faulty",
            density=True, edgecolor="none")
    ax.axvline(tau, color="black", linestyle="--", linewidth=1, label=r"$\tau$")
    ax.set_xscale("log")
    ax.set_xlabel("Anomaly score $s(\\mathbf{x})$")
    if name == "DAE":
        ax.set_ylabel("Density")
    ax.set_title(name)
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
plt.tight_layout()
plt.savefig(FIG / "fig1_score_distributions.png", dpi=200, bbox_inches="tight")
plt.savefig(FIG / "fig1_score_distributions.pdf", bbox_inches="tight")
plt.close()
print("Fig 1: score distributions  -> ", FIG / "fig1_score_distributions.png")


# ============================================================
# Figure 2: ROC + PR curves comparing the three AEs
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.8))
colors = {"DAE": "#377eb8", "PI-AE": "#4daf4a", "UQ-PI-AE": "#e41a1c"}
for name, score in [("DAE", dae_score), ("PI-AE", pi_score), ("UQ-PI-AE", uq_score)]:
    fpr, tpr, _ = roc_curve(y_test, score)
    auc = np.trapezoid(tpr, fpr)
    axes[0].plot(fpr, tpr, color=colors[name], lw=1.4,
                 label=f"{name} (AUC={auc:.3f})")
    prec, rec, _ = precision_recall_curve(y_test, score)
    axes[1].plot(rec, prec, color=colors[name], lw=1.4, label=name)
axes[0].plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.5)
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("(a) ROC curves")
axes[0].set_xlim(0, 0.15)
axes[0].set_ylim(0, 1.0)
axes[0].grid(True, alpha=0.3)
axes[0].legend(loc="lower right")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("(b) Precision-Recall curves")
axes[1].set_xlim(0, 1.0)
axes[1].set_ylim(0, 1.0)
axes[1].grid(True, alpha=0.3)
axes[1].legend(loc="lower left")
plt.tight_layout()
plt.savefig(FIG / "fig2_roc_pr.png", dpi=200, bbox_inches="tight")
plt.savefig(FIG / "fig2_roc_pr.pdf", bbox_inches="tight")
plt.close()
print("Fig 2: ROC and PR curves    -> ", FIG / "fig2_roc_pr.png")


# ============================================================
# Figure 3: Lambda ablation (real ablation data)
# ============================================================
lams = sorted([float(k) for k in ablation.keys()])
f1s = [ablation[str(l)]["f1"] for l in lams]
fprs = [ablation[str(l)]["fpr"] for l in lams]
recs = [ablation[str(l)]["recall"] for l in lams]
precs = [ablation[str(l)]["precision"] for l in lams]

fig, ax1 = plt.subplots(figsize=(3.5, 2.6))
xs = np.arange(len(lams))
labels = [f"{l:g}" for l in lams]
ax1.plot(xs, f1s, "o-", color="#e41a1c", lw=1.4, label="F1-score")
ax1.plot(xs, precs, "s--", color="#377eb8", lw=1.0, label="Precision")
ax1.plot(xs, recs, "^--", color="#4daf4a", lw=1.0, label="Recall")
ax1.set_xticks(xs); ax1.set_xticklabels(labels)
ax1.set_xlabel(r"Physics-loss weight $\lambda$")
ax1.set_ylabel("F1 / Precision / Recall")
ax1.set_ylim(0.4, 1.0)
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(xs, fprs, "v:", color="#ff7f00", lw=1.0, label="FPR")
ax2.set_ylabel("False Positive Rate", color="#ff7f00")
ax2.tick_params(axis="y", labelcolor="#ff7f00")
ax2.set_ylim(0, max(fprs)*1.5)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=7)
plt.tight_layout()
plt.savefig(FIG / "fig3_lambda_ablation.png", dpi=200, bbox_inches="tight")
plt.savefig(FIG / "fig3_lambda_ablation.pdf", bbox_inches="tight")
plt.close()
print("Fig 3: lambda ablation       -> ", FIG / "fig3_lambda_ablation.png")


# ============================================================
# Figure 4: Selective prediction curve (real risk-coverage)
# ============================================================
sel = results["selective_prediction"]
keys = sorted(sel.keys(), key=lambda k: float(sel[k]["coverage"]), reverse=True)
covs = [sel[k]["coverage"] for k in keys]
precs_s = [sel[k]["precision"] for k in keys]
recs_s = [sel[k]["recall"] for k in keys]
f1s_s = [sel[k]["f1"] for k in keys]
fprs_s = [sel[k]["fpr"] for k in keys]

fig, ax1 = plt.subplots(figsize=(3.5, 2.6))
ax1.plot(covs, precs_s, "o-", color="#377eb8", lw=1.4, label="Precision")
ax1.plot(covs, recs_s, "s-", color="#4daf4a", lw=1.4, label="Recall")
ax1.plot(covs, f1s_s, "^-", color="#e41a1c", lw=1.4, label="F1-score")
ax1.set_xlabel("Coverage (fraction kept)")
ax1.set_ylabel("Precision / Recall / F1")
ax1.set_xlim(0.78, 1.02)
ax1.set_ylim(0.3, 1.0)
ax1.grid(True, alpha=0.3)
ax1.invert_xaxis()  # higher abstention to the right

ax2 = ax1.twinx()
ax2.plot(covs, fprs_s, "v--", color="#ff7f00", lw=1.0, label="FPR")
ax2.set_ylabel("FPR", color="#ff7f00")
ax2.tick_params(axis="y", labelcolor="#ff7f00")
ax2.set_ylim(0, max(fprs_s)*1.6)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7)
plt.tight_layout()
plt.savefig(FIG / "fig4_selective_prediction.png", dpi=200, bbox_inches="tight")
plt.savefig(FIG / "fig4_selective_prediction.pdf", bbox_inches="tight")
plt.close()
print("Fig 4: selective prediction  -> ", FIG / "fig4_selective_prediction.png")


# ============================================================
# Figure 5: Per-fault recall + epistemic uncertainty separation
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))

# Per-fault recall
fault_names = ["Partial\nshading", "Inverter\ndisconn.", "Gradual\ndegrad.", "Sensor\nspike"]
fault_codes = [1, 2, 3, 4]
recalls = []
counts = []
pred_uq = (uq_score > tau_uq).astype(np.int8)
for code in fault_codes:
    mask = ft_test == code
    rec = (pred_uq[mask] == 1).mean() if mask.sum() > 0 else 0
    recalls.append(rec)
    counts.append(int(mask.sum()))

bars = axes[0].bar(fault_names, recalls,
                   color=["#377eb8", "#4daf4a", "#ff7f00", "#984ea3"],
                   edgecolor="black", linewidth=0.5)
for b, c, r in zip(bars, counts, recalls):
    axes[0].text(b.get_x() + b.get_width()/2, r + 0.02, f"n={c}\n{r:.2f}",
                 ha="center", va="bottom", fontsize=7)
axes[0].set_ylabel("Recall")
axes[0].set_ylim(0, 1.05)
axes[0].set_title("(a) Per-fault recall, UQ-PI-AE")
axes[0].grid(True, alpha=0.3, axis="y")

# Epistemic uncertainty: healthy vs faulty
eps_h = uq_eps[y_test == 0]
eps_f = uq_eps[y_test == 1]
bins = np.linspace(0, np.quantile(uq_eps, 0.995), 40)
axes[1].hist(eps_h, bins=bins, alpha=0.6, color="#2b8cbe",
             label=f"Healthy (n={len(eps_h)})", density=True, edgecolor="none")
axes[1].hist(eps_f, bins=bins, alpha=0.6, color="#e34a33",
             label=f"Faulty (n={len(eps_f)})", density=True, edgecolor="none")
axes[1].set_xlabel("Epistemic uncertainty $u_{epi}(\\mathbf{x})$")
axes[1].set_ylabel("Density")
axes[1].set_title("(b) Epistemic uncertainty distribution")
axes[1].legend(loc="upper right")
axes[1].grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG / "fig5_perfault_eps.png", dpi=200, bbox_inches="tight")
plt.savefig(FIG / "fig5_perfault_eps.pdf", bbox_inches="tight")
plt.close()
print("Fig 5: per-fault + eps dist  -> ", FIG / "fig5_perfault_eps.png")


# ============================================================
# Figure 6: Calibration / reliability diagrams
# ============================================================
def reliability(score, y, tau, bins=15):
    conf = np.clip(1.0 - score / (5.0 * tau), 0.0, 1.0)
    pred = (score > tau).astype(np.int8)
    correct = (pred == y).astype(np.float32)
    edges = np.linspace(0, 1, bins + 1)
    centers, accs, confs, counts = [], [], [], []
    for i in range(bins):
        lo, hi = edges[i], edges[i+1]
        inb = (conf >= lo) & (conf < hi if i < bins-1 else conf <= hi)
        if inb.sum() > 5:
            centers.append((lo + hi) / 2)
            accs.append(correct[inb].mean())
            confs.append(conf[inb].mean())
            counts.append(int(inb.sum()))
    return np.array(centers), np.array(accs), np.array(confs), np.array(counts)

fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.4))
for ax, (name, score, tau, ece_v) in zip(axes, [
    ("DAE", dae_score, tau_dae, results["dae"]["ece"]),
    ("PI-AE", pi_score, tau_pi, results["pi_ae"]["ece"]),
    ("UQ-PI-AE", uq_score, tau_uq, results["uq_pi_ae"]["ece"]),
]):
    c, a, cf, ct = reliability(score, y_test, tau)
    ax.plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.5, label="Perfect")
    ax.bar(c, a, width=0.06, alpha=0.7, color="#4daf4a", edgecolor="black",
           linewidth=0.4, label="Empirical")
    ax.plot(c, cf, "o-", color="#e41a1c", lw=1.0, ms=3, label="Confidence")
    ax.set_xlabel("Confidence")
    if name == "DAE":
        ax.set_ylabel("Accuracy")
    ax.set_title(f"{name} (ECE={ece_v:.3f})")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=6)
plt.tight_layout()
plt.savefig(FIG / "fig6_calibration.png", dpi=200, bbox_inches="tight")
plt.savefig(FIG / "fig6_calibration.pdf", bbox_inches="tight")
plt.close()
print("Fig 6: calibration diagrams -> ", FIG / "fig6_calibration.png")


# ============================================================
# Figure 7: Embedded footprint vs literature (resource scatter)
# ============================================================
fig, ax = plt.subplots(figsize=(4.0, 2.8))
# Literature comparison points
# Each: (energy mJ, F1, label, color, marker, size)
points = [
    (15.3, 0.945, "Ardito et al. [57]\n(Cortex-M7, BNN)", "#377eb8", "s", 60),
    (9.7,  0.935, "Sharma et al. [61]\n(ESP32, MC-CNN)",  "#4daf4a", "^", 60),
    (8.4,  0.948, "Mellit et al. [71]\n(Cortex-M4, BNN)", "#ff7f00", "D", 60),
    (2.5,  0.960, "Bhetalam et al. [55]\n(RasPi, Evid.AE)", "#984ea3", "P", 60),
    (0.60, 0.702, "UQ-PI-AE (ours)\n(Cortex-M4 proj.)",  "#e41a1c", "*", 200),
]
for e, f1, lab, c, m, s in points:
    ax.scatter(e, f1, c=c, marker=m, s=s, edgecolors="black",
               linewidths=0.6, label=lab, zorder=3)
ax.set_xscale("log")
ax.set_xlabel("Energy per inference (mJ, log)")
ax.set_ylabel("F1-score")
ax.set_xlim(0.3, 30)
ax.set_ylim(0.65, 1.0)
ax.grid(True, alpha=0.3, which="both")
ax.legend(loc="lower right", fontsize=6, framealpha=0.9)
ax.set_title("UQ-aware TinyML PV diagnostics:\nenergy vs accuracy")
plt.tight_layout()
plt.savefig(FIG / "fig7_energy_vs_accuracy.png", dpi=200, bbox_inches="tight")
plt.savefig(FIG / "fig7_energy_vs_accuracy.pdf", bbox_inches="tight")
plt.close()
print("Fig 7: energy-vs-accuracy   -> ", FIG / "fig7_energy_vs_accuracy.png")

print("\nAll figures saved in", FIG)
import os
for f in sorted(os.listdir(FIG)):
    fp = FIG / f
    print(f"  {f}  ({fp.stat().st_size/1024:.1f} KB)")
