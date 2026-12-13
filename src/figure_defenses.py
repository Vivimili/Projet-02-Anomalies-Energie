"""Figure : taux de réussite des attaques (PGD-20) selon epsilon, par défense."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
res = json.loads((ROOT / "results" / "defenses.json").read_text())
garder = ["D0", "D1 poids physique w=4", "D2", "D5 + physique"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for r in res:
    if not any(r["defense"].startswith(g) for g in garder):
        continue
    for ax, cle in zip(axes, ["evasion", "fausse_alarme"]):
        eps = [float(e) for e in r[cle]]
        ax.plot(eps, [100 * v for v in r[cle].values()], marker="o",
                label=f"{r['defense']} (F1={r['propre']['F1']:.3f})")
for ax, t in zip(axes, ["Évasion : pannes cachées", "Fausses alarmes provoquées"]):
    ax.set_title(t); ax.set_xlabel("ε (échelle normalisée ; 0,01 ≈ 0,36 V / 10 W/m²)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Taux de réussite de l'attaque (%)")
axes[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
out = ROOT / "figures"; out.mkdir(exist_ok=True)
fig.savefig(out / "defenses_asr_vs_eps.png", dpi=150)
print("Écrit : figures/defenses_asr_vs_eps.png")
