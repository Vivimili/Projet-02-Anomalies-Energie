"""Figure : taux de réussite des attaques (PGD-20) selon epsilon, par défense."""
import json
import sys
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
EN = "--en" in sys.argv
NOMS_EN = {"D0": "D0 baseline PI-AE", "D1": "D1 physics weight w=4", "D2": "D2 adversarial training",
           "D5": "D5 sensor redundancy + physics w=4"}
if EN:
    for ax in axes:
        for ligne in ax.get_lines():
            lab = ligne.get_label()
            ligne.set_label(NOMS_EN[lab[:2]] + lab[lab.index(" (F1"):])
titres = (["Evasion: hidden faults", "Induced false alarms"] if EN
          else ["Évasion : pannes cachées", "Fausses alarmes provoquées"])
for ax, t in zip(axes, titres):
    ax.set_title(t)
    ax.set_xlabel("ε (normalised scale; 0.01 ≈ 0.36 V / 10 W/m²)" if EN
                  else "ε (échelle normalisée ; 0,01 ≈ 0,36 V / 10 W/m²)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Attack success rate (%)" if EN else "Taux de réussite de l'attaque (%)")
axes[1].legend(fontsize=8, loc="lower right")
fig.tight_layout()
out = ROOT / "figures"; out.mkdir(exist_ok=True)
nom = "defenses_asr_vs_eps_en.png" if EN else "defenses_asr_vs_eps.png"
fig.savefig(out / nom, dpi=150)
print("Écrit : figures/" + nom)
