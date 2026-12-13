"""Évaluation propre de la robustesse de l'autoencodeur (Projet 02).

Reprend le travail du notebook Semaine 1-3 dans un seul script reproductible :
  1. normalisation calculée sur les seules données saines d'entraînement (pas de fuite) ;
  2. entraînement en mini-lots jusqu'à convergence (le notebook s'arrêtait à 5 pas, perte ~0,29) ;
  3. seuil choisi sur la validation, métriques sur le test ;
  4. deux objectifs d'attaque distincts, FGSM et PGD, plusieurs epsilon :
       - « évasion »      : cacher une vraie panne (faire baisser l'erreur sous le seuil) ;
       - « fausse alarme » : faire passer un point sain pour une panne ;
     seules les mesures capteurs (V, I, G, T_mod, T_amb) sont modifiables, pas l'heure ;
  5. modèle INT-8 (quantification dynamique PyTorch), attaqué par transfert ;
  6. défense par contrôle de plausibilité physique, en unités réelles.

Usage :  python src/attaques_adverses.py --csv data/pv_sdm.csv --out results/
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

FEAT = ["V", "I", "G", "T_mod", "T_amb", "t_sin", "t_cos"]
CAPTEURS = [0, 1, 2, 3, 4]  # colonnes qu'un attaquant peut falsifier


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8))
        self.dec = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 7))

    def forward(self, x):
        return self.dec(self.enc(x))


def score(model, x):
    with torch.no_grad():
        return ((model(x) - x) ** 2).mean(1).numpy()


def charger(csv, seed):
    df = pd.read_csv(csv)
    X = df[FEAT].values.astype(np.float32)
    y = (df["label"].values > 0).astype(np.int8)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5, random_state=seed, stratify=ytmp)
    sains = Xtr[ytr == 0]
    lo, hi = sains.min(0), sains.max(0)
    etendue = np.where(hi - lo > 1e-6, hi - lo, 1.0)
    norm = lambda a: torch.from_numpy(((a - lo) / etendue).astype(np.float32))
    return dict(Xtr=norm(sains), Xva=norm(Xva), yva=yva, Xte=norm(Xte), yte=yte,
                lo=lo, etendue=etendue, sains_phys=sains)


def entrainer(Xtr, Xva, yva, epoques, seed):
    torch.manual_seed(seed)
    model = AE()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xva_sain = Xva[yva == 0]
    meilleur, etat, patience = np.inf, None, 0
    for ep in range(epoques):
        model.train()
        for idx in torch.randperm(len(Xtr)).split(256):
            xb = Xtr[idx]
            opt.zero_grad()
            nn.functional.mse_loss(model(xb), xb).backward()
            opt.step()
        model.eval()
        v = float(score(model, Xva_sain).mean())
        if v < meilleur - 1e-6:
            meilleur, etat, patience = v, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= 5:
                break
    model.load_state_dict(etat)
    print(f"Entraînement : {ep + 1} époques, erreur val (saines) = {meilleur:.5f}")
    return model.eval()


def choisir_seuil(s, y):
    cands = np.quantile(s, np.linspace(0.5, 0.999, 400))
    f1s = [f1_score(y, s > t, zero_division=0) for t in cands]
    return float(cands[int(np.argmax(f1s))])


def metriques(s, y, t):
    p = s > t
    return dict(P=precision_score(y, p, zero_division=0), R=recall_score(y, p, zero_division=0),
                F1=f1_score(y, p, zero_division=0), FPR=float(p[y == 0].mean()))


def attaque(model, x, eps, objectif, pas=1):
    """FGSM si pas == 1, PGD sinon. objectif = +1 (augmenter l'erreur) ou -1 (la baisser)."""
    masque = torch.zeros(x.shape[1]); masque[CAPTEURS] = 1.0
    alpha = eps if pas == 1 else 2.5 * eps / pas
    x0, xa = x.clone(), x.clone()
    for _ in range(pas):
        xa.requires_grad_(True)
        perte = ((model(xa) - xa) ** 2).mean(1).sum()
        g, = torch.autograd.grad(perte, xa)
        xa = xa.detach() + objectif * alpha * g.sign() * masque
        xa = torch.min(torch.max(xa, x0 - eps), x0 + eps)
    return xa.detach()


def bornes_physiques(sains_phys, marge=0.05):
    """Bornes apprises sur les données saines + règles physiques de base.
    À compléter avec docs/anomalies_physiques.md (bornes de Jérémie)."""
    lo, hi = sains_phys.min(0), sains_phys.max(0)
    d = hi - lo
    G = sains_phys[:, 2]
    jour = G > 50
    ratio_IG = sains_phys[jour, 1] / G[jour]
    return dict(lo=lo - marge * d, hi=hi + marge * d,
                ratio_IG=(float(np.quantile(ratio_IG, 0.001)) * (1 - marge),
                          float(np.quantile(ratio_IG, 0.999)) * (1 + marge)))


def plausible(x_norm, lo, etendue, b):
    x = x_norm.numpy() * etendue + lo
    ok = np.all((x[:, :5] >= b["lo"][:5]) & (x[:, :5] <= b["hi"][:5]), axis=1)
    ok &= (x[:, 0] >= 0) & (x[:, 1] >= 0) & (x[:, 2] >= 0)  # V, I, G jamais négatifs
    jour = x[:, 2] > 50
    r = np.divide(x[:, 1], x[:, 2], out=np.zeros(len(x)), where=x[:, 2] > 0)
    # Le courant suit l'irradiance : rejette les couples (I, G) incohérents en plein jour.
    # Une vraie panne (I ~ 0) reste plausible : on ne borne que le haut du ratio.
    ok &= ~jour | (r <= b["ratio_IG"][1])
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/pv_sdm.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epoques", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.05, 0.1])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    d = charger(a.csv, a.seed)
    model = entrainer(d["Xtr"], d["Xva"], d["yva"], a.epoques, a.seed)
    seuil = choisir_seuil(score(model, d["Xva"]), d["yva"])
    q8 = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {nn.Linear}, dtype=torch.qint8)
    b = bornes_physiques(d["sains_phys"])

    Xte, yte = d["Xte"], d["yte"]
    res = dict(seuil=seuil, propre=dict(float32=metriques(score(model, Xte), yte, seuil),
                                        int8=metriques(score(q8, Xte), yte, seuil)),
               rejet_filtre_donnees_propres=float(1 - plausible(Xte, d["lo"], d["etendue"], b).mean()),
               attaques=[])
    print(f"Seuil = {seuil:.5f}")
    print("Propre float32 :", {k: round(v, 3) for k, v in res["propre"]["float32"].items()})
    print("Propre INT-8   :", {k: round(v, 3) for k, v in res["propre"]["int8"].items()})

    # Évasion : pannes correctement détectées au départ ; fausse alarme : points sains non signalés.
    s0 = score(model, Xte)
    pannes = Xte[(yte == 1) & (s0 > seuil)]
    sains = Xte[(yte == 0) & (s0 <= seuil)]
    for nom, pas in [("FGSM", 1), ("PGD-10", 10)]:
        for eps in a.eps:
            for objectif, x, signe in [("evasion", pannes, -1), ("fausse_alarme", sains, +1)]:
                if len(x) == 0:
                    continue
                xa = attaque(model, x, eps, signe, pas)
                ok = plausible(xa, d["lo"], d["etendue"], b)
                reussi = lambda m: (score(m, xa) <= seuil) if signe < 0 else (score(m, xa) > seuil)
                r32, r8 = reussi(model), reussi(q8)
                ligne = dict(attaque=nom, eps=eps, objectif=objectif, n=len(x),
                             ASR_float32=float(r32.mean()), ASR_int8_transfert=float(r8.mean()),
                             rejetes_par_filtre=float(1 - ok.mean()),
                             ASR_float32_apres_filtre=float((r32 & ok).mean()))
                res["attaques"].append(ligne)
                print(f"{nom:6s} eps={eps:<5} {objectif:13s} ASR={ligne['ASR_float32']:.1%} "
                      f"INT8={ligne['ASR_int8_transfert']:.1%} filtre-> {ligne['ASR_float32_apres_filtre']:.1%}")

    (out / "attaques_adverses.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    torch.save(model.state_dict(), out / "ae_float32.pth")
    print(f"Résultats écrits dans {out}/attaques_adverses.json")


if __name__ == "__main__":
    main()
