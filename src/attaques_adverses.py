"""Robustesse adverse du vrai détecteur PI-AE (Projet 02).

Attaque le détecteur tel qu'il est dans `repro/02_train_eval.py` : score = erreur max sur les
5 canaux capteurs + 0,5 x résidu physique (modèle à une diode) normalisé. Les notebooks Colab
attaquaient un autre modèle (MSE moyen, 5 pas d'entraînement), d'où des chiffres non comparables.

  - même découpage, même normalisation et même PI-AE (chargé depuis results/pi_ae.pt) ;
  - constantes de normalisation du résidu physique figées sur la validation (pas sur le test) ;
  - deux objectifs : « évasion » (cacher une panne détectée) et « fausse alarme » ;
  - seules les mesures capteurs (V, I, G, T_mod, T_amb) sont modifiables, pas l'heure ;
  - FGSM et PGD-20, plusieurs epsilon (en échelle normalisée 0-1) ;
  - INT-8 : même fake-quantization que le papier, attaqué en boîte blanche et par transfert ;
  - défense : bornes de plausibilité en unités réelles (cf. docs/anomalies_physiques.md).

Usage (après repro/01_make_dataset.py et repro/02_train_eval.py) :
    python src/attaques_adverses.py
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
FEAT = ["V", "I", "G", "T_mod", "T_amb", "t_sin", "t_cos"]
CAPTEURS = [0, 1, 2, 3, 4]

# Physique du modèle à une diode (identique à repro/02_train_eval.py)
Q = 1.602176634e-19; K_B = 1.380649e-23
NS = 60; N_DIODE = 1.30; RS = 0.221; RP = 415.0
T_REF = 298.15; G_REF = 1000.0; ALPHA_I = 0.0005; EG = 1.121
ISC_REF = 8.40; I0_REF = 9.8e-10


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Dropout(0), nn.Linear(32, 16), nn.ReLU(),
                                 nn.Dropout(0), nn.Linear(16, 8))
        self.dec = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Dropout(0), nn.Linear(16, 32), nn.ReLU(),
                                 nn.Dropout(0), nn.Linear(32, 7))

    def forward(self, x):
        return self.dec(self.enc(x))


def residu_physique(x_un):
    V, I, G, Tm = x_un[:, 0], x_un[:, 1], x_un[:, 2], x_un[:, 3] + 273.15
    Vt = N_DIODE * NS * K_B * Tm / Q
    Iph = (torch.clamp(G, 1e-3, None) / G_REF) * (ISC_REF + ALPHA_I * (Tm - T_REF))
    I0 = I0_REF * (Tm / T_REF) ** 3 * torch.exp(EG * Q / (N_DIODE * K_B) * (1.0 / T_REF - 1.0 / Tm))
    expo = torch.clamp((V + I * RS) / Vt, -50.0, 50.0)
    return (Iph - I0 * (torch.exp(expo) - 1.0) - (V + I * RS) / RP - I) ** 2


class Detecteur:
    """Score différentiable identique à score_det(..., use_physics=True)."""

    def __init__(self, model, xmin, denom):
        self.m = model.eval()
        self.xmin, self.denom = torch.from_numpy(xmin), torch.from_numpy(denom)
        self.k = 1.0  # facteur de normalisation du résidu, figé par calibrer()

    def composantes(self, x):
        err = ((self.m(x) - x) ** 2)[:, CAPTEURS].max(1).values
        x_un = x * self.denom + self.xmin
        ph = torch.where(x_un[:, 2] < 20.0, torch.zeros_like(err), residu_physique(x_un))
        return err, ph

    def calibrer(self, x):
        with torch.no_grad():
            err, ph = self.composantes(x)
            jour = (x * self.denom + self.xmin)[:, 2] >= 20.0
            self.k = float((err.std() + 1e-9) / (ph[jour].std() + 1e-9))

    def score(self, x):
        err, ph = self.composantes(x)
        return err + 0.5 * self.k * ph


def quantize_int8_(m):
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() < 2:
                continue
            scale = p.abs().max().clamp_min(1e-8) / 127.0
            p.copy_(torch.round(p / scale).clamp(-127, 127) * scale)
    return m


def tune_tau(s, y):
    best, tau = -1, float(s[0])
    for c in np.quantile(s, np.linspace(0.80, 0.999, 300)):
        f = precision_recall_fscore_support(y, (s > c).astype(int), average="binary", zero_division=0)[2]
        if f > best:
            best, tau = f, float(c)
    return tau


def metriques(s, y, tau):
    P, R, F, _ = precision_recall_fscore_support(y, (s > tau).astype(int), average="binary", zero_division=0)
    return dict(P=float(P), R=float(R), F1=float(F), FPR=float((s[y == 0] > tau).mean()))


def attaque(det, x, eps, signe, pas):
    """FGSM (pas=1) ou PGD. signe=-1 : baisser le score (évasion), +1 : l'augmenter."""
    masque = torch.zeros(x.shape[1]); masque[CAPTEURS] = 1.0
    alpha = eps if pas == 1 else 2.5 * eps / pas
    x0, xa = x.clone(), x.clone()
    for _ in range(pas):
        xa.requires_grad_(True)
        g, = torch.autograd.grad(det.score(xa).sum(), xa)
        xa = xa.detach() + signe * alpha * g.sign() * masque
        xa = torch.min(torch.max(xa, x0 - eps), x0 + eps)
    return xa.detach()


def plausible(x_norm, xmin, denom, b):
    x = x_norm.numpy() * denom + xmin
    ok = np.all((x[:, :5] >= b["lo"]) & (x[:, :5] <= b["hi"]), axis=1)
    jour = x[:, 2] > 50
    r = np.divide(x[:, 1], x[:, 2], out=np.zeros(len(x)), where=x[:, 2] > 0)
    return ok & (~jour | (r <= b["ratio_IG_max"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05])
    ap.add_argument("--pas-pgd", type=int, default=20)
    a = ap.parse_args()
    torch.manual_seed(0)

    ck = torch.load(ROOT / "results" / "pi_ae.pt", weights_only=False)
    xmin, denom = ck["xmin"], ck["denom"]
    df = pd.read_csv(ROOT / "data" / "pv_sdm.csv")
    X = df[FEAT].values.astype(np.float32); y = df["label"].values.astype(np.int8)
    ft = df["fault_type"].values.astype(np.int8)
    n = lambda a_: torch.from_numpy(((a_ - xmin) / denom).astype(np.float32))
    Xva, yva = n(X[ck["idx_val"]]), y[ck["idx_val"]]
    Xte, yte, ftte = n(X[ck["idx_te"]]), y[ck["idx_te"]], ft[ck["idx_te"]]

    model = AE(); model.load_state_dict(ck["state_dict"])
    det = Detecteur(model, xmin, denom); det.calibrer(Xva)
    det8 = Detecteur(quantize_int8_(copy.deepcopy(model)), xmin, denom); det8.k = det.k
    with torch.no_grad():
        tau = tune_tau(det.score(Xva).numpy(), yva)
        tau8 = tune_tau(det8.score(Xva).numpy(), yva)
        s_te, s8_te = det.score(Xte).numpy(), det8.score(Xte).numpy()

    # Bornes : min/max des points sains d'entraînement (marge 5 %) + ratio I/G max.
    # À remplacer par les bornes physiques de Jérémie (docs/anomalies_physiques.md).
    tr = np.setdiff1d(np.arange(len(df)), np.concatenate([ck["idx_val"], ck["idx_te"]]))
    sains = X[tr][y[tr] == 0]
    d = sains.max(0) - sains.min(0)
    jour = sains[:, 2] > 50
    b = dict(lo=(sains.min(0) - 0.05 * d)[:5], hi=(sains.max(0) + 0.05 * d)[:5],
             ratio_IG_max=float(np.quantile(sains[jour, 1] / sains[jour, 2], 0.999) * 1.05))

    res = dict(tau_float32=tau, tau_int8=tau8,
               propre=dict(float32=metriques(s_te, yte, tau), int8=metriques(s8_te, yte, tau8)),
               filtre_rejet_sains=float(1 - plausible(Xte[yte == 0], xmin, denom, b).mean()),
               filtre_rejet_pannes=float(1 - plausible(Xte[yte == 1], xmin, denom, b).mean()),
               attaques=[])
    print("Propre float32 :", {k: round(v, 3) for k, v in res["propre"]["float32"].items()})
    print("Propre INT-8   :", {k: round(v, 3) for k, v in res["propre"]["int8"].items()})
    print(f"Filtre sur données propres : rejette {res['filtre_rejet_sains']:.2%} des sains, "
          f"{res['filtre_rejet_pannes']:.2%} des pannes")

    cibles = dict(evasion=(Xte[(yte == 1) & (s_te > tau)], ftte[(yte == 1) & (s_te > tau)], -1),
                  fausse_alarme=(Xte[(yte == 0) & (s_te <= tau)], None, +1))
    for nom, pas in [("FGSM", 1), (f"PGD-{a.pas_pgd}", a.pas_pgd)]:
        for eps in a.eps:
            for obj, (x, fts, signe) in cibles.items():
                xa = attaque(det, x, eps, signe, pas)
                xa8 = attaque(det8, x, eps, signe, pas)
                with torch.no_grad():
                    ok32 = (det.score(xa).numpy() <= tau) if signe < 0 else (det.score(xa).numpy() > tau)
                    tr8 = (det8.score(xa).numpy() <= tau8) if signe < 0 else (det8.score(xa).numpy() > tau8)
                    wb8 = (det8.score(xa8).numpy() <= tau8) if signe < 0 else (det8.score(xa8).numpy() > tau8)
                pl = plausible(xa, xmin, denom, b)
                l = dict(attaque=nom, eps=eps, objectif=obj, n=len(x), ASR_float32=float(ok32.mean()),
                         ASR_int8_transfert=float(tr8.mean()), ASR_int8_boite_blanche=float(wb8.mean()),
                         ASR_float32_apres_filtre=float((ok32 & pl).mean()))
                if fts is not None:
                    l["ASR_par_panne"] = {int(k): float(ok32[fts == k].mean()) for k in np.unique(fts)}
                res["attaques"].append(l)
                print(f"{nom:7s} eps={eps:<6} {obj:13s} n={len(x):5d}  ASR={l['ASR_float32']:6.1%}  "
                      f"INT8 transfert={l['ASR_int8_transfert']:6.1%}  INT8 bb={l['ASR_int8_boite_blanche']:6.1%}  "
                      f"après filtre={l['ASR_float32_apres_filtre']:6.1%}")

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "attaques_adverses.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("Écrit : results/attaques_adverses.json")


if __name__ == "__main__":
    main()
