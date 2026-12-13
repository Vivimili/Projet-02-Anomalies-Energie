"""Défenses du PI-AE contre les attaques adverses (Projet 02, semaine 4).

Chaque défense est évaluée contre une attaque ADAPTATIVE (l'attaquant connaît la défense),
sinon les résultats seraient trop optimistes. On mesure aussi le coût sur la détection propre.

  D0  référence : PI-AE de la thèse (poids physique 0,5)
  D1  poids physique renforcé dans le score (1, 2, 4) : le résidu du modèle à une diode ne
      dépend que des mesures, l'attaquant doit donc fabriquer des mesures physiquement cohérentes
  D2  entraînement adverse (PGD sur les points sains, min-max)
  D3  lissage aléatoire du score (moyenne sur 16 copies bruitées), attaqué avec EOT
  D4  combinaison D1 + D2
  D5  redondance capteurs : l'attaquant ne contrôle que l'onduleur (V, I) ; G et les
      températures viennent d'une station météo indépendante et authentifiée

Usage (après repro/01 et repro/02) :  python src/defenses.py
"""
import copy
import json

import numpy as np
import pandas as pd
import torch

from attaques_adverses import (AE, CAPTEURS, FEAT, ROOT, Detecteur, metriques, tune_tau)

EPS = [0.005, 0.01, 0.02, 0.05]
PAS = 20


def pgd(score_fn, x, eps, signe, pas=PAS, eot=1, canaux=None):
    masque = torch.zeros(x.shape[1]); masque[CAPTEURS if canaux is None else canaux] = 1.0
    alpha = 2.5 * eps / pas
    x0, xa = x.clone(), x.clone()
    for _ in range(pas):
        xa.requires_grad_(True)
        g = sum(torch.autograd.grad(score_fn(xa).sum(), xa)[0] for _ in range(eot))
        xa = xa.detach() + signe * alpha * g.sign() * masque
        xa = torch.min(torch.max(xa, x0 - eps), x0 + eps)
    return xa.detach()


class DetPoids(Detecteur):
    def __init__(self, model, xmin, denom, w):
        super().__init__(model, xmin, denom); self.w = w

    def score(self, x):
        err, ph = self.composantes(x)
        return err + self.w * self.k * ph


class Lisse:
    """Score moyen sur n copies bruitées (sigma en échelle normalisée, canaux capteurs seuls)."""

    def __init__(self, det, sigma=0.01, n=16):
        self.det, self.sigma, self.n = det, sigma, n

    def score(self, x):
        m = torch.zeros(x.shape[1]); m[CAPTEURS] = 1.0
        return torch.stack([self.det.score(x + self.sigma * torch.randn_like(x) * m)
                            for _ in range(self.n)]).mean(0)


def entrainer_adverse(Xtr, Xva_sain, xmin, denom, eps=0.02, epoques=40, lam=0.1):
    """Min-max : l'AE apprend à bien reconstruire des points sains perturbés au pire."""
    from attaques_adverses import residu_physique
    torch.manual_seed(0)
    m = AE(); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    det = Detecteur(m, xmin, denom)
    xm, dn = torch.from_numpy(xmin), torch.from_numpy(denom)
    rec = lambda mod, x: ((mod(x) - x) ** 2)[:, CAPTEURS].max(1).values
    best, etat, bad = np.inf, None, 0
    for ep in range(epoques):
        for idx in torch.randperm(len(Xtr)).split(256):
            b = Xtr[idx]
            m.eval()
            xa = pgd(lambda x: rec(m, x), b, eps, +1, pas=5)
            m.train()
            xh = m(torch.cat([b, xa]))
            tgt = torch.cat([b, xa])
            loss = ((xh - tgt) ** 2).mean()
            jour = (b * dn + xm)[:, 2] > 20
            loss = loss + lam * (residu_physique(xh[: len(b)] * dn + xm) * jour).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        m.eval()
        with torch.no_grad():
            v = float(rec(m, Xva_sain).mean())
        if v < best - 1e-7:
            best, etat, bad = v, copy.deepcopy(m.state_dict()), 0
        else:
            bad += 1
            if bad >= 6:
                break
    m.load_state_dict(etat)
    print(f"  entraînement adverse : {ep + 1} époques, val = {best:.5f}")
    return m.eval()


def evaluer(nom, sc, Xva, yva, Xte, yte, eot=1, canaux=None):
    torch.manual_seed(0)
    with torch.no_grad():
        tau = tune_tau(sc.score(Xva).numpy(), yva)
        s = sc.score(Xte).numpy()
    propre = metriques(s, yte, tau)
    pannes, sains = Xte[(yte == 1) & (s > tau)], Xte[(yte == 0) & (s <= tau)]
    sains = sains[torch.randperm(len(sains))[:3000]]  # sous-échantillon pour la vitesse
    ligne = dict(defense=nom, propre=propre, evasion={}, fausse_alarme={})
    for eps in EPS:
        with torch.no_grad():
            xa = pgd(sc.score, pannes, eps, -1, eot=eot, canaux=canaux)
            ligne["evasion"][eps] = float((sc.score(xa).numpy() <= tau).mean())
            xa = pgd(sc.score, sains, eps, +1, eot=eot, canaux=canaux)
            ligne["fausse_alarme"][eps] = float((sc.score(xa).numpy() > tau).mean())
    print(f"{nom:28s} F1={propre['F1']:.3f} FPR={propre['FPR']:.4f} | évasion "
          + " ".join(f"{ligne['evasion'][e]:5.1%}" for e in EPS) + " | fausse alarme "
          + " ".join(f"{ligne['fausse_alarme'][e]:5.1%}" for e in EPS))
    return ligne


def main():
    torch.set_grad_enabled(True)
    ck = torch.load(ROOT / "results" / "pi_ae.pt", weights_only=False)
    xmin, denom = ck["xmin"], ck["denom"]
    df = pd.read_csv(ROOT / "data" / "pv_sdm.csv")
    X = df[FEAT].values.astype(np.float32); y = df["label"].values.astype(np.int8)
    n = lambda a: torch.from_numpy(((a - xmin) / denom).astype(np.float32))
    iv, it = ck["idx_val"], ck["idx_te"]
    tr = np.setdiff1d(np.arange(len(df)), np.concatenate([iv, it]))
    Xtr = n(X[tr][y[tr] == 0]); Xva, yva = n(X[iv]), y[iv]; Xte, yte = n(X[it]), y[it]

    base = AE(); base.load_state_dict(ck["state_dict"]); base.eval()
    print(f"ε testés : {EPS} (PGD-{PAS}, attaque adaptative)")
    res = []
    def det(model, w):
        d = DetPoids(model, xmin, denom, w); d.calibrer(Xva); return d
    # torch.no_grad dans evaluer bloquerait les gradients : on le désactive pour pgd
    global pgd
    _pgd = pgd
    def pgd_grad(*a, **k):
        with torch.enable_grad():
            return _pgd(*a, **k)
    pgd = pgd_grad

    res.append(evaluer("D0 référence (w=0,5)", det(base, 0.5), Xva, yva, Xte, yte))
    for w in (1.0, 2.0, 4.0):
        res.append(evaluer(f"D1 poids physique w={w:g}", det(base, w), Xva, yva, Xte, yte))
    adv = entrainer_adverse(Xtr, Xva[yva == 0], xmin, denom)
    torch.save(adv.state_dict(), ROOT / "results" / "pi_ae_adverse.pt")
    res.append(evaluer("D2 entraînement adverse", det(adv, 0.5), Xva, yva, Xte, yte))
    res.append(evaluer("D3 lissage aléatoire (EOT)", Lisse(det(base, 0.5)), Xva, yva, Xte, yte, eot=4))
    best_w = max((r for r in res if r["defense"].startswith("D1")),
                 key=lambda r: r["propre"]["F1"] - r["evasion"][0.02] - r["fausse_alarme"][0.02])
    w = float(best_w["defense"].split("w=")[1])
    res.append(evaluer(f"D4 adverse + physique w={w:g}", det(adv, w), Xva, yva, Xte, yte))

    res.append(evaluer("D5 redondance (V,I seuls)", det(base, 0.5), Xva, yva, Xte, yte, canaux=[0, 1]))
    res.append(evaluer("D5 + physique w=4", det(base, 4.0), Xva, yva, Xte, yte, canaux=[0, 1]))

    (ROOT / "results" / "defenses.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("Écrit : results/defenses.json")


if __name__ == "__main__":
    main()
