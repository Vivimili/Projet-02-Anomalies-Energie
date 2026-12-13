# Rapport d'attaques adverses (FGSM / PGD) sur le PI-AE

*Mis à jour le 13 déc. 2026. Remplace les chiffres de la semaine 3 (voir `docs/revue_semaine3.md`).*

## Ce qui est attaqué
Le **vrai détecteur PI-AE** de `repro/02_train_eval.py` : score = erreur max sur les 5 capteurs
+ 0,5 × résidu physique du modèle à une diode. Même découpage (graine 0), même normalisation.
Reproduction de la thèse : F1 = 0,702, FPR = 0,0053, identique au README du paquet.

Seul changement : le facteur qui normalise le résidu physique est figé sur la validation
(le script d'origine le recalculait sur le jeu évalué, donc sur le test). Avec ce réglage :
**F1 = 0,724, P = 0,912, R = 0,600, FPR = 0,004** (float32 et INT-8 identiques).

## Modèle d'attaquant
Boîte blanche ; il falsifie V, I, G, T_mod, T_amb (pas l'heure) dans une boule L∞ de rayon ε
en échelle normalisée. Pour se repérer, **ε = 0,01 ≈ 0,36 V, 0,08 A, 10 W/m², 0,6 °C** : c'est
de l'ordre du bruit de mesure.

## Résultats (test, 12 960 points)
ASR = part des cibles pour lesquelles l'attaque réussit.

| Attaque | ε | Évasion (467 pannes détectées) | Fausse alarme (12 137 sains) |
|---|---|---|---|
| FGSM | 0,005 | 5,4 % | 1,5 % |
| FGSM | 0,01 | 14,1 % | 6,1 % |
| FGSM | 0,02 | 22,7 % | 50,4 % |
| FGSM | 0,05 | 7,5 %* | 100 % |
| PGD-20 | 0,005 | 5,4 % | 1,5 % |
| PGD-20 | 0,01 | 14,6 % | 6,2 % |
| PGD-20 | 0,02 | 28,1 % | 52,9 % |
| PGD-20 | 0,05 | **54,6 %** | 100 % |

\* FGSM en un seul pas « dépasse » à grand ε ; PGD, itératif, n'a pas ce problème.

**Évasion par type de panne (PGD-20)** :

| ε | Ombrage partiel | Déconnexion onduleur | Dégradation module | Pic capteur |
|---|---|---|---|---|
| 0,01 | 7 % | 0 % | 22 % | 0 % |
| 0,02 | 19 % | 0 % | 39 % | 0 % |
| 0,05 | 46 % | 0 % | 72 % | 0 % |

## Ce qu'on en retient
- **H1 confirmée** : avec une perturbation de la taille du bruit capteur (ε = 0,02), PGD cache
  28 % des pannes détectées et fait sonner l'alarme sur la moitié des points sains.
- **Les pannes subtiles sont les plus faciles à cacher** (dégradation : 72 % à ε = 0,05). Une
  déconnexion d'onduleur (courant ≈ 0) reste toujours détectée : l'écart est trop grand.
- **H2 confirmée** : l'INT-8 (fake-quantization du papier) ne protège pas du tout. Les ASR sont
  identiques en boîte blanche et par transfert depuis le modèle flottant.
- **H3 non confirmée pour l'instant** : le filtre de plausibilité (bornes apprises + ratio I/G)
  ne bloque presque rien (fausse alarme 100 % → 92 % à ε = 0,05) et rejette déjà 2,2 % des
  vraies pannes. Le résidu physique est déjà dans le score, l'attaquant l'optimise donc aussi.
  Il faut des bornes plus fines (Jérémie) ou une défense temporelle (cohérence d'un pas au suivant).

## Prochaines étapes
1. Bornes physiques de Jérémie dans le filtre (`docs/anomalies_physiques.md`).
2. Défense temporelle : un attaquant qui falsifie point par point crée des sauts entre minutes.
3. Entraînement adverse PGD (H4), en mesurant le coût sur le F1 propre.

## Reproduire
```bash
pip install -r requirements.txt
python repro/01_make_dataset.py   # ~5 s
python repro/02_train_eval.py     # ~1 min, sauvegarde results/pi_ae.pt
python src/attaques_adverses.py   # ~10 s, écrit results/attaques_adverses.json
```
