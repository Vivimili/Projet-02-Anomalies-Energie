# Rapport de défenses (semaine 4)

Toutes les défenses sont attaquées par un **PGD-20 adaptatif** : l'attaquant connaît la défense
et optimise contre elle (EOT pour le lissage aléatoire). Sinon les chiffres seraient trop optimistes.
ε = 0,005 / 0,01 / 0,02 / 0,05 en échelle normalisée (0,01 ≈ 0,36 V, 0,08 A, 10 W/m²).

| Défense | F1 propre | FPR | Évasion (ε croissant) | Fausse alarme (ε croissant) |
|---|---|---|---|---|
| D0 référence PI-AE (w = 0,5) | 0,724 | 0,0037 | 5 / 15 / 28 / 55 % | 1 / 5 / 53 / 100 % |
| D1 poids physique w = 1 | 0,741 | 0,0014 | 5 / 15 / 26 / 54 % | 1 / 3 / 44 / 100 % |
| D1 poids physique w = 2 | 0,751 | 0,0009 | 6 / 11 / 24 / 55 % | 0 / 3 / 54 / 100 % |
| D1 poids physique w = 4 | 0,765 | 0,0011 | 4 / 9 / 23 / 55 % | 1 / 9 / 65 / 100 % |
| D2 entraînement adverse | 0,717 | 0,0032 | 10 / 16 / 29 / 56 % | 1 / 4 / 38 / 100 % |
| D3 lissage aléatoire | 0,726 | 0,0030 | 8 / 13 / 27 / 56 % | 1 / 5 / 49 / 100 % |
| D4 adverse + physique w = 1 | 0,733 | 0,0025 | 7 / 16 / 28 / 58 % | 1 / 3 / 47 / 100 % |
| D5 redondance (attaquant sur V, I seuls) | 0,724 | 0,0037 | 3 / 6 / 16 / 33 % | 0 / 1 / 4 / 99 % |
| **D5 + physique w = 4** | **0,765** | **0,0011** | **3 / 5 / 11 / 32 %** | **0 / 1 / 14 / 92 %** |

![ASR selon epsilon](../figures/defenses_asr_vs_eps.png)

## Ce qu'on en retient
- **Défenses « modèle » (D1 à D4) : gains faibles.** Quand l'attaquant contrôle tous les
  capteurs, il peut fabriquer des mesures cohérentes avec la physique : renforcer le poids
  physique, l'entraînement adverse ou le lissage ne gagnent que quelques points. L'entraînement
  adverse réduit les fausses alarmes (53 → 38 %) mais rend l'évasion un peu plus facile.
- **Défense « système » (D5) : gain net.** Si l'irradiance et les températures viennent d'une
  station indépendante et authentifiée (l'attaquant ne compromet que l'onduleur), le résidu du
  modèle à une diode lie V et I aux mesures fiables. Avec w = 4, l'évasion passe de 28 % à 11 %
  et les fausses alarmes de 53 % à 14 % à ε = 0,02, tout en **améliorant** la détection propre
  (F1 0,724 → 0,765, FPR divisé par 3).
- **Message pour l'IA embarquée** : la robustesse vient surtout de l'architecture (sources de
  mesure redondantes et authentifiées + contrainte physique), pas du réseau seul. Le coût
  embarqué est quasi nul : le résidu physique est une formule fermée, sans paramètre à apprendre.

## Limites
- Données simulées (modèle à une diode), comme dans la thèse.
- Attaque point par point ; un attaquant réel devrait rester cohérent dans le temps, ce qui est
  plus dur pour lui : une défense temporelle reste à tester.
- Les bornes physiques de Jérémie (`docs/anomalies_physiques.md`) ne sont pas encore intégrées.

## Reproduire
`python src/defenses.py && python src/figure_defenses.py` (environ 1 minute sur CPU), ou le
notebook `notebooks/Semaine4_Defenses.ipynb` dans Colab.

## Vérification dans Google Colab (13 déc. 2026)
Le notebook `notebooks/Semaine4_Defenses.ipynb` a été exécuté de bout en bout dans Colab.
La version de PyTorch de Colab donne un PI-AE légèrement différent (F1 = 0,669 au lieu de 0,702
dans la thèse, et 0,697 avec la normalisation figée sur la validation). Les conclusions restent
les mêmes :

| Défense (Colab) | F1 | Évasion ε = 0,02 | Fausse alarme ε = 0,02 |
|---|---|---|---|
| D0 référence | 0,697 | 27,7 % | 48,6 % |
| D1 poids physique w = 4 | 0,754 | 26,2 % | 55,0 % |
| D2 entraînement adverse | 0,718 | 28,4 % | 42,9 % |
| D5 redondance | 0,697 | 17,2 % | 3,0 % |
| **D5 + physique w = 4** | **0,754** | **14,1 %** | **8,8 %** |
