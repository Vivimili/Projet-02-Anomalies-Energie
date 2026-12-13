# Étape « Question, hypothèse et jeu de données »

## Question de recherche
Un petit autoencodeur de détection d'anomalies, embarqué en INT-8 sur un site solaire,
peut-il être trompé par une falsification légère des mesures capteurs ? Et un contrôle de
plausibilité physique suffit-il à limiter ce risque sans gêner la détection des vraies pannes ?

## Hypothèses à tester
- **H1 (vulnérabilité)** : une perturbation bornée (epsilon ≤ 0,05 en échelle normalisée) sur
  V, I, G et les températures suffit à cacher une part importante des pannes détectées (évasion)
  ou à déclencher de fausses alarmes.
- **H2 (quantification)** : le passage en INT-8 ne protège pas : les exemples adverses calculés
  sur le modèle flottant restent efficaces sur le modèle INT-8 (transfert).
- **H3 (défense physique)** : des bornes physiques (tension, courant, cohérence I/irradiance)
  rejettent une partie des points falsifiés, surtout pour les fausses alarmes, avec très peu de
  rejets de données saines.
- **H4 (entraînement adverse)** : entraîner avec des exemples FGSM/PGD réduit l'ASR sans faire
  chuter le F1 propre de plus de quelques points.

## Jeu de données
- Simulé par `01_make_dataset.py` (modèle à une diode, MPPT) : 86 400 points, 60 jours au pas d'une minute.
- 7 entrées : `V`, `I`, `G` (irradiance), `T_mod`, `T_amb`, `t_sin`, `t_cos` (heure du jour).
- Étiquettes : 94 % normal ; 6 % pannes (ombrage partiel 1,36 %, déconnexion onduleur 0,71 %,
  dégradation module 3,89 %, pic capteur 0,05 %).
- Découpage stratifié 70 / 15 / 15 (graine 42). L'autoencodeur n'apprend que sur les points sains.

## Modèle d'attaquant retenu
- Il peut modifier les **mesures capteurs** (V, I, G, T_mod, T_amb), pas l'horloge (`t_sin`, `t_cos`).
- Il connaît le modèle (boîte blanche) : c'est le pire cas, celui de la thèse.
- Deux objectifs, mesurés séparément :
  - **évasion** : une panne bien détectée passe sous le seuil (l'attaque la plus grave) ;
  - **fausse alarme** : un point sain passe au-dessus du seuil (déni de service, perte de confiance).
- ASR = part des points visés pour lesquels l'objectif est atteint.

## Ce qui change par rapport aux résultats de la semaine 3
Voir `docs/revue_semaine3.md`. En bref, les chiffres actuels (ASR 26 % → 31 %) viennent d'un
modèle presque pas entraîné et mélangent pannes et points sains : il faut les refaire avec
`src/attaques_adverses.py`.

## Points ouverts pour Jérémie
- Avis sur le jeu de données : les proportions de pannes et le pas d'une minute sont-ils réalistes ?
- Bornes physiques dans `docs/anomalies_physiques.md` (tension maximale de la chaîne, courant de
  court-circuit, puissance crête) : elles remplaceront les bornes apprises sur les données.
