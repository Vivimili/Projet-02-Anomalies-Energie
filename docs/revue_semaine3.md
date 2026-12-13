# Revue des résultats de la semaine 3 (FGSM)

Relecture du notebook `Semaine1_Reproduction_UQ_PI_AE.ipynb` et de `docs/rapport_attaque_fgsm.md`.
Le travail est bien lancé, mais quatre problèmes faussent les chiffres actuels.

1. **Le modèle attaqué n'est presque pas entraîné.** La boucle fait 5 pas sur tout le jeu
   d'un coup (pas de mini-lots) : la perte reste vers 0,29 et le F1 vers 0,18, alors que le
   PI-AE de `02_train_eval.py` atteint F1 = 0,67. On attaque donc un modèle qui ne détecte
   presque rien. → Entraînement en mini-lots avec arrêt précoce.
2. **L'ASR mélange tout.** Il est calculé sur les 100 premières lignes (presque toutes saines)
   comme « part signalée en anomalie ». Ça mesure des fausses alarmes, pas des pannes cachées.
   → Deux ASR séparés : évasion (sur les pannes détectées) et fausse alarme (sur les sains).
3. **Fuite de données dans la normalisation** (déjà signalée par Jérémie) : min/max calculés
   sur tout le jeu, test compris. → Min/max sur les seuls points sains d'entraînement.
4. **Le filtre physique ne peut rien rejeter.** Avec epsilon = 0,05 en échelle 0-1, la tension
   ne devient jamais négative, d'où « 0 rejeté ». → Bornes en unités réelles + cohérence
   courant/irradiance.

Autres points : l'attaque modifie aussi `t_sin`/`t_cos` (l'heure), ce qu'un attaquant capteur
ne contrôle pas ; les scripts `01_…04_` du zip `UQ_PI_AE_Repro_.zip` ne sont pas dans le dépôt,
donc personne ne peut refaire les résultats sans le zip.

Tout est corrigé dans `src/attaques_adverses.py` (FGSM + PGD, plusieurs epsilon, INT-8 par
transfert, filtre physique). Test rapide sur un petit jeu synthétique : le script tourne de bout
en bout ; les chiffres réels restent à produire sur `data/pv_sdm.csv`.
