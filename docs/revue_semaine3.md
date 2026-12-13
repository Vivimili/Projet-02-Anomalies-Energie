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
ne contrôle pas.

5. **Ce n'était pas le bon détecteur.** Le vrai PI-AE note chaque point avec l'erreur *max* sur
   les capteurs + le résidu physique, pas la MSE moyenne. Les notebooks attaquaient un autre modèle.

Le paquet `UQ_PI_AE_Repro_` est maintenant dans `repro/` (chemins corrigés). Il reproduit
exactement la thèse (F1 = 0,702) et sauvegarde le PI-AE. `src/attaques_adverses.py` attaque ce
vrai détecteur. Nouveaux résultats : `docs/rapport_attaque_fgsm.md`.

Note : sur Colab le PI-AE donnait F1 = 0,669 au lieu de 0,702. L'écart vient probablement de la
version de PyTorch. Ici (PyTorch 2.15, CPU), on retrouve 0,702.
