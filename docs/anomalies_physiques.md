# Liste des anomalies réalistes et bornes physiques

**Objectif** : Définir les règles physiques pour filtrer les attaques adversariales (contrôle de plausibilité physique).

## 1. Anomalies réalistes sur un site solaire
*   [ ] Panne d'onduleur (chute de tension à 0)
*   [ ] Capteur de courant défaillant (valeur bloquée)
*   [ ] Mesure falsifiée (injection de données)

## 2. Bornes physiques (à compléter par Jérémie)
*   La puissance (P) ne peut pas être négative la nuit.
*   Le courant (I) ne peut pas dépasser la limite du panneau (ex: 10A).
*   [ ] Ajouter d'autres contraintes liées à la tension (V) et la puissance (P).
