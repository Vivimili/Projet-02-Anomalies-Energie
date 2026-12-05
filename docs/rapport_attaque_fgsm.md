# Rapport d'attaque FGSM (Semaine 3)

## Contexte
Attaque FGSM (Fast Gradient Sign Method) réalisée sur le modèle flottant UQ-PI-AE pour évaluer sa robustesse.

## Outils utilisés
- Bibliothèque : Adversarial Robustness Toolbox (ART) v1.20.1
- Framework : PyTorch

## Résultats

- Seuil optimal (validation) : 0.2606
- Erreur moyenne (Données saines) : 0.21187
- Erreur moyenne (Données attaquées) : 0.24962
- **Augmentation de l'erreur : +17.8%**
- ASR avant attaque : 26.0%
- **ASR après attaque : 31.0%**
## Conclusion
Le modèle est vulnérable à l'attaque FGSM. Même un bruit imperceptible (epsilon=0.05) suffit à tromper l'autoencodeur et à augmenter significativement son erreur de reconstruction.
Un modèle a été entraîné avec des exemples attaqués (FGSM). L'ASR est passé de 43% (modèle normal) à 30% (modèle adverse). Cette défense est efficace mais nécessite plus d'époques pour être optimale.
