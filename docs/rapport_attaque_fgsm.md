# Rapport d'attaque FGSM (Semaine 3)

## Contexte
Attaque FGSM (Fast Gradient Sign Method) réalisée sur le modèle flottant UQ-PI-AE pour évaluer sa robustesse.

## Outils utilisés
- Bibliothèque : Adversarial Robustness Toolbox (ART) v1.20.1
- Framework : PyTorch

## Résultats
- Erreur de reconstruction (Données saines) : 0.24201
- Erreur de reconstruction (Données attaquées) : 0.28151
- **Augmentation de l'erreur : +16.32%**

## Conclusion
Le modèle est vulnérable à l'attaque FGSM. Même un bruit imperceptible (epsilon=0.05) suffit à tromper l'autoencodeur et à augmenter significativement son erreur de reconstruction.
