# Projet 02 : Détection d'anomalies énergétiques en IA embarquée

*[English version](README.md)*

Autoencodeur INT-8 pour détecter les pannes d'un site solaire, et évaluation de sa robustesse
face aux attaques adverses (FGSM, PGD).

## Contenu
- `Semaine1_Reproduction_UQ_PI_AE.ipynb` : reproduction de la thèse et premiers essais (Colab).
- `repro/` : paquet de reproduction de la thèse UQ-PI-AE (dataset, entraînement, figures).
- `src/attaques_adverses.py` : évaluation propre et reproductible des attaques et de la défense physique.
- `src/defenses.py` : 5 défenses évaluées contre des attaques adaptatives (+ `src/figure_defenses.py`).
- `notebooks/Semaine4_Defenses.ipynb` : notebook Colab autonome qui refait tout.
- `docs/rapport_defenses.md` : résultats des défenses.
- `docs/question_hypothese_dataset.md` : question de recherche, hypothèses, jeu de données.
- `docs/revue_semaine3.md` : relecture des premiers résultats FGSM et corrections.
- `docs/anomalies_physiques.md` : bornes physiques (à compléter par Jérémie).
- `docs/rapport_attaque_fgsm.md` : résultats FGSM / PGD sur le vrai PI-AE.

## Lancer
```bash
pip install -r requirements.txt
python repro/01_make_dataset.py   # écrit data/pv_sdm.csv
python repro/02_train_eval.py     # entraîne les 5 modèles, sauvegarde results/pi_ae.pt
python src/attaques_adverses.py   # attaques FGSM / PGD, écrit results/attaques_adverses.json
python src/defenses.py            # défenses, écrit results/defenses.json
python src/figure_defenses.py     # figures/defenses_asr_vs_eps.png
```
