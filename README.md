# Projet 02 : Détection d'anomalies énergétiques en IA embarquée

Autoencodeur INT-8 pour détecter les pannes d'un site solaire, et évaluation de sa robustesse
face aux attaques adverses (FGSM, PGD).

## Contenu
- `Semaine1_Reproduction_UQ_PI_AE.ipynb` : reproduction de la thèse et premiers essais (Colab).
- `src/attaques_adverses.py` : évaluation propre et reproductible des attaques et de la défense physique.
- `docs/question_hypothese_dataset.md` : question de recherche, hypothèses, jeu de données.
- `docs/revue_semaine3.md` : relecture des premiers résultats FGSM et corrections.
- `docs/anomalies_physiques.md` : bornes physiques (à compléter par Jérémie).
- `docs/rapport_attaque_fgsm.md` : premier rapport FGSM (à mettre à jour).

## Lancer
```bash
pip install -r requirements.txt
python 01_make_dataset.py          # depuis UQ_PI_AE_Repro_.zip, écrit data/pv_sdm.csv
python src/attaques_adverses.py --csv data/pv_sdm.csv --out results/
```
