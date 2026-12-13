# UQ-PI-AE Reproducibility Package

Complete reproducibility package for the paper
"Uncertainty-Quantified Physics-Informed TinyML for Reliable Real-Time
Solar PV Diagnostics"

## Files
- `01_make_dataset.py`        - generates the 86,400-sample physics-grounded synthetic PV dataset
- `02_train_eval.py`          - trains and evaluates all 5 models (DT, 1D-CNN, DAE, PI-AE, UQ-PI-AE)
- `03_ablation_lambda.py`     - physics-weight λ ablation
- `04_figures.py`             - regenerates all 7 publication figures from saved score arrays
- `results_main.json`         - all main-experiment results (Tables I-III, V-VI)
- `ablation_lambda.json`      - λ ablation results (Table IV)
- `figures/fig{1..7}*.png|pdf` - the seven figures embedded in the paper

## Reproducing from scratch
```
pip install numpy pandas scipy scikit-learn torch matplotlib
python3 01_make_dataset.py     # ~30 s
python3 02_train_eval.py       # ~3 min on a single CPU core
python3 03_ablation_lambda.py  # ~2 min
python3 04_figures.py          # ~10 s, regenerates all figures
```

All experiments use random seed 0 throughout for bit-exact reproducibility.

## Headline numbers (Section IV of the paper)
- DAE  F1 = 0.651, FPR = 0.0048
- PI-AE F1 = 0.702, FPR = 0.0053
- UQ-PI-AE F1 = 0.702, FPR = 0.0053
  (detection identical to PI-AE by two-channel design; uncertainty channel separate)
- Selective prediction: 0%-20% abstention coverage trade-off curve (Table III)
- Calibration: ECE = 0.044, Brier = 0.030
- Embedded: 2.12 KB flash, 17.4 ms latency @ T=20, 0.60 mJ energy (Cortex-M4 projection)

## Honest disclosures
- Dataset is physics-grounded synthetic, generated from the same five-parameter
  SDM equations the public Kaggle dataset is built around; external dataset
  hosts were unreachable from the controlled compute environment used here.
- Cortex-M4 latency and energy are projected from CPU INT-8 measurements via a
  6.5x scaling factor; not measured on physical hardware.
- INT-8 quantization is implemented as fake-quantization rather than full
  TFLM compile-and-deploy.
