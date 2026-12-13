# Adversarial Robustness of an Embedded Physics-Informed Anomaly Detector for Solar PV

*[Version française](README.fr.md)*

**TL;DR** — A tiny (1.8k-parameter, INT-8) physics-informed autoencoder detects faults on a solar PV
site with F1 = 0.72. An attacker who perturbs the sensor readings by about the size of measurement
noise can **hide 28 % of detected faults** and **trigger false alarms on 53 % of healthy samples**.
INT-8 quantization gives no protection, and model-level defenses barely help. What works is a
**system-level defense**: an independent, authenticated weather sensor combined with a stronger
physics term cuts hidden faults to **11 %** and false alarms to **14 %**, while *improving* clean
detection (F1 0.724 → 0.765).

![Attack success rate vs. ε for each defense](figures/defenses_asr_vs_eps_en.png)

## Why it matters
Solar plants increasingly run TinyML anomaly detectors at the edge (inverters, data loggers).
These devices sit on exposed networks and their sensor streams can be spoofed. If an attacker can
silently hide a failing module, or flood operators with false alarms, the detector becomes a
liability. This project measures that risk on a realistic embedded model and tests which defenses
actually hold up against an **adaptive** attacker.

## Threat model

```mermaid
flowchart LR
    subgraph Site["PV site"]
        PV["PV string"] --> INV["Inverter<br/>V, I"]
        MET["Weather station<br/>G, T_mod, T_amb"]
    end
    INV --> MCU["Edge MCU<br/>PI-AE (INT-8)<br/>+ physics residual"]
    MET --> MCU
    MCU --> OPS["Operator alerts"]
    ATK(["Attacker<br/>(white-box)"]) -. "falsifies readings<br/>‖δ‖∞ ≤ ε" .-> INV
    ATK -. "D0–D4: also controls" .-> MET
```

- **Knowledge**: white-box (architecture, weights, threshold, defense). Worst case.
- **Capability**: adds a bounded perturbation (L∞ ≤ ε) to sensor channels V, I, G, T_mod, T_amb.
  The clock features cannot be modified. ε = 0.01 ≈ 0.36 V, 0.08 A, 10 W/m², 0.6 °C.
- **Goals**: *evasion* (push a detected fault below the threshold) and *false alarm* (push a
  healthy sample above it). Both are measured separately.

## Detector
Reproduction of the UQ-PI-AE paper ("Uncertainty-Quantified Physics-Informed TinyML for Reliable
Real-Time Solar PV Diagnostics"): a 7-32-16-8 autoencoder trained on healthy data only, plus a
**single-diode-model physics residual** in the anomaly score. Reproduced exactly: **F1 = 0.702,
FPR = 0.0053**, 2.1 KB flash, INT-8. Dataset: 86,400 one-minute samples (60 days) simulated from the
five-parameter single-diode model, 6 % faults (partial shading, inverter disconnection, module
degradation, sensor spike).

## Results

**Attacks on the undefended detector** (PGD-20, test set):

| ε | Hidden faults (evasion) | Induced false alarms |
|---|---|---|
| 0.005 | 5 % | 2 % |
| 0.01 | 15 % | 6 % |
| 0.02 | 28 % | 53 % |
| 0.05 | 55 % | 100 % |

- **Subtle faults are easiest to hide**: module degradation reaches 72 % evasion at ε = 0.05,
  while inverter disconnections (current ≈ 0) are never hidden.
- **INT-8 quantization does not help**: identical success rates, both white-box and transferred.

**Defenses, all evaluated against adaptive PGD-20** (EOT for the randomized defense), ε = 0.02:

| Defense | Clean F1 | Evasion | False alarm |
|---|---|---|---|
| D0 Baseline PI-AE | 0.724 | 28 % | 53 % |
| D1 Stronger physics term (w = 4) | 0.765 | 23 % | 65 % |
| D2 Adversarial training | 0.717 | 29 % | 38 % |
| D3 Randomized smoothing | 0.726 | 27 % | 49 % |
| D5 Sensor redundancy (attacker controls V, I only) | 0.724 | 16 % | 4 % |
| **D5 + physics term (w = 4)** | **0.765** | **11 %** | **14 %** |

**Takeaway:** when the attacker controls every sensor, they can forge physically consistent
readings, so model-level defenses gain only a few points. Once irradiance and temperature come from
an independent, authenticated source, the physics residual pins V and I to trusted measurements.
The cost on the MCU is close to zero: the residual is a closed-form equation with no learned
parameters. **Robustness in embedded AI comes from system architecture, not from the network alone.**

Results were re-run end-to-end in Google Colab with a different PyTorch version. The numbers move by
a few points, but the conclusions are the same (see [docs/rapport_defenses.md](docs/rapport_defenses.md)).

## Reproduce

```bash
pip install -r requirements.txt
python repro/01_make_dataset.py   # ~5 s   -> data/pv_sdm.csv
python repro/02_train_eval.py     # ~1 min -> trains 5 models, saves results/pi_ae.pt
python src/attaques_adverses.py   # ~10 s  -> FGSM / PGD attacks
python src/defenses.py            # ~1 min -> 5 defenses vs adaptive attacks
python src/figure_defenses.py --en
```

Or open [`notebooks/Semaine4_Defenses.ipynb`](notebooks/Semaine4_Defenses.ipynb) in Google Colab
and run all cells (self-contained, CPU only, ~5 min).

## Repository layout

| Path | Content |
|---|---|
| `repro/` | Reproducibility package of the UQ-PI-AE paper (dataset generator, training, figures) |
| `src/attaques_adverses.py` | FGSM / PGD attacks on the real detector score, INT-8, per-fault analysis |
| `src/defenses.py` | Five defenses evaluated against adaptive attacks |
| `notebooks/Semaine4_Defenses.ipynb` | Self-contained Colab notebook running the full pipeline |
| `Semaine1_Reproduction_UQ_PI_AE.ipynb` | Week 1 exploration notebook (Colab) |
| `docs/` | Research question and hypotheses, attack report, defense report, physical bounds (in French) |

## Limitations and next steps
- Synthetic data from the single-diode model (as in the original paper); validation on a real
  PV dataset is the next step.
- Point-wise attacks. A real attacker must stay consistent over time, so a temporal-consistency
  defense is still to be tested.
- INT-8 is fake-quantized in PyTorch. Next: deploy on an ESP32 / Cortex-M MCU and measure the real
  latency and memory cost of the defenses.

## Author
Vicentia ([@Vivimili](https://github.com/Vivimili)) and Jérémie (PV physics and physical bounds).
Licensed under MIT.
