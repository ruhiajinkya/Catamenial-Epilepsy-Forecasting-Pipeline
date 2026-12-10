# Catamenial Seizure Detection & Longitudinal Cycle-Phase Forecasting

A dual pipeline computational framework for studying **catamenial epilepsy** seizure clustering linked to menstrual hormone fluctuations across both multimodal epoch detection and causal multi-day seizure forecasting.

Because publicly available datasets rarely unify continuous electroencephalography (EEG), longitudinal hormone measurements, and multi cycle seizure logs within the same cohort, this repository pairs controlled multimodal detection benchmarks with a longitudinal virtual patient forecasting simulation.

---

## Repository Structure

```text
├── catamenial_seizure_pipeline.py   # Multimodal EEG + hormone seizure detection pipeline
├── simulate_catamenial_patients.py  # Longitudinal 60-patient x 12-cycle forecasting simulation
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules for datasets, caches, and local outputs
├── LICENSE                          # MIT License
└── sim_out/                         # Generated simulation outputs & metrics (gitignored by default)
    ├── forecast_results.csv
    └── simulated_patient_days.csv
```

---

## Overview of Pipelines

### 1. Multimodal Seizure Detection (`catamenial_seizure_pipeline.py`)
Evaluates gradient boosted decision trees (`HistGradientBoostingClassifier`) on 30-second EEG epochs from the **Bonn EEG dataset** paired with menstrual hormone distributions from **OpenNeuro `ds005360`** using chronological train/test splits:
* **Pairing Regimes:**
  * `pairing=null`: Negative-control pairing with no planted catamenial alignment.
  * `pairing=simulated_catamenial`: Planted perimenstrual hormonal relationship.
* **Feature Sets:** `eeg_only`, `hormone_only`, and `eeg_plus_hormone`.

### 2. Longitudinal Seizure Forecasting (`simulate_catamenial_patients.py`)
Simulates **60 virtual patients across 12 menstrual cycles** (~1 year of daily records) using PCHIP-interpolated daily estradiol (`E2`) and progesterone (`P4`) curves anchored to `ds005360`, noisy weekly hormone draws (every 7 days), and three planted seizure patterns:
* **`C1`:** Perimenstrual progesterone-withdrawal vulnerability
* **`C2`:** Periovulatory estradiol-surge vulnerability
* **`none`:** Non-hormonal baseline control

Models are evaluated using **embargoed per-patient chronological splits** (first 80% train / embargo buffer / final 20% test) with strictly causal features computed on or before day $d$ across six feature ablations:
1. `cycle_only`
2. `history_only`
3. `history+cycle`
4. `history+cycle+hormones`
5. `history+cycle+patient_phase_rate`
6. `all`

---

## Key Results Summary

### Detection Benchmark (`catamenial_seizure_pipeline.py`)
| Feature Set | `pairing=null` PR AUC | `pairing=simulated_catamenial` PR AUC |
| :--- | :---: | :---: |
| No-skill baseline | 0.250 | 0.333 |
| `hormone_only` | 0.273 | 0.428 |
| `eeg_only` | 0.998 | 0.997 |
| `eeg_plus_hormone` | 0.998 | 0.997 |

### Forecasting Benchmark (`sim_out/forecast_results.csv`, Baseline = `0.204`)
| Feature Variant | AUROC | PR AUC | Event Sensitivity | Time in Warning | AUROC (`C1`) | AUROC (`C2`) | AUROC (`none`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `history+cycle+patient_phase_rate` | 0.726 | **0.475** | **0.623** | 0.261 | 0.709 | 0.745 | 0.678 |
| `all` | **0.729** | 0.470 | 0.621 | 0.259 | **0.709** | **0.747** | 0.673 |
| `history+cycle` | 0.698 | 0.429 | 0.601 | 0.266 | 0.669 | 0.703 | **0.679** |
| `history+cycle+hormones` | 0.699 | 0.422 | 0.613 | 0.273 | 0.668 | 0.706 | 0.673 |
| `history_only` | 0.689 | 0.406 | 0.609 | 0.273 | 0.651 | 0.697 | 0.664 |
| `cycle_only` | 0.548 | 0.233 | 0.401 | 0.251 | 0.543 | 0.556 | 0.536 |

---

## Getting Started

### Prerequisites
* Python 3.9+
* Install dependencies:
```bash
pip install -r requirements.txt
```

### Data Setup
1. **Bonn EEG Dataset:** Place the Bonn EEG text/signal files in your local data directory (excluded from Git via `.gitignore`).
2. **OpenNeuro `ds005360`:** Download the menstrual cycle hormone dataset from [OpenNeuro `ds005360`](https://openneuro.org/datasets/ds005360) and pass its path via CLI arguments if not using the default location.

### Running the Pipelines
```bash
# Run multimodal detection pipeline
python catamenial_seizure_pipeline.py
python catamenial_seizure_pipeline.py --bonn data/bonn --hormones data/ds005360 --pairing null --out results_null.json
python catamenial_seizure_pipeline.py --bonn data/bonn --hormones data/ds005360 --pairing simulated_catamenial --out results_sim.json

# Run longitudinal patient forecasting simulation
python simulate_catamenial_patients.py --hhs-root data/ds005360 --out-dir sim_out
```

---

## Future Work
Future work will validate this forecasting framework on real-world longitudinal clinical datasets that combine continuous EEG recordings, menstrual cycle diaries, and hormone tracking within the same patients.

## License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
