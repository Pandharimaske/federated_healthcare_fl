# Federated Healthcare — Local vs Global Comparative Study

**Topic:** Comparative Study of Local vs Global Models in Federated Healthcare Systems  
**Dataset:** UCI Heart Disease (Cleveland) — 303 samples, 13 features, binary target  
**Team:** Aayush Bokde · Shubham Dahane · Pandharinath Maske · Pranav Dhebe

---

## Project Structure

```
federated_healthcare_fl/
├── main.py              ← Run this to execute the full pipeline
├── data_pipeline.py     ← Download, preprocess, shard into hospitals
├── models.py            ← LogisticRegression & MLP wrappers
├── federated.py         ← FedAvg simulation (weight averaging)
├── evaluate.py          ← Metrics computation & summary table
├── visualize.py         ← All 5 plots
├── requirements.txt
├── data/                ← Auto-created: raw + processed CSVs
└── plots/               ← Auto-created: all output PNG charts
```

---

## Setup

```bash
cd federated_healthcare_fl
pip install -r requirements.txt
python main.py
```

> Requires Python 3.10+. No GPU needed — everything runs on CPU.

---

## What It Does

### Data Pipeline
- Downloads UCI Heart Disease (Cleveland) automatically
- Binarises target (0 = no disease, 1 = disease)
- Splits into 4 hospital shards in two modes:
  - **IID** — random stratified split (similar distributions)
  - **non-IID** — sorted by age bucket (distributional shift across hospitals)

### Centralized Baseline
- `LogisticRegression` + `MLPClassifier` trained on the full training set
- Upper-bound benchmark for comparison

### Federated Learning (FedAvg)
- Each hospital trains a local `LogisticRegression` on its own shard
- Server collects `coef_` + `intercept_` from all hospitals
- Computes **weighted average** (weight ∝ number of local samples)
- Repeats for 20 communication rounds
- Runs separately for IID and non-IID distributions

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- Per-hospital breakdown
- Global test set evaluation for all models

### Plots Generated
| File | Description |
|------|-------------|
| `grouped_bar_chart.png` | All models × all metrics side-by-side |
| `hospital_accuracy.png` | Per-hospital accuracy vs FedAvg global |
| `convergence_curve.png` | FedAvg accuracy + F1 over 20 rounds |
| `confusion_matrices.png` | Baseline vs IID global vs non-IID global |
| `iid_vs_noniid_f1.png` | F1 comparison: IID vs non-IID, local vs global |

---

## Key Concepts

**FedAvg Weight Aggregation:**
```
global_coef = Σ (n_i / N_total) × coef_i
```
where `n_i` = samples in hospital i, `N_total` = total training samples.

**Non-IID Simulation:**  
Hospitals are sorted by patient age before splitting, so Hospital-1 sees younger patients and Hospital-4 sees older patients — realistic population-level shift.

---

## Expected Findings

- Global FedAvg model should outperform local models for data-sparse hospitals
- Large hospitals may outperform FedAvg locally (enough data to learn well alone)
- Non-IID reduces FedAvg convergence speed vs IID
- F1 degrades more than accuracy under non-IID (class imbalance sensitivity)
