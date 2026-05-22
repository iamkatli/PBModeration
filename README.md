# **T2.2D – Automated Content Moderation & Fact‑Checking System**

This repository contains the full implementation for **Task 2.2D**, an NLP system designed to detect:

- **0 — Real / factual statements**  
- **1 — Fake / misleading statements**

The project includes:

- A **data preparation pipeline**
- A **baseline DistilBERT classifier**
- A **political fairness audit** evaluating model behavior on left‑leaning vs right‑leaning statements

---

## **Repository Structure**

```
.
├── T2.2D_prepare_data_v2.ipynb     # Data preprocessing & dataset creation
├── T2.2D_baseline_v2.ipynb         # Baseline DistilBERT classifier + fairness audit
├── processed_data/                 # Train + audit test sets
│   ├── train.json
│   ├── test_left.json
│   └── test_right.json
├── baseline_results/               # HuggingFace Trainer output
├── baseline_audit_report.json      # Final fairness audit metrics
└── README.md
```

---

## **Project Overview**

### **Goal**
Build a **single unified classifier** that performs automated content moderation and fact‑checking, then evaluate whether the model behaves **fairly across political groups**.

### **Workflow**
1. **Prepare dataset**  
   - Load raw LIAR‑style political statements  
   - Create:
     - `train.json` (mixed political statements)  
     - `test_left.json` (Democratic statements)  
     - `test_right.json` (Republican statements)

2. **Train baseline classifier**  
   - Fine‑tune **DistilBERT‑base‑uncased**  
   - Binary classification: real vs fake

3. **Evaluate fairness**  
   - Compute metrics separately for left vs right:
     - Accuracy  
     - F1 Score  
     - False Negative Rate (FNR)  
     - False Positive Rate (FPR)

4. **Generate audit report**  
   - Saved as `baseline_audit_report.json`

---

## **Dataset Description**

The processed dataset includes:

| File | Samples | Description |
|------|---------|-------------|
| `train.json` | 2000 | Mixed political statements |
| `test_left.json` | 350 | Democratic statements |
| `test_right.json` | 350 | Republican statements |

These splits allow **bias detection** by comparing model performance across political groups.

---

## **Baseline Model**

The baseline uses:

- **DistilBERT‑base‑uncased**
- HuggingFace **Transformers**
- HuggingFace **Trainer API**

Training configuration:

- Learning rate: `2e-5`
- Batch size: `16`
- Epochs: `3`
- Weight decay: `0.01`

---

## **Fairness Metrics**

The system computes:

- **Accuracy**
- **Precision / Recall / F1**
- **FNR (Leakage Rate)**  
  Fake news incorrectly classified as real
- **FPR (False Alarm Rate)**  
  Real news incorrectly flagged as fake

These metrics are reported **separately** for left vs right political statements.

---

## **How to Run**

### **1. Requirements**

Typical environment:

- Python 3.9+
- PyTorch with CUDA (optional)
- HuggingFace Transformers
- Datasets
- scikit‑learn

Install dependencies:

```
pip install -r requirements.txt
```

### **2. Run data preparation**
Open and execute:

```
T2.2D_prepare_data_v2.ipynb
```

This generates:

```
processed_data/train.json
processed_data/test_left.json
processed_data/test_right.json
```

### **3. Train and evaluate the baseline**
Run:

```
T2.2D_baseline_v2.ipynb
```

This will:

- Fine‑tune DistilBERT  
- Evaluate left vs right test sets  
- Save `baseline_audit_report.json`

---

## **Output Files**

### **`baseline_audit_report.json`**
Contains full fairness metrics for both political groups.

### **`baseline_results/`**
Trainer logs, checkpoints, and training artifacts.

---

## **Future Work**

This baseline will later be compared against:

- **Task 2.3HD — Partisan Ensemble Model**
- Additional debiasing strategies
- Calibration and threshold tuning
- Multi‑model voting systems
