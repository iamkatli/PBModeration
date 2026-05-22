# **T2.3HD – Automated Content Moderation & Fact‑Checking (Partisan Ensemble)**

This repository implements **Task 2.3HD**, an automated content‑moderation and fact‑checking system built using a **Partisan Ensemble Strategy**.  
The system trains two separate DistilBERT models—one on Democratic statements and one on Republican statements—and then combines their predictions through **soft‑voting averaging**.

The goal: evaluate **fairness**, **bias**, and **error asymmetry** across political groups.

---

## **Project Structure**

```
.
├── T2.3HD_prepare_data.ipynb
├── T2.3HD_ensemble_v3.ipynb
├── processed_data/          # auto‑generated
├── model_left/              # auto‑generated (ignored)
├── model_right/             # auto‑generated (ignored)
├── results_left/            # auto‑generated (ignored)
├── results_right/           # auto‑generated (ignored)
└── ensemble_audit_report.json
```

The following directories are **not tracked** in Git (see `.gitignore`):

- `model_left/`
- `model_right/`
- `results_left/`
- `results_right/`

These contain large model checkpoints and training artifacts that should be generated locally.

---

## **1. Data Preparation**

Run the notebook:

```
T2.3HD_prepare_data.ipynb
```

This notebook:

- Loads the **Kaggle LIAR dataset**
- Converts 6‑class labels → binary labels  
  - 0 = true / mostly‑true / half‑true  
  - 1 = false / misleading / extremely false
- Splits test data into:
  - **Democratic statements** → `test_left.json`
  - **Republican statements** → `test_right.json`
- Saves all processed JSON files into `processed_data/`

To learn more about this step:  
**Data preparation details**

---

## **2. Training the Partisan Expert Models**

Run:

```
T2.3HD_ensemble_v3.ipynb
```

This notebook:

- Splits the training set into:
  - `train_left.json` (Democratic statements)
  - `train_right.json` (Republican statements)
- Fine‑tunes **two DistilBERT models**:
  - Left Expert → `model_left/`
  - Right Expert → `model_right/`
- Saves training logs into:
  - `results_left/`
  - `results_right/`

These directories are ignored by Git because they are large and auto‑generated.

To explore the training logic:  
**Model training explanation**

---

## **3. Ensemble Inference & Fairness Audit**

The ensemble uses **soft‑voting**:

- Each expert outputs probabilities  
- The system averages them  
- The final class = argmax of the averaged distribution

The notebook evaluates:

- Accuracy  
- F1‑Score  
- False Negative Rate (FNR)  
- False Positive Rate (FPR)

Results are saved to:

```
ensemble_audit_report.json
```

To dive deeper into the ensemble method:  
**Explain ensemble soft voting**

---

## **4. Regenerating Models Locally**

Because model directories are ignored, users must regenerate them:

```
1. Run T2.3HD_prepare_data.ipynb
2. Run T2.3HD_ensemble_v3.ipynb
```

This will recreate:

- `processed_data/`
- `model_left/`
- `model_right/`
- `results_left/`
- `results_right/`

---

## **5. Requirements**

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

---

## **6. Why Models Are Not Included**

The model directories are large (hundreds of MB) and auto‑generated.  
They are excluded via `.gitignore`:

```
model_left/
model_right/
results_left/
results_right/
```
