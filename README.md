# ClickGuard-TR: End-to-End Turkish Clickbait & Misleading News Headline Detector

ClickGuard-TR is an end-to-end NLP application built for **CIF425** that detects sensationalist clickbait (*tık tuzağı*) and misleading Turkish news headlines using a fine-tuned **DistilBERTurk** (`dbmdz/distilbert-base-turkish-cased`) transformer model. It helps everyday readers, journalists, and media literacy educators evaluate headline reliability before reading or sharing news online.

---

## Project Status (Checkpoints)
- [x] **Checkpoint 1 (Nov 27, 2026):** Proposal (`PROPOSAL.md`), repository structure, and `README.md` skeleton.
- [x] **Checkpoint 2 (Dec 4, 2026):** Data download script (`data/download_data.py`), Turkish cleaning & KVKK anonymization (`src/text_cleaning.py`), full deduplicated splitting pipeline (`src/data_prep.py`), committed 200-row sample (`data/sample_headlines.csv`), EDA notebook (`notebooks/01_eda_and_data_prep.ipynb`), statistics (`results/data_stats.json`, `results/data_summary.md`), and distribution plots (`results/figures/`).
- [x] **Checkpoint 3 (Dec 11, 2026):** TF-IDF + Logistic Regression baseline (`src/baseline.py`), DistilBERTurk fine-tuning pipeline (`src/train.py`, `notebooks/02_train_and_evaluate.ipynb`), held-out test evaluation & error analysis (`src/evaluate.py`, `results/test_metrics.json`, `results/error_analysis.md`), and training/evaluation plots (`results/figures/`).
- [ ] **Final Submission (Dec 18, 2026):** Working web application (`app/app.py`), out-of-distribution external data test, final report polish (`report/report.md`), and hosted model weights on Hugging Face Hub.

---

## Repository Structure

```text
CIF425-210129050/
├── README.md          # Installation, data preparation, training, evaluation, and app guide
├── PROPOSAL.md        # Checkpoint 1 project proposal
├── requirements.txt   # Pinned Python package versions
├── .gitignore         # Excludes large datasets, model weights (>100MB), and secrets
├── data/              # Data download/preparation scripts and a small sample dataset
├── notebooks/         # Exploratory data analysis and Colab training notebooks
├── src/               # Modular data preparation, baseline, training, and evaluation scripts
├── app/               # End-to-end web application (Gradio / FastAPI)
├── results/           # Evaluation metrics, confusion matrices, and loss curves
└── report/            # Detailed technical report (report.md)
```

---

## 1. Requirements

- **Python Version:** Python 3.10+
- **Training Hardware:** Google Colab (NVIDIA T4 GPU, 16 GB VRAM) or local CUDA GPU
- **Inference / App Hardware:** Any standard laptop CPU (4+ GB RAM; no GPU required to run the application)

---

## 2. Installation

Clone the repository, create a virtual environment, and install the pinned dependencies:

```bash
git clone https://github.com/servanbnk/CIF425-210129050.git
cd CIF425-210129050

# Create and activate virtual environment (Windows)
python -m venv .venv
.venv\Scripts\activate

# Or on Linux / macOS:
# python3 -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 3. Data Preparation

- **Primary Dataset & Licence:** [ClickbaitTR (`clickbaittr/turkish-clickbait-dataset`)](https://github.com/clickbaittr/turkish-clickbait-dataset), licensed under **Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0)**.
- **External Test Set (Final Submission):** 200+ independently collected 2026 Turkish news & fact-check headlines, anonymized in compliance with KVKK.
- **Download & Prepare Data (reproduces `data/processed/{train,val,test}.csv`, `data/sample_headlines.csv`, and `results/data_stats.json`):**
  ```bash
  python src/data_prep.py --output_dir data/processed --seed 42
  ```
- **Dataset Summary (after cleaning, KVKK anonymization, conflict resolution, and exact + near-duplicate removal):**

  | Split | Total | Informative (`0`) | Clickbait (`1`) | Clickbait % | Mean Chars | Mean Words |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
  | **Train (80%)** | 33,785 | 15,675 | 18,110 | 53.60% | 61.3 | 8.2 |
  | **Validation (10%)** | 4,224 | 1,960 | 2,264 | 53.60% | 61.3 | 8.2 |
  | **Test (10%)** | 4,222 | 1,959 | 2,263 | 53.60% | 61.3 | 8.2 |
  | **Total Cleaned** | **42,231** | **19,594** | **22,637** | **53.60%** | **61.31** | **8.18** |

- **Cross-Split Leakage Check:** `0` shared canonical headlines across Train, Validation, and Test splits.
- A balanced 200-row prepared sample is committed at [`data/sample_headlines.csv`](data/sample_headlines.csv), and full stage-by-stage statistics and before/after cleaning examples are saved in [`results/data_summary.md`](results/data_summary.md).

---

## 4. Training

1. **Train and evaluate the TF-IDF + Logistic Regression baseline** (0.90s on CPU):
   ```bash
   python src/baseline.py --data_dir data/processed --results_dir results --seed 42
   ```

2. **Fine-tune DistilBERTurk (`dbmdz/distilbert-base-turkish-cased`) on all 33,785 training headlines** (reproduces Checkpoint 3 metrics using fixed seed `42`):
   ```bash
   python src/train.py \
     --model_name dbmdz/distilbert-base-turkish-cased \
     --data_dir data/processed \
     --model_out_dir models/clickguard_model \
     --results_dir results \
     --epochs 2 \
     --batch_size 64 \
     --eval_batch_size 128 \
     --lr 5e-5 \
     --max_length 48 \
     --unfreeze_last_n 2 \
     --cpu_threads 6 \
     --seed 42
   ```
   *(To run full end-to-end 6-layer fine-tuning on a Google Colab T4 GPU, pass `--unfreeze_last_n -1`; see [`notebooks/02_train_and_evaluate.ipynb`](notebooks/02_train_and_evaluate.ipynb).)*

- **Random Seed:** `42`
- **Trainable Parameters:** `14,767,874 / 68,090,114` (21.7% — top 2 transformer blocks + `pre_classifier` + `classifier` head)
- **Observed Training Time:** `1,764.0s` (`29.4 min` across 2 epochs over all 33,785 training headlines on Intel Core i7-1280P CPU, 6 P-core threads)

---

## 5. Model Weights

- **Local Checkpoint Path (gitignored):** `models/clickguard_model/`
- **Published Weights (Hugging Face Hub):** *Link will be published for Final Submission so the app downloads weights automatically on first launch.*

---

## 6. Evaluation & External Data Testing

To reproduce evaluation metrics, confusion matrices, and error analysis on the held-out test split (`4,222` headlines):

```bash
python src/evaluate.py --model_path models/clickguard_model --test_file data/processed/test.csv --results_dir results --batch_size 128 --max_length 48
```

*(Pass `--external_file data/external/external_test.csv` for Final Submission external evaluation.)*

---

## 7. Running the Application

Start the web interface with a single command (runs on CPU; inference latency measured at `15.19 ms / headline`):

```bash
python app/app.py
```

Then open `http://127.0.0.1:7860` in your browser.

*(Application implementation and screenshot will be added for Final Submission.)*

---

## 8. Results Summary

| Model | Split / Dataset | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF (1–2 grams) + Logistic Regression (Baseline) | In-Domain Test (`n=4,222`) | `0.8657` | `0.8648` | `0.8661` | `0.8653` | `0.9449` |
| Fine-Tuned DistilBERTurk (`distilbert-base-turkish-cased`) | In-Domain Test (`n=4,222`) | **`0.9294`** | **`0.9298`** | **`0.9283`** | **`0.9289`** | **`0.9810`** |
| Fine-Tuned DistilBERTurk (`distilbert-base-turkish-cased`) | External Test Set (2026) | *TBD (Final)* | *TBD* | *TBD* | *TBD* | *TBD* |

- **Gain over Baseline:** **`+0.0636` (+6.36 pts) Macro-F1** and **`+0.0361` ROC-AUC**.
- Detailed training curves, confusion matrices, and error analysis are stored in [`results/error_analysis.md`](results/error_analysis.md) and `results/figures/`.

---

## 9. Credits & AI Tools Declaration

- **Dataset:** [ClickbaitTR (`clickbaittr/turkish-clickbait-dataset`)](https://github.com/clickbaittr/turkish-clickbait-dataset) — licensed under CC-BY-SA-4.0.
- **Pretrained Base Model:** [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased) by MDZ Digital Library team (Schweter, 2020).
- **Frameworks & Libraries:** Hugging Face `transformers`, `datasets`, `PyTorch`, `scikit-learn`, `pandas`, `matplotlib`, `Gradio`.
- **AI Tools Used:**
  - *AI coding assistant used for repository scaffolding, documentation formatting, regex/deduplication pipeline review, and plotting boilerplate. All preprocessing logic, leakage checks, and experimental choices have been verified and are fully understood by the author.*
