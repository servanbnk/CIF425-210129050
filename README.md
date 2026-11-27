# ClickGuard-TR: End-to-End Turkish Clickbait & Misleading News Headline Detector

ClickGuard-TR is an end-to-end NLP application built for **CIF425** that detects sensationalist clickbait (*tık tuzağı*) and misleading Turkish news headlines using a fine-tuned **BERTurk** (`dbmdz/bert-base-turkish-cased`) transformer model. It helps everyday readers, journalists, and media literacy educators evaluate headline reliability before reading or sharing news online.

---

## Project Status (Checkpoints)
- [x] **Checkpoint 1 (Nov 27, 2026):** Proposal (`PROPOSAL.md`), repository structure, and `README.md` skeleton.
- [ ] **Checkpoint 2 (Dec 4, 2026):** Data collection, cleaning, deduplication scripts (`src/data_prep.py`), data sample (`data/sample/`), and dataset statistics.
- [ ] **Checkpoint 3 (Dec 11, 2026):** Baseline and BERTurk fine-tuning pipeline (`src/train.py`, `notebooks/`), and first test split evaluation metrics (`results/`).
- [ ] **Final Submission (Dec 18, 2026):** Working web application (`app/app.py`), out-of-distribution external data test, full report (`report/report.md`), and hosted model weights.

---

## Repository Structure

```text
CIF425-<student_number>/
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
git clone https://github.com/<your-github-username>/CIF425-<student_number>.git
cd CIF425-<student_number>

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

- **Data Sources & Licences:** Public Turkish news and clickbait headline datasets (CC BY 4.0 / MIT) combined with an independently collected external evaluation dataset of 2026 Turkish news headlines anonymized under KVKK. (Full details in `PROPOSAL.md` and `report/report.md`).
- **Download and Prepare Data:**
  ```bash
  python src/data_prep.py --output_dir data/processed
  ```
- A small sample of the prepared dataset is committed in `data/sample_headlines.csv` (Checkpoint 2).

---

## 4. Training

To reproduce model training from scratch using the fixed random seed (`--seed 42`):

```bash
python src/train.py --model_name dbmdz/bert-base-turkish-cased --epochs 4 --batch_size 32 --lr 2e-5 --seed 42
```

- **Random Seed:** `42`
- **Observed Training Time:** *To be updated in Checkpoint 3*
- Alternatively, see `notebooks/train_berturk.ipynb` for the interactive Colab training notebook.

---

## 5. Model Weights

- **Published Weights (Hugging Face Hub):** *Link will be added in Checkpoint 3 / Final Submission*
- The web application and evaluation script automatically download and cache the fine-tuned weights from the Hugging Face Hub on first run.

---

## 6. Evaluation & External Data Testing

To reproduce evaluation metrics on both the in-domain test split and the external out-of-distribution dataset:

```bash
python src/evaluate.py --model_path <hf-hub-id-or-local-path> --test_file data/processed/test.csv --external_file data/external/external_test.csv
```

---

## 7. Running the Application

Start the web interface with a single command (runs on CPU):

```bash
python app/app.py
```

Then open `http://127.0.0.1:7860` in your browser.

*(Application screenshot will be added for Final Submission)*

---

## 8. Results Summary

| Model | Split / Dataset | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| TF-IDF + Logistic Regression (Baseline) | In-Domain Test | *TBD (CP3)* | *TBD* | *TBD* | *TBD* |
| Fine-Tuned BERTurk (`bert-base-turkish-cased`) | In-Domain Test | *TBD (CP3)* | *TBD* | *TBD* | *TBD* |
| Fine-Tuned BERTurk (`bert-base-turkish-cased`) | External Test Set | *TBD (Final)* | *TBD* | *TBD* | *TBD* |

---

## 9. Credits & AI Tools Declaration

- **Pretrained Base Model:** [`dbmdz/bert-base-turkish-cased`](https://huggingface.co/dbmdz/bert-base-turkish-cased) by MDZ Digital Library team ( Schweter, 2020).
- **Frameworks & Libraries:** Hugging Face `transformers`, `datasets`, `PyTorch`, `scikit-learn`, `Gradio`.
- **AI Tools Used:**
  - *AI coding assistant used for initial repository scaffolding, formatting `PROPOSAL.md` and `README.md` documentation templates. All data pipelines, experimental designs, and model code are verified and explained by the author.*
