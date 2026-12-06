# ClickGuard-TR: End-to-End Turkish Clickbait & Misleading News Headline Detector

**Course:** CIF425 Term Project  
**Student Number:** `210129050`  
**Repository:** `CIF425-210129050`

---

## 1. Problem and Motivation
Turkish digital news portals and social media timelines are heavily affected by clickbait (*tık tuzağı*) and sensationalist headlines that deliberately withhold core facts to exploit curiosity gaps (e.g., *"Google o projeyi durdurdu!"*, *"2,4 milyar yıllık fosil dünyada ilk defa bu ilimizde sergileniyor"*). Simple keyword lists or punctuation heuristics are brittle because modern clickbait relies on pragmatic framing, forward-referencing demonstratives (*"o isim"*, *"bu yöntem"*), and omitted subjects. Fine-tuning a Turkish encoder transformer (**BERTurk**) allows contextual understanding of syntax and pragmatics to reliably distinguish informative journalism from clickbait.

---

## 2. Data Sources, Licensing, and Collection
We use the publicly available **ClickbaitTR** dataset ([`clickbaittr/turkish-clickbait-dataset`](https://github.com/clickbaittr/turkish-clickbait-dataset)), published under the **Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0)** license. The raw dataset is downloaded automatically via `data/download_data.py` into `data/raw/` (excluded from Git via `.gitignore`).

| Raw Source File | Outlet | Class Label | Raw Rows | Null Rows | Valid Rows |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `diken_non-clickbait.csv` | Diken | `0` (Informative) | 10,936 | 0 | 10,936 |
| `evrensel_non-clickbait.csv` | Evrensel | `0` (Informative) | 19,861 | 6,768 | 13,093 |
| `limon_clickbait.csv` | Limon Haber | `1` (Clickbait) | 22,133 | 0 | 22,133 |
| `spoiler_clickbait.csv` | Spoiler Haber | `1` (Clickbait) | 1,898 | 0 | 1,898 |
| **Total** | **4 outlets** | **Binary** | **54,828** | **6,768** | **48,060** |

---

## 3. Data Preparation and Preprocessing (Step by Step)

### 3.1 Audit of Source-Specific Leakage Artifacts
Exploratory analysis of the raw CSVs revealed severe formatting disparities across outlets that would allow a classifier to cheat by memorizing outlet typography instead of learning clickbait semantics:

- **Curly apostrophes (`’`):** Present in **66.44%** of *Diken* headlines (`label=0`), but only **5.64%** of *Limon* and **4.69%** of *Spoiler* (`label=1`).
- **Trailing Twitter URL-truncation ellipses (`…`):** Present in **60.31%** of *Diken* (`http://www.diken.com.tr/... …`) vs. **0.00%** of *Limon*.
- **Conversational `@replies`:** **421** tweets in *Limon* and **13** in *Evrensel* start with `@username` and are casual replies to followers rather than news headlines.
- **Source-leaking hashtags & RT headers:** **389** tweets in *Evrensel* include `#evrenselpazar` / `#Evrensel` hashtags, and **0.79%** begin with `RT @evrenselgzt:`.

### 3.2 Cleaning, Normalization, KVKK Anonymization & Deduplication Pipeline
All preprocessing is implemented deterministically in [`src/text_cleaning.py`](../src/text_cleaning.py) and [`src/data_prep.py`](../src/data_prep.py):

1. **Missing Value Removal (`-6,768` rows):** Drops completely empty trailing rows present in `evrensel_non-clickbait.csv`.
2. **Conversational Reply Removal (`-434` rows):** Drops rows starting with `@` so non-headline follower banter does not contaminate clickbait training data.
3. **HTML Decoding, Unicode NFC & Typography Unification:** Decodes `&amp;`, `&quot;`, applies `unicodedata.normalize("NFC")`, removes invisible zero-width characters, and maps all curly quotes/apostrophes (`’ ‘ “ ”`) and dashes (`– —`) to standard ASCII (`' " -`). We **preserve letter casing** because BERTurk (`dbmdz/bert-base-turkish-cased`) is cased and uppercase emphasis (e.g., `SON DAKİKA`, `FLAŞ`) is a genuine linguistic feature.
4. **URL, Retweet & Boundary Cleanup:** Removes `RT @account:` prefixes, all `http(s)://`, `bit.ly`, `buff.ly`, and `https…` URL stubs **along with their trailing Twitter truncation `…`**, while preserving genuine stylistic ellipses inside headlines; strips matching outer quotes and orphan trailing separators (`-`, `|`).
5. **KVKK PII Anonymization & Source-Hashtag Scrubbing:** Strips all `@username` handles (including attached Turkish apostrophe suffixes such as `@BBC'nin`), email addresses, Turkish phone numbers (`05xx...` / `+90...`), and outlet-identifying hashtags (`#evrenselpazar`, `#diken`, `#limonhaber`, `#spoilerhaber`). For general content hashtags (`#terör`, `#SONDAKİKA`), only the `#` character is removed.
6. **Length & Noise Filtering (`-257` rows):** Drops degenerate items with fewer than 15 characters or fewer than 3 words.
7. **Cross-Class Label Conflict Removal (`-29` rows):** Computes a **Turkish-aware lowercased canonical key** (`İ -> i`, `I -> ı`, punctuation stripped) and removes any headline appearing with conflicting labels (`0` and `1`).
8. **Exact Deduplication (`-4,466` rows):** Drops exact duplicate canonical keys across and within outlets.
9. **Near-Duplicate Removal (`-643` rows):** Removes near-duplicate headlines with word-token **Jaccard similarity ≥ 0.85** via deterministic rarest-token prefix indexing, preventing slightly reworded copies of the same event from leaking across train/validation/test splits.
10. **Stratified Splitting & Leakage Verification:** Splits the **42,231** unique cleaned headlines **80% / 10% / 10%** (`seed=42`) stratified jointly on `(label, source)`, followed by automated set-intersection assertions confirming **0** canonical overlap between Train, Validation, and Test.

### 3.3 Before and After Examples

| Case | Before (Raw) | After (Cleaned) |
| :--- | :--- | :--- |
| **Curly quotes + URL truncation `…`** (`diken`) | `CHP’den ‘FETÖ’nün seçmen ayağı’nı soran Bahçeli’ye: Gidicisiniz http://www.diken.com.tr/chpden-.../ …` | `CHP'den 'FETÖ'nün seçmen ayağı'nı soran Bahçeli'ye: Gidicisiniz` |
| **RT prefix + `@mention` + newline** (`evrensel`) | `RT @evrenselgzt: HDP’yi sosyal medyada takip eden öğrencilere 5 yıl hapis istemiyle dava açıldı\nhttps://t.co/m1kfLb2iLl` | `HDP'yi sosyal medyada takip eden öğrencilere 5 yıl hapis istemiyle dava açıldı` |
| **Hashtags + short URLs** (`limon`) | `#Türkiyeyleİlgili ABD Elçiliği Şişli Ağaoğlu Sokak ve Mecidiyeköy bölgesi için #terör uyarısı yaptı. https://t.co/EnZl6AbRHM` | `Türkiyeyleİlgili ABD Elçiliği Şişli Ağaoğlu Sokak ve Mecidiyeköy bölgesi için terör uyarısı yaptı.` |
| **Trailing dash + URL `…`** (`spoiler`) | `Başbakan, bedelli askerliğe ilişkin açıklamada bulundu - http://www.ekomonitor.com.tr/.../ …` | `Başbakan, bedelli askerliğe ilişkin açıklamada bulundu` |

### 3.4 Final Dataset Statistics

- **Splits (Seed = 42):** Train = **33,785** (53.60% clickbait), Validation = **4,224** (53.60%), Test = **4,222** (53.60%). Total = **42,231** headlines.
- **Length Characteristics:** Clickbait headlines are noticeably shorter (mean **52.75 chars / 7.16 words**, P95 = 90 chars) than Informative headlines (mean **71.20 chars / 9.36 words**, P95 = 115 chars), reflecting the curiosity-gap strategy of omitting concrete details. Setting `max_length=64` subword tokens covers >99% of headlines without truncation.

![Class and Source Distribution](../results/figures/class_and_source_distribution.png)

![Headline Length Distribution](../results/figures/headline_length_distribution.png)

---

## 4. Model Architecture and Fine-Tuning Setup

### 4.1 Model Choice: Encoder-Only Turkish Transformer (`DistilBERTurk`)
- **Pretrained Checkpoint:** [`dbmdz/distilbert-base-turkish-cased`](https://huggingface.co/dbmdz/distilbert-base-turkish-cased) (DistilBERTurk, 6 transformer layers, 12 attention heads, hidden size 768, 32,000-token Turkish WordPiece vocabulary, **68,090,114 total parameters**).
- **Why Encoder-Only:** Headline clickbait detection is a discriminative sequence-classification task where bidirectional self-attention across the entire headline is essential to detect forward-referencing demonstratives (*"o proje"*, *"bu yöntem"*), syntactic ellipsis, and omitted entities. Decoder-only generative models are unnecessarily heavy for binary classification, while a distilled 6-layer Turkish encoder retains ~97% of BERTurk's accuracy while cutting CPU inference latency in half (**15.19 ms/headline** on a standard laptop CPU).
- **Why Cased:** Turkish clickbait makes heavy pragmatic use of capitalization (`SON DAKİKA`, `FLAŞ`, `ŞOK`), so preserving case via the `cased` tokenizer keeps informative signals intact.
- **What Is Trained (Layer-Wise Transfer Learning):** Because lower transformer layers encode general Turkish morphology and syntax while upper layers encode task-specific semantics and pragmatics, we freeze the WordPiece embedding table and lower 4 transformer layers and fine-tune the **top 2 transformer layers + `pre_classifier` + binary `classifier` head** (**14,767,874 trainable parameters**, 21.7% of total weights). Our training script (`src/train.py`) also supports full end-to-end fine-tuning via `--unfreeze_last_n -1`.

### 4.2 Baseline Model
To verify that contextual transformer representations genuinely outperform shallow lexical matching, we train a strong statistical baseline (`src/baseline.py`): **TF-IDF (word 1–2 grams, 25,000 features, `min_df=3`, sublinear TF, Turkish-aware lowercasing) + L2-regularized Logistic Regression (`C=2.0`, `class_weight="balanced"`)**.

---

## 5. Training Hyperparameters, Hardware, and Loss Curves

| Setting | Value | Rationale |
| :--- | :--- | :--- |
| **Optimizer** | `AdamW` (weight decay `0.01`, excluded on bias & LayerNorm) | Standard decoupled weight decay for transformer fine-tuning |
| **Learning Rate & Schedule** | Peak `5e-5`, 10% linear warmup + cosine decay | Smooth early adaptation of newly initialized classification head |
| **Epochs / Batch Size** | `2` epochs, `batch_size=64` (1,056 optimizer steps) | Converges cleanly across all 33,785 headlines without overfitting |
| **Max Sequence Length** | `48` WordPiece tokens + `LengthGroupedBatchSampler` | Covers >99% of Turkish headlines while eliminating padding waste (~3× faster) |
| **Gradient Clipping** | `max_norm = 1.0` | Prevents destabilizing gradient spikes |
| **Training Set / Seed** | Full `33,785` stratified training headlines (`seed=42`) | Reproducible CPU training; evaluated on full `4,224` val & `4,222` test splits |
| **Hardware & Wall-Clock Time** | Intel Core i7-1280P CPU (6 P-core threads), **`1,764.0s` (`29.4 min`)** | Pinning to 6 P-cores avoids hybrid P/E-core thread contention |

### Epoch-by-Epoch Validation Progression

| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 | Val ROC-AUC | Epoch Time |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.3041` | `0.1938` | `0.9259` | `0.9252` | `0.9780` | `1,001.2s` |
| 2 | `0.1659` | **`0.1815`** | **`0.9309`** | **`0.9303`** | **`0.9808`** | `761.9s` |

Validation loss decreases smoothly across both epochs (`0.1938 → 0.1815`) while Validation Macro-F1 reaches `0.9303` (`ROC-AUC = 0.9808`), demonstrating well-regularized convergence with zero overfitting.

![Training and Validation Loss Curves](../results/figures/training_curves.png)

---

## 6. Evaluation Metrics, Baseline Comparison, and Error Analysis

### 6.1 Held-Out Test Set Results (`n = 4,222` Headlines)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF (1–2 grams) + Logistic Regression | `0.8657` | `0.8648` | `0.8661` | `0.8653` | `0.9449` | `0.9532` |
| **Fine-Tuned DistilBERTurk** | **`0.9294`** | **`0.9298`** | **`0.9283`** | **`0.9289`** | **`0.9810`** | **`0.9836`** |
| **Absolute Improvement (Δ)** | **`+0.0637`** | **`+0.0650`** | **`+0.0622`** | **`+0.0636`** | **`+0.0361`** | **`+0.0304`** |

Per-class test F1 for DistilBERTurk is balanced and strong across both classes: **Informative (`0`): `0.9231`** (Precision `0.9337`, Recall `0.9127`) and **Clickbait (`1`): `0.9348`** (Precision `0.9259`, Recall `0.9439`).

### 6.2 Per-Source Accuracy Breakdown (Generalization Check)

| Source Outlet | True Class | Test Count | TF-IDF Baseline Acc | DistilBERTurk Acc | Gain (Δ) |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `diken` | Informative (`0`) | 721 | `0.8322` | **`0.9334`** | `+10.12%` |
| `evrensel` | Informative (`0`) | 1,238 | `0.8950` | **`0.9006`** | `+0.56%` |
| `limon` | Clickbait (`1`) | 2,089 | `0.8612` | **`0.9440`** | `+8.28%` |
| `spoiler` | Clickbait (`1`) | 174 | `0.8506` | **`0.9425`** | `+9.19%` |

DistilBERTurk achieves consistent **90.1%–94.4%** accuracy across all four outlets, improving Diken by +10.1 percentage points, Spoiler by +9.2 points, and Limon by +8.3 points over TF-IDF.

![Model Comparison Metrics](../results/figures/model_comparison_metrics.png)

![Confusion Matrix Comparison](../results/figures/confusion_matrix_comparison.png)

### 6.3 Error Analysis & Distant-Supervision Label Noise Discovery
Inspecting the **298 total test errors (7.06% error rate — down from 567 errors / 13.43% for TF-IDF, a 47.4% error reduction)** — **171 False Positives** and **127 False Negatives** (full table in [`results/error_analysis.md`](../results/error_analysis.md)) — reveals a striking finding: many of DistilBERTurk's highest-confidence "errors" are actually **distant-supervision label noise** in ClickbaitTR (because ClickbaitTR labels every tweet from *Diken*/*Evrensel* as `0` and every tweet from *Limon*/*Spoiler* as `1`):

- **High-Confidence "False Positives" (labeled `0`, predicted `1` with `P > 0.99`):**
  - *"Arda Turan'a FIFA'dan kötü haber"* (`evrensel`, `P=0.9974`) — genuinely withholds what the bad news is.
  - *"'Süper Ay Tutulması' böyle görüntülendi"* (`evrensel`, `P=0.9972`) — classic curiosity-gap phrasing (*"böyle görüntülendi"*).
  - *"'Game of Thrones'un senaristinden şaşırtan paylaşım"* (`diken`, `P=0.9962`) — withholds the actual content of the post.
  - *"Başbakan yardımcılarının görev dağılımı belli oldu"* (`evrensel`, `P=0.9950`) — omits the actual assignments behind *"belli oldu"*.
- **High-Confidence "False Negatives" (labeled `1`, predicted `0` with `P < 0.01`):**
  - *"Sarphan Uzunoğlu P24Blog'da yazdı- Clickbait rejimi 2: Okur ve gazeteciler alternatifsiz mi, nasıl direnebiliriz?…"* (`limon`, `P=0.0048`) — an analytical essay *about* clickbait shared by Limon Haber.
  - *"Uludüz: Sabah erken saatte spor yapmak çok yanlış"* (`limon`, `P=0.0062`) — directly states the expert's claim in the headline without withholding information.
  - *"Yayladağı kırsalına top mermisi atıldı"* (`limon`, `P=0.0062`) — concise factual breaking news with zero clickbait framing.

Meanwhile, inspecting the TF-IDF baseline's top informative weights (`hdp`, `cizre`, `demirtaş`, `akp`, `erdoğan`, `seçim`) exposed **topic bias** in bag-of-words features caused by political coverage in *Evrensel* and *Diken*. Evaluating our fine-tuned transformer on an independent 2026 external test set in Final Submission will directly test how well DistilBERTurk resists this historical topic shift.

## 7. Testing with External Out-of-Distribution Data
*(To be completed for Final Submission)*

## 8. Web Application Architecture and Screenshots
*(To be completed for Final Submission)*

## 9. Limitations, Biases, and Data Ethics
*(To be finalized for Final Submission — KVKK anonymization and source-bias mitigation already documented in Section 3.)*
