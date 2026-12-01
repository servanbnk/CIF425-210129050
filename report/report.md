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
*(To be completed in Checkpoint 3)*

## 5. Training Hyperparameters, Hardware, and Loss Curves
*(To be completed in Checkpoint 3)*

## 6. Evaluation Metrics, Baseline Comparison, and Error Analysis
*(To be completed in Checkpoint 3)*

## 7. Testing with External Out-of-Distribution Data
*(To be completed for Final Submission)*

## 8. Web Application Architecture and Screenshots
*(To be completed for Final Submission)*

## 9. Limitations, Biases, and Data Ethics
*(To be finalized for Final Submission — KVKK anonymization and source-bias mitigation already documented in Section 3.)*
