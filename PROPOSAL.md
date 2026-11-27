# CIF425 Term Project Proposal (Checkpoint 1)

**Student Number:** `210129050`  
**Repository:** `CIF425-210129050`

## 1. Project Title
**ClickGuard-TR: End-to-End Turkish Clickbait and Misleading News Headline Detector**

## 2. Problem Statement and Motivation
Digital journalism and social media feeds in Turkey are heavily saturated with sensationalist, exaggerated, and misleading headlines ("clickbait" / *tık tuzağı*) designed to exploit curiosity gaps and drive ad revenue at the expense of accurate information. Readers frequently waste time on low-quality or fabricated articles, while genuine journalism loses visibility. Furthermore, misleading headlines often act as the primary vector for online misinformation when users share articles based solely on headlines without reading the body text.

Simple keyword or punctuation heuristics (such as checking for exclamation marks or phrases like *"Şok!"* or *"Bakın ne oldu"*) fail because modern clickbait uses subtle syntactic patterns, unresolved pronouns, forward-referencing demonstratives (*"Bu yöntemi deneyenler..."*, *"Ünlü isimden beklenmedik karar"*), and emotional framing. A pretrained transformer language model fine-tuned on Turkish news and social media headlines can capture contextual semantics, pragmatic framing, and syntactic patterns to accurately distinguish informative journalism from clickbait and misleading headlines.

## 3. Target Audience (Who Would Use the App)
- **Everyday News Readers & Social Media Users:** Individuals who want to quickly verify whether a dramatic headline or shared news link is genuinely informative or sensationalist clickbait before clicking or sharing.
- **Journalists, Editors & Media Literacy Educators:** Newsroom editors checking headline drafts for unintentional sensationalism, and educators demonstrating linguistic patterns of clickbait and misinformation.
- **Content Moderators & Aggregators:** News aggregation platforms wishing to filter or flag low-quality clickbait sources automatically.

## 4. Data Sources and Licensing
To ensure rich linguistic coverage and rigorous evaluation, the project uses publicly available datasets for training/validation/in-domain testing, and a completely separate external dataset collected from different sources and time periods for out-of-distribution evaluation:

1. **Primary Training & Adaptation Sources:**
   - **`batubayk/TR-News` (Hugging Face Hub — MIT License):** Public Turkish news dataset containing news articles, headlines (`title`), abstracts (`content`), sources, and topic tags across major Turkish news outlets.
   - **Turkish Clickbait & Sensationalist Headline Collection + Weak-Supervision & Manual Verification:** We construct a balanced dataset (~4,000–6,000 Turkish headlines) by combining verified factual news headlines from `batubayk/TR-News` and `denizzhansahin/100K-Turkish-News` (CC BY 4.0) with clickbait/sensationalist headlines collected and curated from Turkish tabloid/entertainment portals and clickbait corpora, followed by manual verification and quality filtering.
   - **Data Preparation & Relabeling Pipeline:** Raw headlines and article leads will be cleaned, normalized (handling Turkish diacritics `ç, ğ, ı, ö, ş, ü`, HTML entities, and agency prefixes like `DHA`, `AA`, `İHA`), deduplicated using both exact and near-duplicate fuzzy matching (Jaccard/character n-gram similarity) to prevent train/test data leakage, and categorized into binary credibility labels:
     - `0 - Informative / Factual Headline` (Objective summary of the news event)
     - `1 - Clickbait / Sensationalist & Misleading Headline` (Curiosity-gap, withheld information, exaggerated or deceptive framing)

2. **External Test Dataset (Out-of-Distribution Evaluation):**
   - A separate evaluation set of **200+ recent (2026) Turkish headlines** collected independently from distinct online outlets, digital tabloids, and verified fact-checking platforms (*Teyit.org* / *Doğruluk Payı* claim headlines and independent regional portals) not present in the training distribution.
   - All collected samples will be strictly anonymized in compliance with **KVKK** (removing personal private names, phone numbers, social media handles, or contact details).

## 5. Planned Model and Training Approach
- **Model Architecture:** **Encoder-only Transformer** — specifically **`dbmdz/bert-base-turkish-cased`** (BERTurk) and/or **`dbmdz/distilbert-base-turkish-cased`** (DistilBERTurk).
- **Why an Encoder Model:** Sequence classification requires bidirectional self-attention over the entire headline (and optional lead/summary context) to detect forward-referencing pronouns and semantic omissions typical of clickbait. BERTurk is pretrained on 35GB of Turkish text and handles agglutinative Turkish morphology accurately via WordPiece tokenization.
- **Training Strategy:**
  - **Baseline Model:** TF-IDF + Logistic Regression / Linear SVM baseline to establish a clear statistical benchmark.
  - **Fine-Tuning:** Full fine-tuning (and comparison with parameter-efficient LoRA / classification head tuning) of BERTurk using PyTorch and Hugging Face `transformers`, optimizing Cross-Entropy Loss with AdamW, linear warmup with cosine learning rate decay, and early stopping on validation Macro-F1.
  - **Explainability / Confidence:** Outputting calibrated class probabilities and token-level attention/saliency highlights so users can see *which phrases* triggered the clickbait/misleading prediction.

## 6. Planned Application
- **Application Type:** Interactive Web Application built with **Gradio** (or **FastAPI + HTML/CSS frontend**), runnable locally on CPU with a single command (`python app/app.py`).
- **Core Features:**
  1. **Single Headline & Article Lead Analyzer:** Users paste a Turkish news headline (and optional short snippet) to receive an instant classification (`Informative` vs. `Clickbait / Misleading`), a confidence score gauge, and highlighted trigger tokens.
  2. **Batch Headline Triage:** Allows users to test multiple headlines at once and export results.
  3. **Built-in Example Gallery:** Pre-loaded real-world examples from the external test set demonstrating both clear detections and challenging edge cases.
