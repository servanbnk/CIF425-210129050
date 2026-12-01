# Checkpoint 2 — Data Preparation Statistics Summary

## 1. Pipeline Filtering & Deduplication Log

| Stage | Rows Remaining | Rows Removed | Notes |
| :--- | ---: | ---: | :--- |
| 0. Raw combined CSVs | 54,828 | 0 | 4 ClickbaitTR files (diken, evrensel, limon, spoiler) |
| 1. Drop missing/null text | 48,060 | 6,768 | All 6,768 missing rows came from blank trailing lines in evrensel_non-clickbait.csv |
| 2. Drop conversational Twitter @replies | 47,626 | 434 | Removed direct follower replies (421 in limon, 13 in evrensel) that are not news headlines |
| 3. Clean & filter short/noisy (<15 chars or <3 words) | 47,369 | 257 | Removed URL-only tweets, fragments, and non-headline stubs |
| 4. Remove cross-class label conflicts | 47,340 | 29 | Dropped ambiguous headlines appearing in both clickbait and non-clickbait sources |
| 5. Exact deduplication (Turkish-aware canonical key) | 42,874 | 4,466 | Case/punctuation-insensitive Turkish matching (İ->i, I->ı) |
| 6. Near-duplicate removal (Jaccard >= 0.85) | 42,231 | 643 | Prevents re-shared / slightly edited variants from leaking across splits |

## 2. Final Split Sizes & Class Balance

| Split | Total | Informative (0) | Clickbait (1) | Clickbait Ratio |
| :--- | ---: | ---: | ---: | ---: |
| Train | 33,785 | 15,675 | 18,110 | 53.60% |
| Val | 4,224 | 1,960 | 2,264 | 53.60% |
| Test | 4,222 | 1,959 | 2,263 | 53.60% |

## 3. Headline Length Statistics (Cleaned Dataset)

| Subset | Char Mean | Char Median | Char P95 | Char Max | Word Mean | Word Median | Word P95 | Word Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All Cleaned | 61.31 | 58 | 100 | 281 | 8.18 | 8 | 14 | 39 |
| Informative (0) | 71.2 | 70 | 115 | 281 | 9.36 | 9 | 15 | 39 |
| Clickbait (1) | 52.75 | 50 | 90 | 254 | 7.16 | 7 | 12 | 30 |

## 4. Cross-Split Leakage Verification

- Train ∩ Validation canonical overlap: **0**
- Train ∩ Test canonical overlap: **0**
- Validation ∩ Test canonical overlap: **0**

## 5. Before / After Cleaning Examples

### Curly quotes + Diken URL truncation ellipsis (`diken`, label=`informative`)
- **Before:** `CHP’den ‘FETÖ’nün seçmen ayağı’nı soran Bahçeli’ye: Gidicisiniz http://www.diken.com.tr/chpden-fetonun-secmen-ayagini-soran-bahceliye-gidicisiniz/ …`
- **After:** `CHP'den 'FETÖ'nün seçmen ayağı'nı soran Bahçeli'ye: Gidicisiniz`

### Retweet prefix + @mention (KVKK) + truncated https… (`evrensel`, label=`informative`)
- **Before:** `RT @evrenselgzt: HDP’yi sosyal medyada takip eden öğrencilere 5 yıl hapis istemiyle dava açıldı
https://t.co/m1kfLb2iLl`
- **After:** `HDP'yi sosyal medyada takip eden öğrencilere 5 yıl hapis istemiyle dava açıldı`

### Hashtags + multiple Twitter short URLs (`limon`, label=`clickbait`)
- **Before:** `#Türkiyeyleİlgili ABD Elçiliği Şişli Ağaoğlu Sokak ve Mecidiyeköy bölgesi için #terör uyarısı yaptı. https://t.co/EnZl6AbRHM`
- **After:** `Türkiyeyleİlgili ABD Elçiliği Şişli Ağaoğlu Sokak ve Mecidiyeköy bölgesi için terör uyarısı yaptı.`

### Wrapping quotes + trailing dash + short URL (`spoiler`, label=`clickbait`)
- **Before:** `Başbakan, bedelli askerliğe ilişkin açıklamada bulundu - http://www.ekomonitor.com.tr/manset/basbakan-bedelli-askerlige-iliskin-aciklamada-bulundu/ … `
- **After:** `Başbakan, bedelli askerliğe ilişkin açıklamada bulundu`
