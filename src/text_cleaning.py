"""
Turkish headline cleaning, normalization, and KVKK anonymization utilities.

Design rationale:
1. Preserve true letter casing for cased encoder models (`dbmdz/bert-base-turkish-cased`),
   because uppercase emphasis (e.g., "ŞOK", "FLAŞ") carries genuine clickbait signal.
2. Eliminate source-specific formatting artifacts discovered during EDA:
   - Twitter URLs (including truncated `https…` and `http://... …` patterns)
   - Retweet headers (`RT @account:`)
   - Curly apostrophes/quotes (`’`, `‘`, `“`, `”`) which strongly correlate with specific
     news outlets (e.g., 66.4% in Diken vs. 5.6% in Limon) and would cause source leakage.
   - Leading/trailing orphan punctuation left behind after URL removal (`-`, `|`, quotes).
3. Protect personal data (KVKK compliance) by stripping `@username` handles, email
   addresses, and Turkish phone numbers.
4. Provide Turkish-aware lowercasing (`İ -> i`, `I -> ı`) exclusively for canonical
   deduplication keys and near-duplicate matching.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Dict, List, Tuple

# Compiled regular expressions for deterministic, fast cleaning
RE_RT_PREFIX = re.compile(r"^\s*RT\s+@\w+\s*:\s*", flags=re.IGNORECASE)
# Removes full URLs plus Twitter's trailing truncation ellipsis (`…` or `...`) right after a URL
RE_URL_WITH_TRUNC = re.compile(
    r"(?:https?://\S+|www\.\S+|pic\.twitter\.com/\S+|bit\.ly/\S+|buff\.ly/\S+)(?:\s*(?:…|\.{3}))?",
    flags=re.IGNORECASE,
)
# Removes broken/truncated URL stubs at the end of tweets (e.g. `https…` or `http…`)
RE_TRUNCATED_SCHEME = re.compile(r"\bhttps?…", flags=re.IGNORECASE)
# PII patterns for KVKK compliance (also strips Turkish apostrophe suffixes on @mentions like "@BBC'nin")
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
RE_MENTION = re.compile(r"(?<!\w)@\w+(?:'[a-zçğıöşüA-ZÇĞİÖŞÜ]+)?")
RE_TR_PHONE = re.compile(r"(?:\+90|0)\s*\(?5\d{2}\)?[\s.-]*\d{3}[\s.-]*\d{2}[\s.-]*\d{2}")
# Source-identifying hashtags that would leak the outlet identity (e.g., #evrenselpazar, #diken)
RE_SOURCE_HASHTAG = re.compile(
    r"#(?:evrensel|diken|limonhaber|spoilerhaber)\w*", flags=re.IGNORECASE
)
# Hashtag marker only (keep the word itself so sentence grammar stays intact)
RE_HASHTAG_SYMBOL = re.compile(r"#(?=\w)")
# Zero-width and control characters
RE_INVISIBLE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
# Repeated whitespace / newlines
RE_WHITESPACE = re.compile(r"\s+")
# Orphan trailing separators left over after URL removal (e.g., "Headline - ")
RE_TRAILING_SEP = re.compile(r"\s*[-–—|:/]+\s*$")
RE_LEADING_SEP = re.compile(r"^\s*[-–—|:]+\s*")
# Canonicalization pattern (keeps Turkish letters and digits only)
RE_NON_ALNUM_TR = re.compile(r"[^0-9a-zçğıöşü\s]+")

QUOTE_TRANSLATION_TABLE = str.maketrans(
    {
        "’": "'",
        "‘": "'",
        "`": "'",
        "´": "'",
        "“": '"',
        "”": '"',
        "«": '"',
        "»": '"',
        "–": "-",
        "—": "-",
        "\u00a0": " ",
    }
)

# Turkish-specific uppercase-to-lowercase mapping before standard .lower()
TURKISH_UPPER_TO_LOWER = str.maketrans(
    {
        "İ": "i",
        "I": "ı",
        "Ş": "ş",
        "Ğ": "ğ",
        "Ü": "ü",
        "Ö": "ö",
        "Ç": "ç",
    }
)


def turkish_lower(text: str) -> str:
    """Lowercase text using Turkish orthographic rules (İ -> i, I -> ı)."""
    return text.translate(TURKISH_UPPER_TO_LOWER).lower()


def strip_wrapping_quotes(text: str) -> str:
    """Remove redundant matching quotes wrapping the entire headline."""
    cleaned = text.strip()
    while len(cleaned) >= 2 and (
        (cleaned[0] == "'" and cleaned[-1] == "'")
        or (cleaned[0] == '"' and cleaned[-1] == '"')
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def clean_headline(text: str) -> str:
    """Apply the full ClickGuard-TR cleaning and normalization pipeline to one headline."""
    if not isinstance(text, str):
        return ""

    # 1. Decode HTML entities (&amp;, &quot;, &lt;, &gt;) and apply Unicode NFC normalization
    s = html.unescape(text)
    s = unicodedata.normalize("NFC", s)
    s = RE_INVISIBLE.sub("", s)

    # 2. Normalize curly apostrophes, smart quotes, dashes, and non-breaking spaces
    s = s.translate(QUOTE_TRANSLATION_TABLE)

    # 3. Strip Retweet prefixes (`RT @account:`)
    s = RE_RT_PREFIX.sub("", s)

    # 4. Strip URLs (and Twitter URL-truncation ellipses attached to URLs)
    s = RE_URL_WITH_TRUNC.sub(" ", s)
    s = RE_TRUNCATED_SCHEME.sub(" ", s)

    # 5. KVKK anonymization: remove emails, phone numbers, and @username handles (+ Turkish suffixes)
    s = RE_EMAIL.sub(" ", s)
    s = RE_TR_PHONE.sub(" ", s)
    s = RE_MENTION.sub(" ", s)

    # 6. Remove source-leaking hashtags (#evrenselpazar, etc.) and strip `#` from content hashtags
    s = RE_SOURCE_HASHTAG.sub(" ", s)
    s = RE_HASHTAG_SYMBOL.sub("", s)

    # 7. Collapse newlines/tabs/multiple spaces and clean orphan boundary artifacts
    s = RE_WHITESPACE.sub(" ", s).strip()
    s = strip_wrapping_quotes(s)
    s = RE_TRAILING_SEP.sub("", s)
    s = RE_LEADING_SEP.sub("", s)
    s = RE_WHITESPACE.sub(" ", s).strip()

    return s


def trace_cleaning_steps(text: str) -> List[Tuple[str, str]]:
    """Return intermediate outputs after each preprocessing step for reporting."""
    steps: List[Tuple[str, str]] = [("raw", text)]

    s = RE_INVISIBLE.sub("", unicodedata.normalize("NFC", html.unescape(text)))
    steps.append(("html_and_unicode_nfc", s))

    s = s.translate(QUOTE_TRANSLATION_TABLE)
    steps.append(("quote_and_typography_norm", s))

    s = RE_RT_PREFIX.sub("", s)
    s = RE_TRUNCATED_SCHEME.sub(" ", RE_URL_WITH_TRUNC.sub(" ", s))
    steps.append(("url_and_rt_removal", RE_WHITESPACE.sub(" ", s).strip()))

    s = RE_MENTION.sub(" ", RE_TR_PHONE.sub(" ", RE_EMAIL.sub(" ", s)))
    s = RE_HASHTAG_SYMBOL.sub("", RE_SOURCE_HASHTAG.sub(" ", s))
    steps.append(("kvkk_pii_and_hashtag_clean", RE_WHITESPACE.sub(" ", s).strip()))

    s = RE_WHITESPACE.sub(" ", s).strip()
    s = strip_wrapping_quotes(s)
    s = RE_LEADING_SEP.sub("", RE_TRAILING_SEP.sub("", s))
    s = RE_WHITESPACE.sub(" ", s).strip()
    steps.append(("boundary_and_whitespace_clean", s))

    steps.append(("canonical_dedup_key", make_canonical_key(s)))
    return steps


def make_canonical_key(text: str) -> str:
    """Create a Turkish-lowercased, punctuation-free key for exact/near-duplicate matching."""
    lowered = turkish_lower(text)
    alnum = RE_NON_ALNUM_TR.sub(" ", lowered)
    return RE_WHITESPACE.sub(" ", alnum).strip()


def tokenize_for_similarity(canonical_text: str) -> Tuple[str, ...]:
    """Split canonical text into deduplicated tokens (length >= 2) for Jaccard matching."""
    return tuple(sorted({tok for tok in canonical_text.split() if len(tok) >= 2}))


def compute_cleaning_diagnostics(raw_series) -> Dict[str, float]:
    """Measure prevalence of formatting artifacts before/after cleaning for EDA."""
    s = raw_series.dropna().astype(str)
    n = max(len(s), 1)
    return {
        "has_url_ratio": round(float(s.str.contains(r"https?://", regex=True).sum() / n), 4),
        "has_curly_apostrophe_ratio": round(float(s.str.contains("’").sum() / n), 4),
        "has_mention_ratio": round(float(s.str.contains(r"@\w+", regex=True).sum() / n), 4),
        "has_hashtag_ratio": round(float(s.str.contains(r"#\w+", regex=True).sum() / n), 4),
        "has_rt_prefix_ratio": round(float(s.str.contains(r"^\s*RT\s+@", regex=True).sum() / n), 4),
        "ends_with_ellipsis_ratio": round(float(s.str.strip().str.endswith("…").sum() / n), 4),
    }
