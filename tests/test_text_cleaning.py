"""Unit tests for Turkish headline cleaning, KVKK anonymization, and canonicalization."""

from src.text_cleaning import clean_headline, make_canonical_key, turkish_lower


def test_turkish_lower_handles_dotted_and_dotless_i():
    assert turkish_lower("İSTANBUL'DA IŞIKLAR") == "istanbul'da ışıklar"
    assert turkish_lower("ÇĞÖŞÜ") == "çğöşü"


def test_clean_headline_strips_url_and_twitter_truncation_ellipsis():
    raw = "CHP’den ‘FETÖ’nün seçmen ayağı’nı soran Bahçeli’ye: Gidicisiniz http://www.diken.com.tr/foo/ …"
    expected = "CHP'den 'FETÖ'nün seçmen ayağı'nı soran Bahçeli'ye: Gidicisiniz"
    assert clean_headline(raw) == expected


def test_clean_headline_strips_rt_prefix_and_kvkk_pii():
    raw = "RT @evrenselgzt: İletişim için test@example.com veya 0532 123 45 67 @kullanici'nin haberi https://t.co/abc"
    cleaned = clean_headline(raw)
    assert "@" not in cleaned
    assert "test@example.com" not in cleaned
    assert "0532" not in cleaned
    assert "'nin" not in cleaned
    assert "https://" not in cleaned


def test_clean_headline_strips_source_leaking_hashtags_but_keeps_content_words():
    raw = "#SONDAKİKA #evrenselpazar Yeni karar açıklandı! #ekonomi https://t.co/xyz"
    cleaned = clean_headline(raw)
    assert "evrenselpazar" not in cleaned.lower()
    assert "SONDAKİKA" in cleaned
    assert "ekonomi" in cleaned
    assert "#" not in cleaned


def test_canonical_key_matches_case_and_quote_variants():
    a = make_canonical_key("İSTANBUL’DA SON DAKİKA!")
    b = make_canonical_key("İstanbul'da son dakika")
    assert a == b
