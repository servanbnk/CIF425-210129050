# Error Analysis — Fine-Tuned Transformer (Test Split)

- Total Test Samples: **4,222**
- Total Errors: **298** (7.06%)
- False Positives (Informative predicted as Clickbait): **171**
- False Negatives (Clickbait predicted as Informative): **127**

## Top Confident False Positives (True = Informative `0`, Predicted = Clickbait `1`)

| P(Clickbait) | Source | Headline |
| ---: | :--- | :--- |
| 0.9974 | `evrensel` | Arda Turan'a FIFA'dan kötü haber |
| 0.9972 | `evrensel` | 'Süper Ay Tutulması' böyle görüntülendi |
| 0.9962 | `diken` | 'Game of Thrones'un senaristinden şaşırtan paylaşım |
| 0.9961 | `diken` | Selin vurduğu Ordu'da son durum... |
| 0.9950 | `evrensel` | Başbakan yardımcılarının görev dağılımı belli oldu |
| 0.9946 | `evrensel` | Barcelonalı Arda Turan ilk pozunu verdi |
| 0.9937 | `evrensel` | KPSS sonuçları açıklandı |
| 0.9934 | `evrensel` | Erdoğan'dan koalisyonla ilgili açıklama |

## Top Confident False Negatives (True = Clickbait `1`, Predicted = Informative `0`)

| P(Clickbait) | Source | Headline |
| ---: | :--- | :--- |
| 0.0040 | `limon` | İsmail Saymaz: Dört parti seçim ittifakı için anlaştı; iki isim üzerinde duruluyor |
| 0.0048 | `limon` | Sarphan Uzunoğlu P24Blog'da yazdı- Clickbait rejimi 2: Okur ve gazeteciler alternatifsiz mi, nasıl direnebiliriz?… |
| 0.0062 | `limon` | Uludüz: Sabah erken saatte spor yapmak çok yanlış |
| 0.0062 | `limon` | Yayladağı kırsalına top mermisi atıldı |
| 0.0066 | `limon` | Sibel Turnagöl: Hizmetçim beni dövüyor |
| 0.0094 | `limon` | Erdoğan 'Sakal için istifa ettim' demişti: Gerçek, istifa dilekçesinde ortaya çıktı! |
| 0.0113 | `limon` | Paylaşım rekoru kıran 8 Mart videosu: Kadınlar gülmezse çiçekler de açmasın |
| 0.0116 | `limon` | Zeyrek: Babacan ve arkadaşları yeni partiye üyelik için iki şart koşuyor |