# Error Analysis — Fine-Tuned Transformer (Test Split)

- Total Test Samples: **4,222**
- Total Errors: **360** (8.53%)
- False Positives (Informative predicted as Clickbait): **161**
- False Negatives (Clickbait predicted as Informative): **199**

## Top Confident False Positives (True = Informative `0`, Predicted = Clickbait `1`)

| P(Clickbait) | Source | Headline |
| ---: | :--- | :--- |
| 0.9955 | `evrensel` | 'Süper Ay Tutulması' böyle görüntülendi |
| 0.9954 | `diken` | Selin vurduğu Ordu'da son durum... |
| 0.9953 | `evrensel` | Arda Turan'a FIFA'dan kötü haber |
| 0.9947 | `diken` | 'Game of Thrones'un senaristinden şaşırtan paylaşım |
| 0.9942 | `evrensel` | İstanbul Yeni Havalimanı'nın ulaşım hatları ve ücretleri belli oldu |
| 0.9939 | `evrensel` | Erdoğan'dan koalisyonla ilgili açıklama |
| 0.9937 | `evrensel` | Başbakan yardımcılarının görev dağılımı belli oldu |
| 0.9923 | `diken` | İade edildi! Türkiye'den giden 19 ton elma Rusya'ya sokulmadı |

## Top Confident False Negatives (True = Clickbait `1`, Predicted = Informative `0`)

| P(Clickbait) | Source | Headline |
| ---: | :--- | :--- |
| 0.0084 | `limon` | İsmail Saymaz: Dört parti seçim ittifakı için anlaştı; iki isim üzerinde duruluyor |
| 0.0091 | `limon` | Sibel Turnagöl: Hizmetçim beni dövüyor |
| 0.0110 | `limon` | Bakan Faruk Özlü: Antarktika'da hak iddia ediyoruz |
| 0.0130 | `limon` | Yayladağı kırsalına top mermisi atıldı |
| 0.0138 | `limon` | Uludüz: Sabah erken saatte spor yapmak çok yanlış |
| 0.0144 | `limon` | Sarphan Uzunoğlu P24Blog'da yazdı- Clickbait rejimi 2: Okur ve gazeteciler alternatifsiz mi, nasıl direnebiliriz?… |
| 0.0167 | `limon` | Ülkeleri yasta: Görevdeki başbakanları hayatını kaybetti |
| 0.0169 | `limon` | Gazeteci Sabahattin Önkibar'a saldırı: Hastaneye kaldırıldı |