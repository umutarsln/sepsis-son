# Faz A3 — Paralel Deney: Set-B Dis Dogrulama (SetA Egit / SetB Test)

**Baglantili ana faz:** Degerlendirme protokolu (Faz 4–6 ciktilari)

## 1. Amac

Ici ice hasta stratify split ile elde edilen test performansina ek olarak, **kaynak kohort kaymasi** senaryosunu test etmek: tum **SetA** hastalari train+val, tum **SetB** hastalari test. Mevcut `.pkl` ve `.pt` modeller **yeniden egitilmeden** (veya istege bagli ince ayar haric) SetB uzerinde inference ile AUROC/AUPRC karsilastirmasi.

## 2. Girdi & Cikti

**Girdi:**
- `processed_setAB.csv` — `set_label` sutunu (Faz 2/3: A/B kaynagi) veya PSV kaynak reconstruct
- `splits.json` — **referans icin** (ici ice metrikler); bu deneyde kullanilmayan alternatif bolme
- Mevcut modeller: `artifacts/models/snapshot_*.pkl`, `lstm.pt`, `gru.pt`, `bigru_attn.pt`, `transformer.pt`
- `windows_train.npz` veya Faz 3 window script ile SetB-only windowlar

**Cikti** (`sepsis-son/adim_A3_YYYY-MM-DD/`):
- `kod/`:
  - `build_splits_external.py` — SetA train/val (ornegin 85/15 hasta), SetB test
  - `evaluate_external_ml.py` — 5 ML snapshot inference
  - `evaluate_external_dl.py` — 4 DL window inference (mevcut `.pt`)
- `rapor.md`
- `grafik_diagramlar/`:
  - `external_vs_internal_auroc.png`
  - `roc_external_9models.png`
  - `generalization_delta_table.png`
- `ciktilar/`:
  - `splits_external.json`
  - `metrics_external_9models.csv` veya `.json`
  - `internal_metrics_reference.json` (Faz 4–6'tan kopya ozet)

## 3. Teknik Adimlar

1. **Kohort ayristirma** — `set_label=='A'` ve `set_label=='B'` hasta listeleri (veya Patient_ID prefix politikasi — raporda hangisi kullanildigi net).
2. **SetA ic ice bolme** — Hasta bazli stratified `train_A / val_A` (ornegin 85/15), **SetB tamami test** — sepsis orani tablosu raporda.
3. **ML degerlendirme** — Satir bazinda `HorizonLabel` veya mevcut ana etiket ile; **not:** mevcut modeller Faz 3 **karisik A+B train** ile egitildi; bu deney **distribution shift** olcumudur — beklenen AUROC dususu raporda aciklanir.
4. **DL degerlendirme** — SetB hastalari icin `windows` uret (W=24, s=6 ayni); mevcut `.pt` ile forward; threshold Faz 5/6'daki Spec=0.85 veya sabit skor karsilastirmasi.
5. **Karsilastirma tablosu** — Internal (mixed split test) vs External (SetB) AUROC/AUPRC delta.
6. **Istatistik** — Opsiyonel bootstrap CI delta icin (Adim 7.5 ile uyumlu).

**Onemli metodoloji notu:** Tam adil "external validation" icin modellerin **yalniz SetA uzerinde yeniden egitilmesi** ideal ikinci asama (opsiyonel A3-b); bu dokuman varsayilan olarak **sadece inference shift** testini tanimlar — implementasyon sirasinda hangi varyant secildigi rapora yazilir.

## 4. Kullanilacak Mevcut Kod

| Kaynak | Karar | Kullanim |
|---|---|---|
| Faz 3 `build_windows` mantigi | **kopya-uyarla** | SetB subset window |
| `inference_registry.py` | referans | Torch/shape uyumu |
| Faz 6 `version_comparison_summary.csv` | referans | Internal AUROC |

## 5. Yeni Eklenecek Kod

`build_splits_external.py`:
```python
def main(processed_csv: str, output_json: str, val_ratio_within_a: float = 0.15) -> dict:
    """SetA train/val, SetB test hasta listelerini uretir."""
```

`evaluate_external_ml.py` / `evaluate_external_dl.py`:
```python
def main(... ) -> pd.DataFrame:
    """9 satir: model_id, internal_auroc, external_auroc, delta."""
```

## 6. Backend Entegrasyonu

**Yok** (saf raporlama / tez grafigi). Opsiyonel: `GET /artifacts/external-validation` statik JSON serve — Faz 8 stiline uygun.

**Frontend (opsiyonel):** `/aciklanabilirlik` veya `/dogrulama` sayfasina statik tablo + grafik PNG embed.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `external_vs_internal_auroc.png` | PNG 300dpi | grouped bar 9 model | Genelleme |
| `roc_external_9models.png` | PNG 300dpi | ROC overlay SetB | Ek analiz |
| `generalization_delta_table.png` | PNG 300dpi | heatmap delta | Tartisma |

## 8. rapor.md Iskeleti

```markdown
# Adim A3 Raporu — Set-B Dis Dogrulama

## Amac
Kaynak set kaymasinda model davranisi.

## Yontem
SetA train/val, SetB test; inference-only vs (opsiyonel) retrain.

## Bulgular
Internal vs External AUROC tablosu.

## Sorunlar / Cozumler
Model train karisik A+B oldugu icin external dusuk olabilir — beklenen.

## Kararlar
Tezde nasil sunulacagi.

## Tezde Karsiligi
Sinirliliklar / gelecek calisma.
```

## 9. Dogrulama Kriteri

- [ ] `splits_external.json` hasta sayilari: |train_A|+|val_A|+|test_B| = toplam hasta
- [ ] SetB testinde hasta sizintisi yok (SetB train'e dokunulmadi)
- [ ] 9 model icin en az AUROC raporlandi
- [ ] Internal referans rakamlari kaynak gosterildi (Faz 4–6)
- [ ] `IMPLEMENTATION_TRACKER.md` A3 guncellendi
