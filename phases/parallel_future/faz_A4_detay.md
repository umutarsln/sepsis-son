# Faz A4 — Paralel Deney: Transformer Standard / Thorough Egitim

**Baglantili ana faz:** Faz 6 (Temporal Transformer)

## 1. Amac

Faz 6'da quick tier (~15 epoch) ile AUROC ≈ 0.813 elde edilen Temporal Transformer'i daha uzun egitim ve ogrenme orani zamanlamasi ile iyilestirmeyi denemek. **AUROC > 0.825** (quick'e gore en az +0.012) ise production `transformer.pt` ve `window_thresholds.json` guncellenir.

## 2. Girdi & Cikti

**Girdi:**
- `data/processed/windows_train.npz` (veya Faz 3 ciktisi eslenigi — train pencereleri)
- `processed_setAB.csv` + `splits.json` — val/test pencereleri
- Referans mimari: `d_model=128`, `nhead=4`, `num_layers=2`, `dim_ff=256`, `dropout=0.2`, CLS + sinusoidal PE (Faz 6 ile birebir)

**Cikti** (`sepsis-son/adim_A4_YYYY-MM-DD/`):
- `kod/`:
  - `train_transformer_tiers.py` — `--tier standard|thorough` argumanlari
- `rapor.md`
- `grafik_diagramlar/`:
  - `transformer_tier_training_curves.png`
  - `transformer_tier_comparison_bar.png`
  - `attention_heatmap_thorough.png`
- `ciktilar/`:
  - `transformer_standard.pt`, `transformer_thorough.pt` (veya tek dosya + manifest)
  - `transformer_tier_comparison.csv`
  - `transformer_thorough_metrics.json`

## 3. Teknik Adimlar

1. **Veri yukleme** — Faz 5/6 ile ayni `(N, 24, 18)` tensor ve `HorizonLabel` hedefi.
2. **Quick baseline** — Mevcut metrikleri JSON'dan ice aktar (yeniden egitim opsiyonel sanity).
3. **Standard tier** — `epochs=30`, `Adam` veya `AdamW`, baslangic `lr=5e-4`, **cosine annealing** (orn. `CosineAnnealingLR` veya `OneCycleLR`), `gradient_clip=1.0`, early stopping `patience=7`.
4. **Thorough tier** — `epochs=50`, ayni optimizer; **label smoothing** `= 0.05` (BCEWithLogitsLoss veya custom).
5. **Sinif dengesi** — `pos_weight` Faz 6 ile ayni (~23.4) — degistirilmez (tek degisken prensibi).
6. **Esik** — Validation'da Sens@Spec=0.85 ile uyumlu esik secimi; test raporu.
7. **Attention export** — Son encoder katmaninda CLS attention agirliklari (Faz 6 smoke ile uyumlu).
8. **Backend karar** — En iyi tier test AUROC **> 0.825** ise `backend/artifacts/models/transformer.pt` ve `window_thresholds.json` guncelle.

## 4. Kullanilacak Mevcut Kod

| Kaynak | Karar | Kullanim |
|---|---|---|
| `sepsis-son/adim_6_*/kod/` train script | **kopya-uyarla** | epoch/LR/loss parametreleri |
| `backend/.../inference_registry.py` `_TemporalTransformerModel` | referans | Yukleme uyumu |

## 5. Yeni Eklenecek Kod

`train_transformer_tiers.py`:
```python
def main(npz_path: str, splits_json: str, tier: str, output_ckpt: str) -> dict:
    """tier: standard | thorough — metrikleri dict dondurur."""
```

## 6. Backend Entegrasyonu

**Kosullu** (AUROC > 0.825):

| Dosya | Aciklama |
|---|---|
| `backend/artifacts/models/transformer.pt` | Kazanan tier checkpoint |
| `window_thresholds.json` | `transformer` esigi |

Endpoint degismez: `POST /predict/window`.

**Frontend:** Degisiklik gerekmez; istege bagli "Transformer v2" badge.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `transformer_tier_training_curves.png` | PNG 300dpi | loss + val AUROC | DL |
| `transformer_tier_comparison_bar.png` | PNG 300dpi | AUROC/AUPRC/Sens bar | Karsilastirma |
| `attention_heatmap_thorough.png` | PNG 300dpi | CLS attention | Aciklanabilirlik |

## 8. rapor.md Iskeleti

```markdown
# Adim A4 Raporu — Transformer Tier Egitimi

## Amac
Quick tier otesi AUROC iyilestirmesi.

## Yontem
Standard 30 ep, Thorough 50 ep + label smoothing + cosine LR.

## Bulgular
| Tier | AUROC | AUPRC | Sens@Spec=0.85 |

## Sorunlar / Cozumler
Overfit; erken durdurma.

## Kararlar
Production checkpoint secimi.

## Tezde Karsiligi
Transformer alt basligi guncellemesi.
```

## 9. Dogrulama Kriteri

- [ ] En az 2 tier (standard + thorough) sayisal sonuc
- [ ] Quick baseline ile karsilastirma tablosu
- [ ] Attention grafigi uretildi
- [ ] Backend dosya guncellemesi kosulu raporda acik
- [ ] `IMPLEMENTATION_TRACKER.md` A4 guncellendi
