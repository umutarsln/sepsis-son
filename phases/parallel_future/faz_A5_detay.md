# Faz A5 — Paralel Deney: DL Focal Loss (GRU Odakli)

**Baglantili ana faz:** Faz 5 (DL — GRU)

## 1. Amac

Nadir pozitif sinif (HorizonLabel ≈ %2.71) icin `BCEWithLogitsLoss(pos_weight)` yerine **Focal Loss** ile GRU modelinde **AUPRC** ve **Sens@Spec=0.85** iyilestirmeyi test etmek. Baseline: GRU thorough BCE — AUROC ≈ 0.841, AUPRC ≈ 0.290, Sens ≈ 0.663.

**Kazanima tanımı:** Test **AUPRC ≥ baseline + 0.010** ise `gru.pt` ve GRU esigi backend'de guncellenir.

## 2. Girdi & Cikti

**Girdi:**
- `windows_train.npz` + val/test CSV/pencereler (Faz 5 ile ayni)
- GRU mimarisi: Faz 5 thorough — `hidden_dim=128`, dropout, katman sayisi **degistirilmez** (sadece loss ve gamma grid)

**Cikti** (`sepsis-son/adim_A5_YYYY-MM-DD/`):
- `kod/`:
  - `train_gru_focal.py` — focal loss + gamma grid
- `rapor.md`
- `grafik_diagramlar/`:
  - `focal_vs_bce_comparison.png`
  - `focal_gamma_grid.png`
  - `pr_focal_gru.png`
- `ciktilar/`:
  - `gru_focal_gamma{X}.pt` (gamma degerleri)
  - `gru_focal_metrics.csv`
  - `best_gamma.json`

## 3. Teknik Adimlar

1. **Focal Loss tanimi** (multi-label binary tek cikis icin):
   ```text
   pt = p if y==1 else 1-p
   FL = -alpha_t * (1 - pt)^gamma * log(pt)
   ```
   - `gamma ∈ {1.0, 2.0, 3.0}` grid (gamma=1 yaklasik BCE agirlikli davranis — kontrol).
   - `alpha` opsiyonel sinif dengesi; baslangicta `pos_weight` ile birlikte kullanimdan kacin veya sabit alpha=0.25 literatur varsayimi — tek parametre fazliligini raporda acikla.
2. **Egitim profili** — **standard tier** (30 epoch) hiz odakli; istege bagli thorough tekrar en iyi gamma ile.
3. **Optimizer** — Faz 5 GRU ile ayni (lr, weight decay, clip).
4. **Esik** — Val Sens@Spec=0.85 ile esik; test metrikleri.
5. **Karsilastirma** — BCE baseline rakamlari frozen JSON'dan; delta tablosu.
6. **Backend karar** — AUPRC delta **> 0.010** ise `backend/artifacts/models/gru.pt` ve `window_thresholds.json` GRU entry.

## 4. Kullanilacak Mevcut Kod

| Kaynak | Karar | Kullanim |
|---|---|---|
| Faz 5 GRU train script | **kopya-uyarla** | Loss modulu degisimi |
| `gru.pt` (thorough BCE) | referans | Parametre sayisi uyumu |

## 5. Yeni Eklenecek Kod

`train_gru_focal.py`:
```python
class FocalLossWithLogits(nn.Module):
    """Binary focal loss; gamma ve opsiyonel alpha/pos_weight."""

def main(npz_path: str, gamma_grid: list[float], epochs: int, output_dir: str) -> None:
    """Grid arama; en iyi val AUPRC ile checkpoint kaydi."""
```

## 6. Backend Entegrasyonu

**Kosullu** (AUPRC delta > 0.010):

| Dosya | Aciklama |
|---|---|
| `backend/artifacts/models/gru.pt` | Focal en iyi checkpoint |
| `window_thresholds.json` | `gru` esigi |

**Frontend:** Opsiyonel "GRU v2 (focal)" badge `/simulator`.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `focal_vs_bce_comparison.png` | PNG 300dpi | bar AUROC/AUPRC/Sens | Deneyler |
| `focal_gamma_grid.png` | PNG 300dpi | gamma vs metrik | Hiperparametre |
| `pr_focal_gru.png` | PNG 300dpi | PR curve karsilastirma | Nadir sinif |

## 8. rapor.md Iskeleti

```markdown
# Adim A5 Raporu — Focal Loss GRU

## Amac
Nadir sinif odakli kayip ile AUPRC iyilestirmesi.

## Yontem
Gamma grid; standard tier; threshold Spec=0.85.

## Bulgular
| gamma | AUROC | AUPRC | Sens@Spec=0.85 |

## Sorunlar / Cozumler
Alpha vs pos_weight cift ayar riski.

## Kararlar
Backend GRU guncelleme: evet/hayir.

## Tezde Karsiligi
DL / sinif dengesi tartismasi.
```

## 9. Dogrulama Kriteri

- [ ] En az 3 gamma degeri denendi
- [ ] BCE baseline ile ayni test split
- [ ] En iyi gamma JSON kaydi
- [ ] PR curve PNG
- [ ] Kazanim esigi ve backend karar dokumante
- [ ] `IMPLEMENTATION_TRACKER.md` A5 guncellendi
