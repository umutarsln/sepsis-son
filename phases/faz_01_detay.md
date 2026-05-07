# Faz 1 — Kapsam + Altyapi + Literatur Ozeti

## 1. Amac

Proje kapsamini netlestirmek, calisma ortaminin (Python, kutuphaneler, veri seti, repo) calisir durumda oldugunu dogrulamak ve sepsis erken tahmini literaturunden 5-6 anahtar makaleyi ozetleyerek bizim yaklasimi konumlandirmak.

## 2. Girdi & Cikti

**Girdi:**
- Mevcut repo: `/Users/umut/Desktop/Desktop/Final-Proje/sepsis-final`
- PhysioNet 2019 PSV dosyalari: `data/raw/training_setA/`, `data/raw/training_setB/`
- `requirements.txt`, `api/main.py`

**Cikti** (`sepsis-son/adim_1_YYYY-MM-DD/`):
- `kod/verify_setup.py` (opsiyonel ortam dogrulama scripti)
- `rapor.md` (6 bolum + altyapi durumu + 5-makale ozet tablosu)
- `grafik_diagramlar/`:
  - `mimari_genel.mmd` + `mimari_genel.png`
  - `gantt_zaman_cizelgesi.png`
  - `tez_akis_semasi.mmd` + `tez_akis_semasi.png`

## 3. Teknik Adimlar

1. **Repo + Python ortam dogrulama**
   ```bash
   python --version  # 3.10+ bekleniyor
   pip install -r requirements.txt
   python -c "import torch, xgboost, sklearn, shap; print('OK')"
   ```
2. **Veri varlik kontrolu**
   ```bash
   ls data/raw/training_setA/ | wc -l   # ~20336 PSV
   ls data/raw/training_setB/ | wc -l   # ~20000 PSV
   ```
3. **API saglik kontrolu**
   ```bash
   KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
     uvicorn api.main:app --reload --port 8000
   curl http://localhost:8000/health
   ```
4. **Literatur ozeti** — 5-6 makale icin tablo:
   - PhysioNet Challenge 2019 — Reyna et al. (2020) — utility metrigi
   - BiGRU + Attention — Lauritsen et al. (2020) — NPV/lead-time
   - Transformer ICU — Tipirneni & Reddy (2022)
   - SHAP klinik — Lundberg et al. (2020) — model agnostic explainability
   - LSTM erken tahmin — Futoma et al. (2017) — multitask GP
   - (opsiyonel) Calvert et al. (2016) — InSight algoritmasi
5. **Mimari semasi (mermaid)**: PhysioNet PSV → Preprocessing → ML/DL/Transformer → Backend (`api/`) → Frontend (`/simulator`, `/aciklanabilirlik`)
6. **Gantt cizelgesi**: 9 faz × tahmini gun sayisi (matplotlib `barh` veya `mermaid gantt`)
7. **Hazir varlik envanteri (zorunlu)**:
   - `sepsis-final` altindaki hazir islenmis veri (`processed_*.csv`, `splits.json`) var mi?
   - Hazir model (`.pkl`, `.pt`) var mi?
   - Varsa provenance notu al ve `sepsis-son` icinde yeniden kullanilabilirlik karari ver:
     - `al-kullan`, `al-degistir-kullan`, `sifirdan yaz`

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| `requirements.txt` | — | versiyon dogrulama |
| `api/main.py` | `app` | health endpoint smoke test |
| `data/raw/training_setA/` | — | PSV varlik dogrulama |
| `README.md` | — | mevcut kurulum talimatlarini referans alma |

## 5. Yeni Eklenecek Kod

`sepsis-son/adim_1_*/kod/verify_setup.py` (opsiyonel):
```python
def verify_python_version() -> bool: ...
def verify_packages(required: list[str]) -> dict[str, bool]: ...
def verify_data_paths(paths: list[str]) -> dict[str, int]: ...
def verify_api_health(url: str = "http://localhost:8000/health") -> bool: ...
```

## 6. Backend Entegrasyonu

**Bu fazda backend degisikligi yok.** Sadece mevcut `api/main.py` smoke test edilir.

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Tezde Yer |
|---|---|---|---|
| `mimari_genel.mmd` + `.png` | mermaid + PNG | el yazimi | Bolum 1 (Giris) — Sistem Genel Bakis |
| `gantt_zaman_cizelgesi.png` | PNG 300dpi | matplotlib `barh` | Bolum 1 (Giris) — Calisma Plani |
| `tez_akis_semasi.mmd` + `.png` | mermaid + PNG | el yazimi | Bolum 1 — Tez Yapisi |

## 8. rapor.md Iskeleti

```markdown
# Adim 1 Raporu — Kapsam, Altyapi, Literatur

## Amac
[1 paragraf: bu fazin amaci ve cikitisi]

## Yontem
[Ortam dogrulama adimlari, kullanilan kod referanslari]

## Bulgular
- Python versiyonu: ...
- Yuklu paketler: ...
- PhysioNet 2019 dosya sayisi: setA=..., setB=...
- 5-6 makale ozeti (tablo)

## Sorunlar / Cozumler
[Ortam kurulumunda karsilasilan sorunlar, varsa]

## Kararlar
- Veri seti: PhysioNet 2019 (sadece)
- Model seti: 5 ML + 3 DL + 1 Transformer
- Frontend demo: snapshot + window inference + canli SHAP

## Tezde Karsiligi
- Bolum 1 (Giris): Problem tanimi, motivasyon, hedefler
- Bolum 2 (Literatur): 5-makale ozeti
```

## 9. Dogrulama Kriteri

- [ ] `verify_setup.py` calisir, tum kontroller PASS
- [ ] `rapor.md` 6 bolum dolu
- [ ] `grafik_diagramlar/` altinda 4 dosya var (2 PNG + 2 MMD)
- [ ] Hazir varlik envanteri rapora yazildi (reuse karari net)
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 1 durumu DONE
