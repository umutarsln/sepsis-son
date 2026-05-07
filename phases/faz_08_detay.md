# Faz 8 — Kod Finalizasyon + Tez Derleme

## 1. Amac

Faz 1-7 ciktilarini standart format altinda toplamak; kod tabaninin lint + tip kontrolunu gecmesini saglamak; tum thesis grafiklerini tek formata (PNG 300dpi) cevirmek; backend Swagger orneklerini guncellemek; uctan-uca (e2e) smoke test ile demo gunune hazirlik yapmak.

## 2. Girdi & Cikti

**Girdi:**
- Faz 1-7'nin tum `adim_X_*/` klasorleri
- `THESIS_DOCUMENT.md`
- `backend/app/main.py`, `requirements.txt`

**Cikti** (`sepsis-son/adim_8_YYYY-MM-DD/`):
- `kod/`:
  - `lint_check.sh` (ruff + black sepsis-son/ + backend/app/)
  - `verify_pipeline_e2e.py` (Faz 1-7 endpoint'leri sirayla cagirir)
- `rapor.md` (6 bolum + finalizasyon checklist)
- `grafik_diagramlar/`: tum thesis grafikleri yeniden uretilip `docs/thesis/figures/` altina kopyalanir (PNG 300dpi standart)
- `ciktilar/`:
  - `e2e_test_report.json`
  - `requirements_locked.txt` (`pip freeze` ciktisi)

## 3. Teknik Adimlar

### 3.A. Kod Kalitesi
1. **Lint check**
   ```bash
   ruff check sepsis-son/ api/ --fix
   black sepsis-son/ api/ --check
   ```
2. **Tip kontrolu (opsiyonel)**
   ```bash
   mypy api/ --ignore-missing-imports
   ```
3. **Requirements lock**
   ```bash
   pip freeze > sepsis-son/adim_8_*/ciktilar/requirements_locked.txt
   ```

### 3.B. Grafik Standardizasyon
4. **Tum PNG'leri 300dpi + bbox_inches='tight' ile yeniden kaydet**
   ```python
   for img in glob.glob("sepsis-son/adim_*/grafik_diagramlar/*.png"):
       fig = plt.imread(img)
       plt.figure(figsize=(8, 5))
       plt.imshow(fig)
       plt.axis("off")
       plt.savefig(img.replace("adim_", "docs/thesis/figures/adim_"), dpi=300, bbox_inches="tight")
   ```
5. **Mermaid render** — `.mmd` dosyalari `mmdc -i x.mmd -o x.png` ile PNG'ye

### 3.C. Backend Finalizasyon
6. **Swagger ornek payload'larini guncelle** — `backend/app/main.py` icindeki endpoint dokumanlari icine `examples=` parametreleri:
   ```python
   class SnapshotPredictionRequest(BaseModel):
       snapshot: PatientSnapshot
       class Config:
           json_schema_extra = {
               "example": {"snapshot": {"HR": 95, "Temp": 38.5, ...}}
           }
   ```
7. **`inference_registry.load_all` smoke test** — Faz 1-7 sonunda toplam 8 model (5 ML + 3 DL/Transformer + opsiyonel) yuklenebiliyor mu?

### 3.D. E2E Smoke Test
8. **`verify_pipeline_e2e.py`** — sirayla cagrilan endpoint'ler:
   ```python
   endpoints = [
       ("GET", "/health"),
       ("GET", "/models/descriptors"),
       ("GET", "/preprocessing/feature-stats"),
       ("GET", "/patients/presets"),
       ("POST", "/predict/snapshot", sample_snapshot),
       ("POST", "/predict/window", sample_window_req),
       ("GET", "/artifacts/shap-summary/xgboost"),
       ("GET", "/artifacts/attention/bigru_attn"),
       ("GET", "/artifacts/feature-ranking"),
       ("GET", "/artifacts/lime"),
       ("GET", "/artifacts/version-comparison"),
       ("GET", "/artifacts/lead-time"),
   ]
   for method, path, *body in endpoints:
       resp = client.request(method, path, json=body[0] if body else None)
       assert resp.status_code == 200
   ```
9. **`e2e_test_report.json`** — sonuc raporu (her endpoint icin status + latency)

### 3.E. Tez Derleme
10. **THESIS_DOCUMENT.md guncelle** — her adim icin:
    - Bolum 1 (Giris): Faz 1 mimari + Gantt
    - Bolum 2 (Literatur): Faz 1 5-makale ozeti
    - Bolum 3 (Veri): Faz 2 EDA bulgu/grafik
    - Bolum 4 (Yontem): Faz 3 preprocessing
    - Bolum 5 (ML): Faz 4 5-model
    - Bolum 6 (DL): Faz 5 LSTM/GRU/BiGRU
    - Bolum 7 (Karsilastirma): Faz 6 9-modelli + lead-time
    - Bolum 8 (Aciklanabilirlik): Faz 7 SHAP/attention/LIME
    - Bolum 9 (Sonuc): finalize

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| `backend/app/main.py` | tum endpoint'ler | Swagger ornek guncelleme |
| `backend/app/services/inference_registry.py` | `inference_registry.load_all` | smoke test |
| `requirements.txt` | — | versiyon kilidi |
| `docs/thesis/THESIS_DOCUMENT.md` | — | tez derleme |
| Faz 1-7 ciktilari (`adim_*/`) | tum dosyalar | grafik kopyalama, rapor entegrasyon |

## 5. Yeni Eklenecek Kod

`sepsis-son/adim_8_*/kod/lint_check.sh`:
```bash
#!/usr/bin/env bash
set -e
ruff check sepsis-son/ backend/app/ --fix
black sepsis-son/ backend/app/ --check
echo "Lint OK"
```

`sepsis-son/adim_8_*/kod/verify_pipeline_e2e.py`:
```python
"""E2E smoke test — tum endpoint'leri sirayla cagirip status + latency raporlar."""
def main(api_url: str = "http://localhost:8000", output: str = "ciktilar/e2e_test_report.json") -> None: ...
```

## 6. Backend Entegrasyonu

| Method | Path | Degisiklik |
|---|---|---|
| Tum endpoint'ler | — | Swagger `examples=` ekleme (kod degisikligi: `backend/app/main.py`) |

**Swagger UI** (http://localhost:8000/docs) tum endpoint'leri ornekleriyle gosterir; demo gun acik tutulur.

## 7. Grafik/Diagram Listesi

Bu fazda **yeni grafik uretilmez**, ancak Faz 1-7'nin tum grafikleri standardize edilir:
- Hedef: `docs/thesis/figures/adim_<N>_<faz_adi>/<grafik>.png`
- Standart: 300dpi, bbox_inches='tight', font Arial 11pt
- Tahmini sayi: 50-60 PNG

## 8. rapor.md Iskeleti

```markdown
# Adim 8 Raporu — Kod Finalizasyon + Tez Derleme

## Amac
Faz 1-7 ciktilarini tek standartta toplamak + e2e smoke test + tez entegrasyon.

## Yontem
- Lint: ruff + black
- Grafik: 300dpi PNG standardizasyon
- Backend: Swagger ornekleri
- E2E: 12 endpoint smoke test

## Bulgular
- Lint hata sayisi: 0 (sonrasinda)
- Standartlastirilan PNG: ... (sayi)
- E2E test: ... / ... PASS
- requirements_locked.txt versiyon sayisi: ...

## Sorunlar / Cozumler
- macOS libomp segfault: KMP_DUPLICATE_LIB_OK=TRUE env zorunlu
- Mermaid CLI yoklugu: opsiyonel (manuel render)

## Kararlar
- Production env: KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
- Demo komut: `bash run_demo.sh` (tek satir)

## Tezde Karsiligi
- Tum bolumler — figurler standartlastirilmis
- Bolum 9 (Sonuc): finalize
```

## 9. Dogrulama Kriteri

- [ ] `ruff check` 0 hata
- [ ] `black --check` 0 hata
- [ ] `requirements_locked.txt` mevcut
- [ ] `e2e_test_report.json` icinde 12 endpoint PASS
- [ ] Tum grafikler `docs/thesis/figures/` altinda 300dpi
- [ ] Swagger UI (`/docs`) tum endpoint'leri ornekleriyle gosteriyor
- [ ] `THESIS_DOCUMENT.md` Faz 1-7 sonuclari ile guncellenmis
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 8 durumu DONE
