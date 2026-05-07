# Faz 9 — Teslim + Sunum

## 1. Amac

Tezin defansi/sunumu icin sade grafik seti, executive summary ve 3-dakikalik canli demo senaryosunu hazirlamak; backend'in demo gunu stabil calismasini garanti eden checklist'i belgelendirmek.

## 2. Girdi & Cikti

**Girdi:**
- Faz 1-8 tum ciktilari
- `THESIS_DOCUMENT.md` final hali
- `docs/thesis/figures/` standartlastirilmis grafikler

**Cikti** (`sepsis-son/adim_9_YYYY-MM-DD/`):
- `kod/`: yok
- `rapor.md` (demo akis senaryosu + executive summary)
- `grafik_diagramlar/`:
  - `sunum_ana_grafikler/` altinda 8-10 sade grafik (defans icin)
  - `demo_akis_diagrami.mmd` + `demo_akis_diagrami.png`
- `ciktilar/`:
  - `sunum.pptx` veya `sunum.html` (Reveal.js)
  - `backend_smoke_checklist.md`
  - `executive_summary.md`

## 3. Teknik Adimlar

### 3.A. Sunum Hazirlama
1. **Slayt iskeleti** (15-20 slayt):
   - Slide 1: Baslik + isim
   - Slide 2: Problem (sepsis erken tahmin)
   - Slide 3: Veri seti (PhysioNet 2019)
   - Slide 4: Pipeline (mimari diagram)
   - Slide 5: 5 ML modeli + grafik
   - Slide 6: 3 DL modeli + grafik
   - Slide 7: Transformer + 9-modelli karsilastirma
   - Slide 8: Lead-time bulgusu
   - Slide 9: SHAP top-5 (klinik)
   - Slide 10: Attention heatmap
   - Slide 11: LIME ornek hasta
   - Slide 12: Frontend demo (canli)
   - Slide 13: Sonuc + katki
   - Slide 14: Kisitlar + gelecek calisma
   - Slide 15: Tesekkur + soru
2. **Executive summary** (1 sayfa):
   - Problem + cozum
   - 9 model karsilastirma ozeti
   - En iyi metrik (AUROC, lead-time)
   - Frontend demo ozellikleri (snapshot + window + canli SHAP)

### 3.B. Demo Senaryosu (3 dakika)
3. **Adim 1 — Sidebar + ana sayfa** (20 sn): Genel bakis, 3 preset hasta
4. **Adim 2 — `/simulator`** (60 sn):
   - Yuksek-risk preset sec → 5 ML modeli risk skoru kontrast (XGB ~%40, LR ~%30, NB ~%2)
   - Bir slider (Lactate) yukart → tum 5 modelin risk skoru artar, **Top 5 Etken** kutusu canli guncellenir
   - "Pencere Tabanli (DL)" bolumune kaydir → 4 DL modeli (LSTM/GRU/BiGRU/Transformer) risk + BiGRU attention heatmap
5. **Adim 3 — `/aciklanabilirlik`** (60 sn):
   - Global SHAP bar (XGB)
   - BiGRU attention heatmap (24h)
   - LIME orneği — bir hastanin neden yuksek risk dedigini acikla
6. **Adim 4 — `/modeller`** (40 sn):
   - 9-modelli AUROC + lead-time tablosu
   - Radar chart karsilastirma

### 3.C. Backend Smoke Checklist
7. **`backend_smoke_checklist.md`** — demo gunu yapilacaklar:
   ```markdown
   - [ ] Backend baslat: `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 uvicorn api.main:app --port 8000`
   - [ ] /health 200 OK
   - [ ] /models/descriptors 9 model donduruyor
   - [ ] /predict/snapshot ornek payload'la 200 OK + shap_top5 dolu
   - [ ] /predict/window ornek payload'la 200 OK + 4 DL sonucu
   - [ ] Frontend baslat: `cd frontend && npm run dev`
   - [ ] http://localhost:3000/simulator yukleniyor
   - [ ] Slider hareket ettiginde Top 5 Etken canli guncellenir
   - [ ] BiGRU attention heatmap render ediliyor
   - [ ] /aciklanabilirlik LIME embed yukleniyor
   ```

## 4. Kullanilacak Mevcut Kod

| Modul | Fonksiyon/Sinif | Bu fazdaki kullanim |
|---|---|---|
| `api/main.py` | tum endpoint'ler | smoke test |
| `frontend/src/app/*` | tum sayfalar | demo akis |
| `docs/thesis/figures/` | tum standartlastirilmis grafikler | sunum slaytlari |
| `THESIS_DOCUMENT.md` | bolum baslari | executive summary cekirdek |

## 5. Yeni Eklenecek Kod

Bu fazda yeni kod yok. Sadece sunum ve dokumantasyon ciktilari.

## 6. Backend Entegrasyonu

**Yeni endpoint yok.** Mevcut endpoint'ler smoke test edilir (Faz 8'deki `verify_pipeline_e2e.py` calistirilir).

Demo gun env:
```bash
export KMP_DUPLICATE_LIB_OK=TRUE
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
uvicorn api.main:app --port 8000
```

## 7. Grafik/Diagram Listesi

| Dosya | Format | Kaynak | Amac |
|---|---|---|---|
| `sunum_ana_grafikler/01_pipeline.png` | PNG 300dpi | Faz 3'ten kopyala | Slide 4 |
| `sunum_ana_grafikler/02_ml_metrik.png` | PNG 300dpi | Faz 4'ten | Slide 5 |
| `sunum_ana_grafikler/03_dl_metrik.png` | PNG 300dpi | Faz 5'ten | Slide 6 |
| `sunum_ana_grafikler/04_9model_roc.png` | PNG 300dpi | Faz 6'dan | Slide 7 |
| `sunum_ana_grafikler/05_lead_time.png` | PNG 300dpi | Faz 6'dan | Slide 8 |
| `sunum_ana_grafikler/06_shap_xgb.png` | PNG 300dpi | Faz 7'den | Slide 9 |
| `sunum_ana_grafikler/07_attention_bigru.png` | PNG 300dpi | Faz 7'den | Slide 10 |
| `sunum_ana_grafikler/08_lime_local.png` | PNG 300dpi | Faz 7'den | Slide 11 |
| `demo_akis_diagrami.mmd` + `.png` | mermaid + PNG | el yazimi | Slide 12 |

## 8. rapor.md Iskeleti

```markdown
# Adim 9 Raporu — Teslim + Sunum

## Amac
Defans/sunum hazirligi + canli demo senaryosu + backend smoke checklist.

## Yontem
- Slayt: 15-20 slayt (PowerPoint veya Reveal.js)
- Demo: 3 dakika canli akis (Sidebar → Simulator → Aciklanabilirlik)
- Smoke: 12 endpoint + frontend yukleme kontrolu

## Bulgular
- Slayt: ... slayt hazir
- Sunum sure: ~10-12 dakika (anlatim) + 3 dakika (demo)
- Smoke: ... / 12 PASS

## Sorunlar / Cozumler
- macOS libomp segfault demo gunu: env zorunlu (yukaridaki 4 satir)
- Frontend cache: `frontend/.next` temizleme gerekirse
- Backend lazy load: ilk istek ~500ms (model yukleme); demo'da 1 ornek "isin" istek atilir

## Kararlar
- Demo akis: yukseri risk preset → slider → DL window → /aciklanabilirlik
- Sunum dili: Turkce
- Sorulara hazirlik: kalibrasyon yoklugu, MIMIC-IV neden yok, GA/PSO neden yok

## Tezde Karsiligi
- Tez basligi sayfasi + executive summary
- Defans icin tezin Bolum 9 (Sonuc) ozeti
```

## 9. Dogrulama Kriteri

- [ ] `sunum.pptx` (veya `.html`) hazir
- [ ] `executive_summary.md` 1 sayfa
- [ ] `backend_smoke_checklist.md` adim adim acik
- [ ] `sunum_ana_grafikler/` altinda 8 PNG var
- [ ] `demo_akis_diagrami.png` render edildi
- [ ] Demo provasi yapildi (sure 3 dk +/- 30 sn)
- [ ] Backend env tek satir komut hazir (`bash run_demo.sh` opsiyonel)
- [ ] `IMPLEMENTATION_TRACKER.md` Faz 9 durumu DONE
- [ ] **TUM PROJE TAMAMLANDI**
