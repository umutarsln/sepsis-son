# Adim 9 Raporu — Teslim + Sunum

## Amac

Tez savunusu ve sunum icin sade grafik seti, tek sayfalik executive summary, 3 dakikalik canli demo akisi ve demo gunu backend/frontend stabilitesi icin smoke checklist hazirlanmistir. Faz 9 kapsaminda yeni ML/DL kodu veya API endpoint'i uretilmemistir.

## Yontem

- **Sunum:** Reveal.js tek dosya (`ciktilar/sunum.html`), 15 slayt; gorseller `grafik_diagramlar/sunum_ana_grafikler/` altinda 8 PNG olarak Faz 3–7 ciktilarindan kopyalanmistir.
- **Demo akis diyagrami:** Mermaid kaynak (`grafik_diagramlar/demo_akis_diagrami.mmd`) + PNG render.
- **Smoke:** Manuel checklist (`ciktilar/backend_smoke_checklist.md`) + Faz 8 `verify_pipeline_e2e.py` ile 13 endpoint otomatik dogrulama (backend ayaktayken).
- **Backend komutu:** `kod/run_demo_backend.sh` — `uvicorn app.main:app` ve macOS icin gerekli env.

### Sunum slayt iskeleti (sunum.html icinde)

1. Baslik  
2. Problem (sepsis erken tahmin)  
3. Veri (PhysioNet 2019)  
4. Pipeline  
5. 5 ML + metrik grafigi  
6. 3 DL + metrik grafigi  
7. 9 model ROC overlay  
8. Lead-time  
9. SHAP XGB  
10. Attention BiGRU  
11. Aciklanabilirlik ozeti (LIME HTML demo ile tarayicida; slaytta global ranking ozeti PNG)  
12. Demo akisi  
13. Sonuc ve katki  
14. Kisitlar ve gelecek calisma  
15. Tesekkur / Soru  

### 3 dakikalik demo senaryosu

1. **~20 sn:** Ana sayfa / Sidebar — genel bakis, preset hastalar.  
2. **~60 sn:** `/simulator` — yuksek risk preset; slider (orn. Creatinine veya ilgili ozellik) ile risk ve **Top 5 Etken** canli; asagi kaydirarak DL pencere (4 model).  
3. **~60 sn:** `/aciklanabilirlik` — global SHAP, BiGRU attention; LIME HTML ornekleri.  
4. **~40 sn:** `/modeller` — 9 model tablosu / karsilastirma grafikleri.

## Bulgular

| Cikti | Durum |
|---|---|
| `sunum.html` | Hazir (Reveal.js, tarayicidan acilir) |
| `executive_summary.md` | Tek sayfa ozet |
| `backend_smoke_checklist.md` | Adim adim kontrol |
| `sunum_ana_grafikler/*.png` | 8 PNG (pipeline, ML, DL, 9-model ROC, lead-time, SHAP, attention, lime/global ozet) |
| `demo_akis_diagrami.png` | Uretildi |

**E2E otomatik test:** Backend calisirken `python adim_8_2026-05-10/kod/verify_pipeline_e2e.py` — beklenen tum istekler 200 (rapor tarihi itibariyla script Faz 8’de dogrulanmistir; demo oncesi tekrar kosulmalidir).

**Not (`08_lime_local.png`):** LIME ciktisi agirlikli olarak HTML (`adim_7`); savunma slaytinda yerel ornek icin tarayicidan LIME embed acilir. PNG, global aciklama sirasi (`feature_ranking_global`) ile uyumlu ozet gorunum saglar.

## Sorunlar / Cozumler

1. **macOS libomp:** Backend icin `KMP_DUPLICATE_LIB_OK=TRUE` ve tek iş parçacıklı BLAS (`OMP_NUM_THREADS=1` vb.) zorunlu — `run_demo_backend.sh` ile sabitlendi.  
2. **Ilk istek gecikmesi:** Lazy model yukleme; demo oncesi bir kez snapshot/window cagrisi onerilir.  
3. **faz_09_detay uvicorn yolu:** Eski `api.main` yerine proje standardi `app.main:app` (`backend/` kokunden) kullanildi.

## Kararlar

- [x] Sunum dili: Turkce; teknik terimler gerektigi kadar Ingilizce.  
- [x] Demo akisi: Sidebar / ana sayfa → Simulator → Aciklanabilirlik → Modeller.  
- [x] Soru hazirligi: MIMIC yok (kapsam), GA/PSO ve SMOTE plan disi (AGENTS.md), kalibrasyon ayri faz olarak netlestirilebilir.  
- [x] PowerPoint (`sunum.pptx`) istenirse HTML’den manuel aktarim veya export ile turetilebilir.

## Tezde Karsiligi

- **Ekler:** `THESIS_DOCUMENT.md` — Faz 9 teslim paketi ve `executive_summary.md` referansi (Ek D).  
- **Bolum 9:** Sonuc ve tartisma ozeti ile uyumlu savunma soylemi (`executive_summary.md`).  
- **Figurler:** Sunum PNG’leri kaynak olarak `docs/thesis/figures/` altindaki Faz 3–7 figurleriyle ayni kokenden turemistir.
