"""Katman 4 — GRU + Transformer + BiGRU Ensemble.

Val grid-search ile optimum ağırlık seçimi, Isotonic kalibrasyon ve
rank-based (threshold bağımsız) ensemble stratejileri karşılaştırır.
Vote stratejisi kullanılmaz — farklı threshold'lar rank-based ile aşılır.

Kullanım:
    python 04_ensemble.py
"""

from __future__ import annotations

import json
import logging
import math
import warnings
from pathlib import Path
from typing import Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

mpl.rcParams.update(
    {
        "font.size": 11,
        "font.family": "DejaVu Sans",
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# ---------------------------------------------------------------------------
# Yol sabitleri
# ---------------------------------------------------------------------------

BASE = Path(__file__).resolve().parents[2]
CSV_PATH = BASE / "data" / "processed" / "processed_setAB.csv"
SPLITS_PATH = BASE / "adim_3_2026-05-07" / "ciktilar" / "splits.json"
MODELS_DIR = BASE / "backend" / "artifacts" / "models"
DL_METRICS_PATH = BASE / "adim_5_2026-05-08" / "ciktilar" / "thorough" / "metrics_dl.json"
TRANSFORMER_METRICS_PATH = BASE / "adim_6_2026-05-09" / "ciktilar" / "transformer_metrics.json"
OUT_DIR = BASE / "adim_7_5_2026-05-10" / "ciktilar"
FIG_DIR = BASE / "adim_7_5_2026-05-10" / "grafik_diagramlar"

OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SPEC = 0.85
WINDOW_SIZE = 24
STRIDE = 6
FEATURE_ORDER = [
    "HR", "O2Sat", "Temp", "MAP", "Resp",
    "BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb",
    "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]
INPUT_DIM = len(FEATURE_ORDER)  # 18


# ---------------------------------------------------------------------------
# Model mimarileri (Faz 5 / Faz 6 ile aynı — state_dict yüklemek için)
# ---------------------------------------------------------------------------

class AdditiveAttention(nn.Module):
    """Bahdanau tipi additive attention mekanizması.

    Args:
        hidden_dim: RNN çıktı boyutu.
        attn_dim: Attention projeksiyon boyutu.
    """

    def __init__(self, hidden_dim: int, attn_dim: int = 64) -> None:
        """Parametreleri başlatır."""
        super().__init__()
        self.W = nn.Linear(hidden_dim, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attention ağırlıklarını hesaplar.

        Args:
            hidden_states: (B, T, H) RNN çıktıları.
            mask: (B, T) bool — True geçerli zaman adımı.

        Returns:
            (context (B, H), weights (B, T)) demeti.
        """
        scores = self.v(torch.tanh(self.W(hidden_states))).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)
        return context, weights


class GRUModel(nn.Module):
    """Tek yönlü GRU sınıflandırıcı.

    Args:
        input_dim: Girdi feature boyutu.
        hidden: Gizli katman boyutu.
        dropout: Dropout oranı.
        num_layers: GRU katman sayısı.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden: int = 128,
        dropout: float = 0.3,
        num_layers: int = 2,
    ) -> None:
        """Modeli başlatır."""
        super().__init__()
        self.rnn = nn.GRU(
            input_dim, hidden, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, None]:
        """İleri geçiş.

        Args:
            x: (B, T, F) float.
            mask: Kullanılmaz, interface uyumluluğu için.

        Returns:
            (logit (B,), None) demeti.
        """
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        logit = self.head(self.drop(last)).squeeze(-1)
        return logit, None


class BiGRUAttention(nn.Module):
    """Bidirectional GRU + Additive Attention sınıflandırıcı.

    Args:
        input_dim: Girdi feature boyutu.
        hidden: GRU gizli boyutu (her yön için).
        dropout: Dropout oranı.
        num_layers: GRU katman sayısı.
        attn_dim: Attention projeksiyon boyutu.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        hidden: int = 128,
        dropout: float = 0.3,
        num_layers: int = 2,
        attn_dim: int = 64,
    ) -> None:
        """Modeli başlatır."""
        super().__init__()
        self.rnn = nn.GRU(
            input_dim, hidden, num_layers=num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden * 2
        self.attention = AdditiveAttention(out_dim, attn_dim=attn_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """İleri geçiş.

        Args:
            x: (B, T, F) float.
            mask: (B, T) bool — True geçerli zaman adımı.

        Returns:
            (logit (B,), attn_weights (B, T)) demeti.
        """
        out, _ = self.rnn(x)
        context, attn_w = self.attention(out, mask=mask)
        context = self.drop(context)
        logit = self.head(context).squeeze(-1)
        return logit, attn_w


class _PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding.

    Args:
        d_model: Embedding boyutu.
        max_len: Maksimum sekans uzunluğu.
    """

    def __init__(self, d_model: int, max_len: int = 128) -> None:
        """Positional encoding buffer'ı oluşturur."""
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """PE ekler.

        Args:
            x: (B, T, D) giriş tensörü.

        Returns:
            x + PE (aynı şekil).
        """
        return x + self.pe[:, : x.size(1)]


class TemporalTransformerModel(nn.Module):
    """Encoder-only temporal transformer, CLS token tabanlı sınıflandırıcı.

    Args:
        input_dim: Girdi feature boyutu.
        d_model: Embedding boyutu.
        n_head: Multi-head attention kafa sayısı.
        num_layers: Encoder katman sayısı.
        dim_ff: Feedforward ara boyut.
        dropout: Dropout oranı.
    """

    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        d_model: int = 128,
        n_head: int = 4,
        num_layers: int = 2,
        dim_ff: int = 256,
        dropout: float = 0.2,
    ) -> None:
        """Modeli başlatır."""
        super().__init__()
        assert d_model % n_head == 0
        self.input_proj = nn.Linear(input_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.pe = _PositionalEncoding(d_model, max_len=WINDOW_SIZE + 2)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """İleri geçiş.

        Args:
            x: (B, T, F) float girdi.
            mask: (B, T) bool — True geçerli timestep.
            return_attention: Kullanılmaz (interface uyumluluğu).

        Returns:
            (logit (B,), None) demeti.
        """
        B, T, _ = x.shape
        x = self.input_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pe(x)
        if mask is not None:
            cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
            full_mask = torch.cat([cls_mask, mask], dim=1)
            key_padding_mask = ~full_mask
        else:
            key_padding_mask = None
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        cls_out = x[:, 0, :]
        logit = self.head(cls_out).squeeze(-1)
        return logit, None


# ---------------------------------------------------------------------------
# Pencere üretimi
# ---------------------------------------------------------------------------

def build_windows(
    df: pd.DataFrame,
    patient_ids: set,
    window: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hasta bazlı kayan pencere tensörü üretir.

    Args:
        df: processed_setAB.csv satırları.
        patient_ids: Dahil edilecek hasta ID seti.
        window: Pencere boyutu (timestep sayısı).
        stride: Kayan adım boyutu.

    Returns:
        (X (N, W, F), y (N,), mask (N, W)) numpy dizileri.
    """
    sub = df[df["Patient_ID"].isin(patient_ids)].sort_values(["Patient_ID", "Hour"])
    F = len(FEATURE_ORDER)
    X_list, y_list, m_list = [], [], []

    for pid, pdf in sub.groupby("Patient_ID", sort=False):
        L = len(pdf)
        if L < 4:
            continue
        feats = pdf[FEATURE_ORDER].to_numpy(dtype=np.float32)
        labels = pdf["HorizonLabel"].to_numpy(dtype=np.int32)

        if L < window:
            pad_len = window - L
            X_w = np.zeros((window, F), dtype=np.float32)
            X_w[pad_len:] = feats
            msk = np.zeros(window, dtype=bool)
            msk[pad_len:] = True
            X_list.append(X_w)
            y_list.append(int(labels[-1]))
            m_list.append(msk)
        else:
            for start in range(0, L - window + 1, stride):
                end = start + window
                X_list.append(feats[start:end])
                y_list.append(int(labels[end - 1]))
                m_list.append(np.ones(window, dtype=bool))

    if not X_list:
        return np.zeros((0, window, F), dtype=np.float32), np.zeros((0,)), np.zeros((0, window), dtype=bool)

    return np.stack(X_list), np.array(y_list), np.stack(m_list)


# ---------------------------------------------------------------------------
# Model yükleme ve inference
# ---------------------------------------------------------------------------

def load_dl_model(model_id: str, device: torch.device) -> nn.Module:
    """DL model state_dict yükler.

    Args:
        model_id: 'gru', 'bigru_attn' veya 'transformer'.
        device: PyTorch cihazı.

    Returns:
        Yüklenmiş ve eval modundaki nn.Module.
    """
    pt_path = MODELS_DIR / f"{model_id}.pt"
    if model_id == "gru":
        model = GRUModel(input_dim=INPUT_DIM, hidden=128)
    elif model_id == "bigru_attn":
        model = BiGRUAttention(input_dim=INPUT_DIM, hidden=128)
    elif model_id == "transformer":
        model = TemporalTransformerModel(input_dim=INPUT_DIM)
    else:
        raise ValueError(f"Bilinmeyen model: {model_id}")

    state = torch.load(pt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    log.info("Model yüklendi: %s (%s)", model_id, pt_path.name)
    return model


@torch.no_grad()
def infer_probs(
    model: nn.Module,
    X: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Batch inference ile olasılıkları döndürür.

    Args:
        model: Yüklenmiş DL model.
        X: (N, W, F) feature tensörü.
        mask: (N, W) bool mask tensörü.
        device: PyTorch cihazı.
        batch_size: Mini-batch boyutu.

    Returns:
        (N,) olasılık dizisi.
    """
    probs_list = []
    N = len(X)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        x_batch = torch.from_numpy(X[start:end]).to(device)
        m_batch = torch.from_numpy(mask[start:end]).to(device)
        logit, _ = model(x_batch, mask=m_batch)
        prob = torch.sigmoid(logit).cpu().numpy()
        probs_list.append(prob)
    return np.concatenate(probs_list)


# ---------------------------------------------------------------------------
# Eşik @ Spec=0.85
# ---------------------------------------------------------------------------

def threshold_at_spec(y_true: np.ndarray, y_prob: np.ndarray, target: float = TARGET_SPEC) -> float:
    """Belirtilen spesifisite hedefini karşılayan minimum eşiği döndürür.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.
        target: Hedef spesifisite değeri.

    Returns:
        Eşik değeri (float).
    """
    fpr, _, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    candidates = thresholds[spec >= target]
    return float(candidates[-1]) if len(candidates) > 0 else float(thresholds[-1])


# ---------------------------------------------------------------------------
# Metrik hesaplama
# ---------------------------------------------------------------------------

def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Temel sınıflandırma metriklerini hesaplar.

    Args:
        y_true: Gerçek etiketler.
        y_prob: Model olasılıkları.
        threshold: Binarization eşiği.

    Returns:
        Metrik sözlüğü.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sens": float(((y_pred == 1) & (y_true == 1)).sum() / max((y_true == 1).sum(), 1)),
        "spec": float(((y_pred == 0) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)),
        "threshold": float(threshold),
    }


# ---------------------------------------------------------------------------
# Isotonic kalibrasyon
# ---------------------------------------------------------------------------

def fit_isotonic(
    prob_val: np.ndarray,
    y_val: np.ndarray,
) -> IsotonicRegression:
    """Val seti üzerinde Isotonic Regression kalibrasyonu eğitir.

    Args:
        prob_val: Validasyon seti olasılıkları.
        y_val: Validasyon seti gerçek etiketleri.

    Returns:
        Eğitilmiş IsotonicRegression kalibrasyonu.
    """
    cal = IsotonicRegression(out_of_bounds="clip")
    cal.fit(prob_val, y_val)
    return cal


# ---------------------------------------------------------------------------
# Grid-search: optimum GRU ağırlığı
# ---------------------------------------------------------------------------

def grid_search_weight(
    prob_gru_val: np.ndarray,
    prob_tr_val: np.ndarray,
    y_val: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Val setinde AUROC'u maksimize eden GRU ağırlığını arar.

    Args:
        prob_gru_val: Kalibre edilmiş GRU val olasılıkları.
        prob_tr_val: Kalibre edilmiş Transformer val olasılıkları.
        y_val: Val seti gerçek etiketleri.
        grid: Aranacak ağırlık aralığı (None = 0.30–0.80, 0.05 adım).

    Returns:
        (best_weight, best_auroc) demeti.
    """
    if grid is None:
        grid = np.arange(0.30, 0.81, 0.05)

    best_w, best_auc = 0.5, 0.0
    for w in grid:
        prob_ens = w * prob_gru_val + (1 - w) * prob_tr_val
        auc = roc_auc_score(y_val, prob_ens)
        if auc > best_auc:
            best_w, best_auc = float(w), float(auc)

    log.info("Grid-search: GRU ağırlığı=%.2f (val AUROC=%.4f)", best_w, best_auc)
    return best_w, best_auc


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def run_ensemble() -> None:
    """Ensemble analizini baştan sona çalıştırır."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Cihaz: %s", device)

    # Veri yükle
    df = pd.read_csv(CSV_PATH)
    splits = json.loads(SPLITS_PATH.read_text())
    val_ids = set(splits["val_patients"])
    test_ids = set(splits["test_patients"])

    log.info("Val/test pencereleri oluşturuluyor...")
    X_val, y_val, mask_val = build_windows(df, val_ids)
    X_test, y_test, mask_test = build_windows(df, test_ids)
    log.info("Val=%d pencere  Test=%d pencere", len(y_val), len(y_test))

    mask_val_bool = mask_val.astype(bool)
    mask_test_bool = mask_test.astype(bool)

    # Model inference
    model_ids = ["gru", "bigru_attn", "transformer"]
    prob_val_raw: dict[str, np.ndarray] = {}
    prob_test_raw: dict[str, np.ndarray] = {}

    for mid in model_ids:
        model = load_dl_model(mid, device)
        prob_val_raw[mid] = infer_probs(model, X_val, mask_val_bool, device)
        prob_test_raw[mid] = infer_probs(model, X_test, mask_test_bool, device)
        del model

    # Isotonic kalibrasyon (val üzerinde fit, test'e uygula)
    log.info("Isotonic kalibrasyon uygulanıyor...")
    prob_val_cal: dict[str, np.ndarray] = {}
    prob_test_cal: dict[str, np.ndarray] = {}

    for mid in model_ids:
        cal = fit_isotonic(prob_val_raw[mid], y_val)
        prob_val_cal[mid] = cal.predict(prob_val_raw[mid])
        prob_test_cal[mid] = cal.predict(prob_test_raw[mid])
        log.info(
            "  [%s] ham AUROC_val=%.4f → kalibre AUROC_val=%.4f",
            mid,
            roc_auc_score(y_val, prob_val_raw[mid]),
            roc_auc_score(y_val, prob_val_cal[mid]),
        )

    # Grid-search: GRU + Transformer ağırlığı (BiGRU dahil değil — 2-model weighted)
    best_w, _ = grid_search_weight(
        prob_val_cal["gru"],
        prob_val_cal["transformer"],
        y_val,
    )

    # 3 ensemble stratejisi
    # --- avg: GRU + Transformer ortalaması ---
    prob_val_avg = (prob_val_cal["gru"] + prob_val_cal["transformer"]) / 2
    prob_test_avg = (prob_test_cal["gru"] + prob_test_cal["transformer"]) / 2

    # --- weighted: val grid-search ağırlığı ---
    prob_val_weighted = best_w * prob_val_cal["gru"] + (1 - best_w) * prob_val_cal["transformer"]
    prob_test_weighted = best_w * prob_test_cal["gru"] + (1 - best_w) * prob_test_cal["transformer"]

    # --- rank_based: 3-model percentile ortalaması (threshold bağımsız) ---
    def to_rank(arr: np.ndarray) -> np.ndarray:
        """Olasılık dizisini percentile sıralamasına çevirir.

        Args:
            arr: Olasılık dizisi.

        Returns:
            [0, 1] aralığında percentile sıralaması.
        """
        return pd.Series(arr).rank(pct=True).values

    prob_val_rank = (to_rank(prob_val_cal["gru"]) + to_rank(prob_val_cal["bigru_attn"]) + to_rank(prob_val_cal["transformer"])) / 3
    prob_test_rank = (to_rank(prob_test_cal["gru"]) + to_rank(prob_test_cal["bigru_attn"]) + to_rank(prob_test_cal["transformer"])) / 3

    # Eşik hesapla (val üzerinde Spec=0.85)
    strategies = {
        "gru_baseline": (prob_val_cal["gru"], prob_test_cal["gru"]),
        "avg": (prob_val_avg, prob_test_avg),
        "weighted": (prob_val_weighted, prob_test_weighted),
        "rank_based": (prob_val_rank, prob_test_rank),
    }

    results: dict[str, dict] = {}
    for strat, (pv, pt) in strategies.items():
        thresh = threshold_at_spec(y_val, pv)
        metrics = eval_metrics(y_test, pt, thresh)
        results[strat] = metrics
        log.info(
            "[%s] AUROC=%.4f AUPRC=%.4f F1=%.4f Sens=%.3f Spec=%.3f",
            strat, metrics["auroc"], metrics["auprc"], metrics["f1"],
            metrics["sens"], metrics["spec"],
        )

    results["best_weight_gru"] = best_w
    results["calibration_note"] = "Isotonic regression, val seti uzerinde fit edildi"
    results["vote_note"] = "Vote stratejisi kullanilmadi: farkli threshold'lar rank-based ile asildi"

    # JSON kaydet
    out_path = OUT_DIR / "ensemble_metrics.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    log.info("Sonuçlar kaydedildi: %s", out_path)

    # Grafik üret
    _plot_ensemble_roc_pr(prob_test_cal, prob_test_avg, prob_test_weighted, prob_test_rank, y_test, results)


# ---------------------------------------------------------------------------
# Grafik: ROC + PR overlay
# ---------------------------------------------------------------------------

def _plot_ensemble_roc_pr(
    prob_test_cal: dict[str, np.ndarray],
    prob_avg: np.ndarray,
    prob_weighted: np.ndarray,
    prob_rank: np.ndarray,
    y_test: np.ndarray,
    metrics: dict,
) -> None:
    """GRU baseline vs 3 ensemble stratejisi için ROC + PR overlay üretir.

    Args:
        prob_test_cal: Kalibre edilmiş model olasılıkları sözlüğü.
        prob_avg: Ortalama ensemble olasılıkları.
        prob_weighted: Ağırlıklı ensemble olasılıkları.
        prob_rank: Rank-based ensemble olasılıkları.
        y_test: Test seti gerçek etiketleri.
        metrics: Hesaplanmış metrikler sözlüğü.
    """
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6))

    curves = {
        "GRU (baseline)": (prob_test_cal["gru"], "tab:blue", "-"),
        "BiGRU (baseline)": (prob_test_cal["bigru_attn"], "tab:gray", "--"),
        "Transformer (baseline)": (prob_test_cal["transformer"], "tab:purple", "--"),
        "Ensemble Ortalama": (prob_avg, "tab:orange", "-"),
        "Ensemble Ağırlıklı": (prob_weighted, "tab:green", "-"),
        "Ensemble Rank-Based": (prob_rank, "tab:red", "-"),
    }

    for label, (prob, color, ls) in curves.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        prec, rec, _ = precision_recall_curve(y_test, prob)
        auc_roc = roc_auc_score(y_test, prob)
        auc_pr = average_precision_score(y_test, prob)
        ax_roc.plot(fpr, tpr, color=color, ls=ls, lw=1.8, label=f"{label} ({auc_roc:.4f})")
        ax_pr.plot(rec, prec, color=color, ls=ls, lw=1.8, label=f"{label} ({auc_pr:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set_xlabel("FPR")
    ax_roc.set_ylabel("TPR (Sensitivity)")
    ax_roc.set_title("ROC Eğrisi — Ensemble Karşılaştırması")
    ax_roc.legend(fontsize=8)

    ax_pr.axhline(y=y_test.mean(), color="black", ls=":", lw=0.8, label="Pozitif oran")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("PR Eğrisi — Ensemble Karşılaştırması")
    ax_pr.legend(fontsize=8)

    plt.tight_layout()
    fig_path = FIG_DIR / "ensemble_roc_pr.png"
    fig.savefig(fig_path)
    plt.close(fig)
    log.info("Grafik kaydedildi: %s", fig_path)


# ---------------------------------------------------------------------------
# Giriş noktası
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_ensemble()
    log.info("Katman 4 tamamlandı.")
