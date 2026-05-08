"""Adim 5 — DL egitimi: LSTM, GRU, BiGRU+Attention.

windows_train.npz uzerinde 3 derin ogrenme modelini egitir.
Splits hasta bazli: splits.json'dan pids uzerinden train/val/test bolunur.
Her model icin .pt state_dict, threshold ve egitim egrileri kaydedilir.

Kullanim:
    python train_dl_models.py --profile quick
    python train_dl_models.py --profile standard
    python train_dl_models.py --profile thorough
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

SEED = 42

# Grafik standardi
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

PROFILE_CONFIGS = {
    "quick":    {"epochs": 10, "hidden": 64,  "batch": 128, "patience": None},
    "standard": {"epochs": 20, "hidden": 64,  "batch": 128, "patience": 5},
    "thorough": {"epochs": 30, "hidden": 128, "batch": 128, "patience": 7},
}

ARCH_DISPLAY = {
    "lstm":       "LSTM",
    "gru":        "GRU",
    "bigru_attn": "BiGRU+Attention",
}


# ---------------------------------------------------------------------------
# Tekrar edilebilirlik
# ---------------------------------------------------------------------------

def _set_seed(seed: int = SEED) -> None:
    """Tekrar edilebilirlik icin tum kaynaklari sabitler.

    Args:
        seed: Rastgele sayi ureteci tohumu.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model mimarileri (kopyala-uyarla: src/models/rnn.py)
# ---------------------------------------------------------------------------

class AdditiveAttention(nn.Module):
    """Bahdanau tipi additive attention.

    Args:
        hidden_dim: RNN cikti boyutu.
        attn_dim: Attention projeksiyon boyutu.
    """

    def __init__(self, hidden_dim: int, attn_dim: int = 64) -> None:
        """Parametreleri baslatir."""
        super().__init__()
        self.W = nn.Linear(hidden_dim, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attention agirliklarini hesaplar.

        Args:
            hidden_states: (B, T, H) RNN ciktilari.
            mask: (B, T) bool — True gecerli zaman adimi.

        Returns:
            (context (B, H), weights (B, T)) demeti.
        """
        scores = self.v(torch.tanh(self.W(hidden_states))).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), hidden_states).squeeze(1)
        return context, weights


class LSTMModel(nn.Module):
    """Tek yonlu LSTM — sequence-to-label siniflandirici.

    Args:
        input_dim: Girdi feature boyutu.
        hidden: Gizli katman boyutu.
        dropout: Dropout orani.
        num_layers: LSTM katman sayisi.
    """

    def __init__(
        self,
        input_dim: int = 18,
        hidden: int = 64,
        dropout: float = 0.3,
        num_layers: int = 2,
    ) -> None:
        """Modeli baslatir."""
        super().__init__()
        self.rnn = nn.LSTM(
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
        """Ileri gecis.

        Args:
            x: (B, T, F) float.
            mask: Kullanilmaz, interface uyumlulugu icin.

        Returns:
            (logit (B,), None) demeti.
        """
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        logit = self.head(self.drop(last)).squeeze(-1)
        return logit, None


class GRUModel(nn.Module):
    """Tek yonlu GRU — sequence-to-label siniflandirici.

    Args:
        input_dim: Girdi feature boyutu.
        hidden: Gizli katman boyutu.
        dropout: Dropout orani.
        num_layers: GRU katman sayisi.
    """

    def __init__(
        self,
        input_dim: int = 18,
        hidden: int = 64,
        dropout: float = 0.3,
        num_layers: int = 2,
    ) -> None:
        """Modeli baslatir."""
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
        """Ileri gecis.

        Args:
            x: (B, T, F) float.
            mask: Kullanilmaz, interface uyumlulugu icin.

        Returns:
            (logit (B,), None) demeti.
        """
        out, _ = self.rnn(x)
        last = out[:, -1, :]
        logit = self.head(self.drop(last)).squeeze(-1)
        return logit, None


class BiGRUAttention(nn.Module):
    """Bidirectional GRU + Additive Attention — sequence-to-label.

    Args:
        input_dim: Girdi feature boyutu.
        hidden: GRU gizli boyutu (her yon icin).
        dropout: Dropout orani.
        num_layers: GRU katman sayisi.
        attn_dim: Attention projeksiyon boyutu.
    """

    def __init__(
        self,
        input_dim: int = 18,
        hidden: int = 64,
        dropout: float = 0.3,
        num_layers: int = 2,
        attn_dim: int = 64,
    ) -> None:
        """Modeli baslatir."""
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
        """Ileri gecis.

        Args:
            x: (B, T, F) float.
            mask: (B, T) bool — True gecerli zaman adimi.

        Returns:
            (logit (B,), attn_weights (B, T)) demeti.
        """
        out, _ = self.rnn(x)
        context, attn_w = self.attention(out, mask=mask)
        context = self.drop(context)
        logit = self.head(context).squeeze(-1)
        return logit, attn_w


def _build_model(arch: str, hidden: int, input_dim: int = 18) -> nn.Module:
    """Mimari adina gore model olusturur.

    Args:
        arch: 'lstm', 'gru' veya 'bigru_attn'.
        hidden: Gizli katman boyutu.
        input_dim: Girdi feature boyutu.

    Returns:
        Baslatilmis nn.Module modeli.
    """
    if arch == "lstm":
        return LSTMModel(input_dim=input_dim, hidden=hidden)
    if arch == "gru":
        return GRUModel(input_dim=input_dim, hidden=hidden)
    if arch == "bigru_attn":
        return BiGRUAttention(input_dim=input_dim, hidden=hidden)
    raise ValueError(f"Bilinmeyen mimari: {arch}")


# ---------------------------------------------------------------------------
# Veri yukleme ve bolme
# ---------------------------------------------------------------------------

WINDOW_SIZE = 24
STRIDE = 6
FEATURE_ORDER = [
    "HR", "O2Sat", "Temp", "MAP", "Resp",
    "BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb",
    "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]


def _build_windows_from_df(
    df: pd.DataFrame,
    patient_ids: set,
    window: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """processed_setAB.csv satirlarindan belirlenen hastalar icin pencere tensoru uretir.

    Args:
        df: processed_setAB DataFrame (zaten scale edilmis).
        patient_ids: Dahil edilecek hasta ID seti.
        window: Pencere boyutu.
        stride: Kayan adim boyutu.

    Returns:
        (X, y, pids, mask) numpy dizileri.
    """
    sub = df[df["Patient_ID"].isin(patient_ids)].sort_values(["Patient_ID", "Hour"])
    F = len(FEATURE_ORDER)
    X_list, y_list, p_list, m_list = [], [], [], []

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
            p_list.append(pid)
            m_list.append(msk)
        else:
            for start in range(0, L - window + 1, stride):
                end = start + window
                X_list.append(feats[start:end])
                y_list.append(int(labels[end - 1]))
                p_list.append(pid)
                m_list.append(np.ones(window, dtype=bool))

    if not X_list:
        return (
            np.zeros((0, window, F), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.array([], dtype=object),
            np.zeros((0, window), dtype=bool),
        )

    return (
        np.stack(X_list).astype(np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(p_list),
        np.stack(m_list),
    )


def load_and_split(
    windows_npz: str,
    splits_path: str,
    processed_csv: str | None = None,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """windows_train.npz'dan egitim, processed_setAB.csv'dan val/test veri setleri olusturur.

    Train pencereleri hazir NPZ'den gelir. Val ve test pencereleri processed_setAB.csv'den
    dinamik olarak uretilir (splits.json'daki hasta ID'leriyle filtreleme).

    Args:
        windows_npz: windows_train.npz dosya yolu.
        splits_path: splits.json dosya yolu (hasta ID'leri).
        processed_csv: processed_setAB.csv yolu (val/test icin; None = otomatik bul).

    Returns:
        (X_tr, y_tr, mask_tr, X_val, y_val, mask_val, X_te, y_te, mask_te) demeti.
    """
    # Egitim pencereleri — hazir NPZ
    data = np.load(windows_npz)
    X_tr = torch.from_numpy(data["X"].astype(np.float32))
    y_tr = torch.from_numpy(data["y"].astype(np.float32))
    mask_tr = torch.from_numpy(data["mask"].astype(bool))

    splits = json.loads(Path(splits_path).read_text())
    val_ids  = set(splits.get("val_patients",  splits.get("val",  [])))
    test_ids = set(splits.get("test_patients", splits.get("test", [])))

    # Val/test pencereleri — processed_setAB.csv'den uret
    if processed_csv is None:
        processed_csv = str(Path(windows_npz).parent / "processed_setAB.csv")

    log.info("Val/test pencereleri icin CSV yukleniyor: %s", processed_csv)
    df = pd.read_csv(processed_csv)

    X_val_np, y_val_np, _, mask_val_np = _build_windows_from_df(df, val_ids)
    X_te_np,  y_te_np,  _, mask_te_np  = _build_windows_from_df(df, test_ids)

    log.info(
        "Veri hazir — train=%d  val=%d  test=%d pencere | y_pos: tr=%.2f%% val=%.2f%% te=%.2f%%",
        len(X_tr), len(X_val_np), len(X_te_np),
        100 * y_tr.float().mean().item(),
        100 * float(y_val_np.mean()) if len(y_val_np) > 0 else 0.0,
        100 * float(y_te_np.mean())  if len(y_te_np)  > 0 else 0.0,
    )

    return (
        X_tr, y_tr, mask_tr,
        torch.from_numpy(X_val_np), torch.from_numpy(y_val_np), torch.from_numpy(mask_val_np),
        torch.from_numpy(X_te_np),  torch.from_numpy(y_te_np),  torch.from_numpy(mask_te_np),
    )


# ---------------------------------------------------------------------------
# Metrik yardimcilari
# ---------------------------------------------------------------------------

def threshold_at_specificity(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_spec: float = 0.85,
) -> float:
    """Hedef specificity'yi saglayan esigi bulur.

    Args:
        y_true: Gercek etiketler.
        y_prob: Model olasiliklari.
        target_spec: Hedef spesifite.

    Returns:
        Esik degeri (float).
    """
    fpr, _tpr, thresholds = roc_curve(y_true, y_prob)
    spec = 1 - fpr
    valid = thresholds[spec >= target_spec]
    return float(valid[-1]) if len(valid) > 0 else 0.5


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    """AUROC, AUPRC, Sensitivity, F1 hesaplar.

    Args:
        y_true: Gercek etiketler.
        y_prob: Model olasiliklari.
        threshold: Siniflandirma esigi.

    Returns:
        Metrik sozlugu.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "sens_at_spec85": float(y_pred[y_true == 1].mean()) if y_true.sum() > 0 else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Egitim dongusu
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Tek epoch egitimi yapar.

    Args:
        model: Egitilecek model.
        loader: Egitim veri yukleyici.
        optimizer: Optimizasyon algoritmasi.
        criterion: Kayip fonksiyonu.
        device: Hesaplama cihazi.

    Returns:
        Ortalama epoch kaybi.
    """
    model.train()
    total_loss = 0.0
    for X_b, y_b, mask_b in loader:
        X_b, y_b, mask_b = X_b.to(device), y_b.to(device), mask_b.to(device)
        optimizer.zero_grad()
        logit, _ = model(X_b, mask_b)
        loss = criterion(logit, y_b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_b)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Model degerlendirir ve tahmin olasiliklari dondurur.

    Args:
        model: Degerlendirilen model.
        loader: Veri yukleyici.
        criterion: Kayip fonksiyonu.
        device: Hesaplama cihazi.

    Returns:
        (avg_loss, y_true_np, y_prob_np) demeti.
    """
    model.eval()
    total_loss = 0.0
    all_probs: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []

    for X_b, y_b, mask_b in loader:
        X_b, y_b, mask_b = X_b.to(device), y_b.to(device), mask_b.to(device)
        logit, _ = model(X_b, mask_b)
        loss = criterion(logit, y_b)
        total_loss += loss.item() * len(y_b)
        probs = torch.sigmoid(logit).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y_b.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    return total_loss / len(loader.dataset), y_true, y_prob


# ---------------------------------------------------------------------------
# Grafik uretimi
# ---------------------------------------------------------------------------

def save_train_curves(
    history: dict,
    arch: str,
    fig_dir: Path,
) -> None:
    """Loss ve val AUROC egitim egrilerini kaydeder.

    Args:
        history: {'train_loss', 'val_loss', 'val_auroc'} listelerini icerir.
        arch: Mimari adi.
        fig_dir: PNG kayit dizini.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Egitim Kaybi")
    ax1.plot(epochs, history["val_loss"], label="Dogrulama Kaybi")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCEWithLogits Kaybi")
    ax1.set_title(f"{ARCH_DISPLAY[arch]} — Egitim Egrisi")
    ax1.legend()

    ax2.plot(epochs, history["val_auroc"], color="tab:orange", label="Val AUROC")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("AUROC")
    ax2.set_title(f"{ARCH_DISPLAY[arch]} — Dogrulama AUROC")
    ax2.set_ylim([0.5, 1.0])
    ax2.legend()

    plt.tight_layout()
    plt.savefig(fig_dir / f"train_curves_{arch}.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: train_curves_%s.png", arch)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    arch: str,
    fig_dir: Path,
) -> None:
    """Confusion matrix kaydeder.

    Args:
        y_true: Gercek etiketler.
        y_prob: Tahmin olasiliklari.
        threshold: Siniflandirma esigi.
        arch: Mimari adi.
        fig_dir: PNG kayit dizini.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negatif", "Pozitif"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{ARCH_DISPLAY[arch]} — Threshold @ Spec=0.85")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gercek")
    plt.tight_layout()
    plt.savefig(fig_dir / f"confusion_matrix_{arch}.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: confusion_matrix_%s.png", arch)


def save_metric_comparison(
    metrics: dict[str, dict],
    fig_dir: Path,
) -> None:
    """3 DL modeli AUROC/AUPRC/Sens@Spec=0.85 grouped bar kaydeder.

    Args:
        metrics: {arch: {auroc, auprc, sens_at_spec85, ...}} sozlugu.
        fig_dir: PNG kayit dizini.
    """
    archs = list(metrics.keys())
    labels = [ARCH_DISPLAY[a] for a in archs]
    aurocs = [metrics[a]["auroc"] for a in archs]
    auprcs = [metrics[a]["auprc"] for a in archs]
    senss  = [metrics[a]["sens_at_spec85"] for a in archs]

    x = np.arange(len(archs))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w, aurocs, w, label="AUROC")
    b2 = ax.bar(x, auprcs, w, label="AUPRC")
    b3 = ax.bar(x + w, senss, w, label="Duyarlilik@Ozg=0.85")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Deger")
    ax.set_title("DL Model Metrik Karsilastirmasi (Test Seti)")
    ax.set_ylim([0, 1.15])
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "dl_metric_comparison.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: dl_metric_comparison.png")


# ---------------------------------------------------------------------------
# Ana egitim dongusu
# ---------------------------------------------------------------------------

def train_model(
    arch: str,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    mask_tr: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    mask_val: torch.Tensor,
    hidden: int,
    epochs: int,
    batch_size: int,
    patience: Optional[int],
    device: torch.device,
) -> tuple[nn.Module, dict, list[dict]]:
    """Tek bir DL modelini egitir.

    Args:
        arch: Mimari adi ('lstm', 'gru', 'bigru_attn').
        X_tr: Egitim girdisi (N, 24, 18).
        y_tr: Egitim etiketleri (N,).
        mask_tr: Egitim maskeleri (N, 24).
        X_val: Dogrulama girdisi.
        y_val: Dogrulama etiketleri.
        mask_val: Dogrulama maskeleri.
        hidden: Gizli katman boyutu.
        epochs: Maks epoch sayisi.
        batch_size: Mini-batch boyutu.
        patience: Early stopping patience (None = kapatik).
        device: Hesaplama cihazi.

    Returns:
        (egitilmis model, history dict, []) demeti.
    """
    model = _build_model(arch, hidden).to(device)
    pos_weight = float((y_tr == 0).sum()) / float((y_tr == 1).sum() + 1e-9)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    tr_ds  = TensorDataset(X_tr, y_tr, mask_tr)
    val_ds = TensorDataset(X_val, y_val, mask_val)
    tr_loader  = DataLoader(tr_ds,  batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, num_workers=0)

    history: dict[str, list] = {"train_loss": [], "val_loss": [], "val_auroc": []}
    best_auroc = -1.0
    best_state: dict = {}
    patience_ctr = 0

    for epoch in range(1, epochs + 1):
        tr_loss = train_one_epoch(model, tr_loader, optimizer, criterion, device)
        val_loss, y_val_np, y_prob_val = evaluate(model, val_loader, criterion, device)
        try:
            val_auroc = float(roc_auc_score(y_val_np, y_prob_val))
        except Exception:
            val_auroc = 0.5

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["val_auroc"].append(val_auroc)

        log.info(
            "[%s] epoch=%d/%d  tr_loss=%.4f  val_loss=%.4f  val_AUROC=%.4f",
            arch, epoch, epochs, tr_loss, val_loss, val_auroc,
        )

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience and patience_ctr >= patience:
                log.info("[%s] Early stopping (patience=%d)", arch, patience)
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, history, []


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main(
    windows_npz: str,
    splits: str,
    out_dir: str,
    fig_dir: str,
    models_dir: str,
    profile: str,
    processed_csv: str | None = None,
) -> dict:
    """3 DL modelini egitir, degerlendirir, kaydeder.

    Args:
        windows_npz: windows_train.npz yolu.
        splits: splits.json yolu.
        out_dir: JSON cikti dizini.
        fig_dir: PNG grafik dizini.
        models_dir: .pt model kayit dizini.
        profile: Egitim tier'i ('quick', 'standard', 'thorough').
        processed_csv: processed_setAB.csv yolu (val/test icin).

    Returns:
        Metrik sozlugu {arch: {auroc, ...}}.
    """
    _set_seed()
    cfg = PROFILE_CONFIGS[profile]
    log.info("Profil: %s — %s", profile, cfg)

    out_path   = Path(out_dir)
    fig_path   = Path(fig_dir)
    mdl_path   = Path(models_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)
    mdl_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Cihaz: %s", device)

    # Veri yukle
    X_tr, y_tr, mask_tr, X_val, y_val, mask_val, X_te, y_te, mask_te = \
        load_and_split(windows_npz, splits, processed_csv=processed_csv)

    X_tr = X_tr.to(device)
    y_tr = y_tr.to(device)
    mask_tr = mask_tr.to(device)

    val_loader_eval = DataLoader(
        TensorDataset(X_val, y_val, mask_val),
        batch_size=cfg["batch"] * 2, shuffle=False, num_workers=0,
    )
    te_loader = DataLoader(
        TensorDataset(X_te, y_te, mask_te),
        batch_size=cfg["batch"] * 2, shuffle=False, num_workers=0,
    )

    all_metrics: dict[str, dict] = {}
    thresholds_out: dict[str, dict] = {}

    archs = ["lstm", "gru", "bigru_attn"]

    for arch in archs:
        log.info("=== %s egitim basliyor ===", arch)
        pos_weight = float((y_tr == 0).sum()) / float((y_tr == 1).sum() + 1e-9)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, device=device)
        )

        model, history, _ = train_model(
            arch=arch,
            X_tr=X_tr, y_tr=y_tr, mask_tr=mask_tr,
            X_val=X_val.to(device), y_val=y_val.to(device), mask_val=mask_val.to(device),
            hidden=cfg["hidden"],
            epochs=cfg["epochs"],
            batch_size=cfg["batch"],
            patience=cfg["patience"],
            device=device,
        )

        # Test metrikler
        _, y_val_np, y_prob_val = evaluate(model, val_loader_eval, criterion, device)
        thr = threshold_at_specificity(y_val_np, y_prob_val)

        _, y_te_np, y_prob_te = evaluate(model, te_loader, criterion, device)
        m = compute_metrics(y_te_np, y_prob_te, thr)
        all_metrics[arch] = m
        thresholds_out[arch] = {"threshold": thr}

        log.info(
            "%s — AUROC=%.4f AUPRC=%.4f Sens=%.4f F1=%.4f thr=%.4f",
            arch, m["auroc"], m["auprc"], m["sens_at_spec85"], m["f1"], thr,
        )

        # Grafik
        save_train_curves(history, arch, fig_path)
        save_confusion_matrix(y_te_np, y_prob_te, thr, arch, fig_path)

        # Modeli kaydet
        pt_path = mdl_path / f"{arch}.pt"
        torch.save(model.state_dict(), pt_path)
        log.info(".pt kaydedildi: %s", pt_path.name)

        # Attention ağirliklarini kaydet (BiGRU)
        if arch == "bigru_attn":
            _save_attention(model, X_te, mask_te, y_te_np, out_path, device)

    # Karsilastirma grafigi
    save_metric_comparison(all_metrics, fig_path)

    # JSON ciktilar
    (out_path / "metrics_dl.json").write_text(json.dumps(all_metrics, indent=2))
    (mdl_path / "window_thresholds.json").write_text(json.dumps(thresholds_out, indent=2))
    log.info("metrics_dl.json ve window_thresholds.json kaydedildi.")

    return all_metrics


# ---------------------------------------------------------------------------
# Attention kayit (dahili yardimci)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _save_attention(
    model: BiGRUAttention,
    X_te: torch.Tensor,
    mask_te: torch.Tensor,
    y_te_np: np.ndarray,
    out_path: Path,
    device: torch.device,
) -> None:
    """BiGRU test seti attention agirliklarini kaydeder.

    Sepsis-pozitif ornek hasta secilir; 24-uzunluk attention ve ham X kaydedilir.

    Args:
        model: Egitilmis BiGRUAttention modeli.
        X_te: Test girdileri (N, 24, 18).
        mask_te: Test maskeleri (N, 24).
        y_te_np: Test etiketleri numpy.
        out_path: Kayit dizini.
        device: Hesaplama cihazi.
    """
    model.eval()
    pos_idx = np.where(y_te_np == 1)[0]
    if len(pos_idx) == 0:
        log.warning("Test setinde pozitif ornek yok, attention atlaniyor.")
        return

    # Ilk 5 pozitif ornegin attention'ini topla
    sample_idx = pos_idx[:min(5, len(pos_idx))]
    X_s = X_te[sample_idx].to(device)
    mask_s = mask_te[sample_idx].to(device)
    _, attn_w = model(X_s, mask_s)

    np.savez(
        out_path / "attention_weights_bigru.npz",
        X=X_te[sample_idx].cpu().numpy(),
        attn=attn_w.cpu().numpy(),
        y=y_te_np[sample_idx],
    )
    log.info("attention_weights_bigru.npz kaydedildi (%d ornek)", len(sample_idx))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DL model egitimi (LSTM/GRU/BiGRU)")
    parser.add_argument(
        "--profile", choices=["quick", "standard", "thorough"], default="quick",
        help="Egitim tier'i",
    )
    parser.add_argument(
        "--windows-npz",
        default="../../data/processed/windows_train.npz",
    )
    parser.add_argument(
        "--splits",
        default="../../adim_3_2026-05-07/ciktilar/splits.json",
    )
    parser.add_argument(
        "--processed-csv",
        default="../../data/processed/processed_setAB.csv",
    )
    parser.add_argument("--out-dir",    default="../ciktilar/quick")
    parser.add_argument("--fig-dir",   default="../grafik_diagramlar/quick")
    parser.add_argument("--models-dir", default="../../backend/artifacts/models")
    args = parser.parse_args()

    # Profile'e gore cikti dizinlerini guncelle
    profile = args.profile
    if args.out_dir == "../ciktilar/quick":
        args.out_dir = f"../ciktilar/{profile}"
    if args.fig_dir == "../grafik_diagramlar/quick":
        args.fig_dir = f"../grafik_diagramlar/{profile}"

    main(
        windows_npz=args.windows_npz,
        splits=args.splits,
        processed_csv=args.processed_csv,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
        models_dir=args.models_dir,
        profile=profile,
    )
