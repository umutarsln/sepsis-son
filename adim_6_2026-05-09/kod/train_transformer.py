"""Adim 6 — Temporal Transformer egitimi.

Encoder-only Transformer (CLS token + Sinusoidal PE) modelini PhysioNet 2019
windowed verisinde egitir. Faz 5 train_dl_models.py ile ayni veri akisi.

Kullanim:
    python train_transformer.py --profile quick
    python train_transformer.py --profile standard
"""

from __future__ import annotations

import argparse
import json
import logging
import math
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
    "quick":    {"epochs": 15, "patience": 7},
    "standard": {"epochs": 30, "patience": 7},
}

FEATURE_ORDER = [
    "HR", "O2Sat", "Temp", "MAP", "Resp",
    "BUN", "Chloride", "Creatinine", "Glucose", "Hct", "Hgb",
    "WBC", "Platelets",
    "Age", "HospAdmTime", "ICULOS",
    "Gender_0", "Gender_1",
]

WINDOW_SIZE = 24
STRIDE = 6
D_MODEL = 128
N_HEAD = 4
N_LAYERS = 2
DIM_FF = 256
DROPOUT = 0.2


# ---------------------------------------------------------------------------
# Tekrar edilebilirlik
# ---------------------------------------------------------------------------

def _set_seed(seed: int = SEED) -> None:
    """Tum rastgele sayi kaynaklarini sabitler.

    Args:
        seed: Tohum degeri.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Transformer mimarisi (kopya-uyarla: src/models/transformer.py)
# ---------------------------------------------------------------------------

class _PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani 2017).

    Args:
        d_model: Embedding boyutu.
        max_len: Maksimum zaman adimi (CLS dahil).
    """

    def __init__(self, d_model: int, max_len: int = 128) -> None:
        """Positional encoding buffer'i olusturur."""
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
            x: (B, T, D) giris tensoru.

        Returns:
            x + PE (ayni sekil).
        """
        return x + self.pe[:, : x.size(1)]


class TemporalTransformerModel(nn.Module):
    """Encoder-only temporal transformer, CLS token tabanli siniflandirici.

    Mimari:
        (B, T, F) → Linear(F, d_model) → [CLS] prepend →
        PositionalEncoding → TransformerEncoder(N layers) →
        CLS cikis → head → logit (B,)

    Args:
        input_dim: Girdi feature boyutu (18).
        d_model: Embedding boyutu.
        n_head: Multi-head attention kafa sayisi.
        num_layers: Encoder katman sayisi.
        dim_ff: Feedforward ara boyut.
        dropout: Dropout orani.
    """

    def __init__(
        self,
        input_dim: int = 18,
        d_model: int = D_MODEL,
        n_head: int = N_HEAD,
        num_layers: int = N_LAYERS,
        dim_ff: int = DIM_FF,
        dropout: float = DROPOUT,
    ) -> None:
        """Modeli baslatir."""
        super().__init__()
        assert d_model % n_head == 0, f"d_model={d_model} n_head={n_head}'a bolunmeli"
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
        """Ileri gecis.

        Args:
            x: (B, T, F) float girdi.
            mask: (B, T) bool — True gecerli timestep.
            return_attention: True ise son katman CLS attention dondurulur.

        Returns:
            (logit (B,), attn (B, T+1) veya None) demeti.
        """
        B, T, _ = x.shape
        x = self.input_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pe(x)

        key_padding_mask = None
        if mask is not None:
            cls_m = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
            full_m = torch.cat([cls_m, mask], dim=1)
            key_padding_mask = ~full_m

        if return_attention:
            h = x
            cls_attn: Optional[torch.Tensor] = None
            for i, layer in enumerate(self.encoder.layers):
                is_last = i == len(self.encoder.layers) - 1
                if is_last:
                    attn_out, attn_w = layer.self_attn(
                        h, h, h,
                        key_padding_mask=key_padding_mask,
                        need_weights=True,
                        average_attn_weights=True,
                    )
                    h2 = layer.norm1(h + layer.dropout1(attn_out))
                    ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(h2))))
                    h = layer.norm2(h2 + layer.dropout2(ff))
                    cls_attn = attn_w[:, 0, :]
                else:
                    h = layer(h, src_key_padding_mask=key_padding_mask)
            logits = self.head(h[:, 0, :]).squeeze(-1)
            return logits, cls_attn

        out = self.encoder(x, src_key_padding_mask=key_padding_mask)
        logits = self.head(out[:, 0, :]).squeeze(-1)
        return logits, None


# ---------------------------------------------------------------------------
# Veri yukleme (Faz 5 ile ayni mantiK)
# ---------------------------------------------------------------------------

def _build_windows_from_df(
    df: pd.DataFrame,
    patient_ids: set,
    window: int = WINDOW_SIZE,
    stride: int = STRIDE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Belirli hastalar icin processed CSV'den pencere tensoru uretir.

    Args:
        df: processed_setAB DataFrame.
        patient_ids: Dahil edilecek hasta ID seti.
        window: Pencere boyutu.
        stride: Kayan adim.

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
    processed_csv: str,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Train NPZ + val/test CSV'den hasta-bazli veri setleri olusturur.

    Args:
        windows_npz: windows_train.npz yolu (egitim).
        splits_path: splits.json yolu.
        processed_csv: processed_setAB.csv yolu (val/test).

    Returns:
        (X_tr, y_tr, mask_tr, X_val, y_val, mask_val, X_te, y_te, mask_te) demeti.
    """
    data = np.load(windows_npz)
    X_tr = torch.from_numpy(data["X"].astype(np.float32))
    y_tr = torch.from_numpy(data["y"].astype(np.float32))
    mask_tr = torch.from_numpy(data["mask"].astype(bool))

    splits = json.loads(Path(splits_path).read_text())
    val_ids  = set(splits.get("val_patients",  splits.get("val",  [])))
    test_ids = set(splits.get("test_patients", splits.get("test", [])))

    log.info("Val/test CSV yukleniyor: %s", processed_csv)
    df = pd.read_csv(processed_csv)

    X_val_np, y_val_np, _, mask_val_np = _build_windows_from_df(df, val_ids)
    X_te_np,  y_te_np,  _, mask_te_np  = _build_windows_from_df(df, test_ids)

    log.info(
        "Veri hazir — train=%d val=%d test=%d | y_pos: tr=%.2f%% val=%.2f%% te=%.2f%%",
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
        target_spec: Hedef ozgunluk.

    Returns:
        Esik degeri.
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
# Egitim ve degerlendirme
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
        loader: Egitim yukleyici.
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
    """Model degerlendirir.

    Args:
        model: Degerlendirilen model.
        loader: Veri yukleyici.
        criterion: Kayip fonksiyonu.
        device: Hesaplama cihazi.

    Returns:
        (avg_loss, y_true, y_prob) demeti.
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
        all_probs.append(torch.sigmoid(logit).cpu().numpy())
        all_targets.append(y_b.cpu().numpy())
    y_true = np.concatenate(all_targets)
    y_prob = np.concatenate(all_probs)
    return total_loss / len(loader.dataset), y_true, y_prob


# ---------------------------------------------------------------------------
# Grafik uretimi
# ---------------------------------------------------------------------------

def save_train_curves(history: dict, fig_dir: Path) -> None:
    """Loss ve val AUROC egitim egrilerini kaydeder.

    Args:
        history: train_loss, val_loss, val_auroc listelerini icerir.
        fig_dir: PNG kayit dizini.
    """
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, history["train_loss"], label="Egitim")
    ax1.plot(epochs, history["val_loss"], label="Dogrulama")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Kayip")
    ax1.set_title("Temporal Transformer — Egitim Kayiplari"); ax1.legend()
    ax2.plot(epochs, history["val_auroc"], color="tab:orange", label="Val AUROC")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("AUROC")
    ax2.set_title("Temporal Transformer — Val AUROC"); ax2.set_ylim([0.5, 1.0]); ax2.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "train_curves_transformer.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: train_curves_transformer.png")


def save_confusion_matrix_fig(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    fig_dir: Path,
) -> None:
    """Confusion matrix kaydeder.

    Args:
        y_true: Gercek etiketler.
        y_prob: Tahmin olasiliklari.
        threshold: Siniflandirma esigi.
        fig_dir: PNG kayit dizini.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Negatif", "Pozitif"]).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title("Temporal Transformer — Threshold @ Spec=0.85")
    ax.set_xlabel("Tahmin"); ax.set_ylabel("Gercek")
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix_transformer.png")
    plt.close(fig)
    log.info("Grafik kaydedildi: confusion_matrix_transformer.png")


# ---------------------------------------------------------------------------
# Attention kayit
# ---------------------------------------------------------------------------

@torch.no_grad()
def save_attention_weights(
    model: TemporalTransformerModel,
    X_te: torch.Tensor,
    mask_te: torch.Tensor,
    y_te_np: np.ndarray,
    out_path: Path,
    device: torch.device,
) -> None:
    """Test seti attention agirliklarini kaydeder (pozitif ornekler).

    Args:
        model: Egitilmis Transformer.
        X_te: Test girdileri (N, 24, 18).
        mask_te: Test maskeleri (N, 24).
        y_te_np: Test etiketleri.
        out_path: Kayit dizini.
        device: Hesaplama cihazi.
    """
    model.eval()
    pos_idx = np.where(y_te_np == 1)[0]
    if len(pos_idx) == 0:
        log.warning("Pozitif ornek yok, attention atlaniyor.")
        return
    sample_idx = pos_idx[:min(5, len(pos_idx))]
    X_s = X_te[sample_idx].to(device)
    mask_s = mask_te[sample_idx].to(device)
    _, attn_w = model(X_s, mask_s, return_attention=True)
    # attn_w: (N, T+1) — CLS + 24 timestep; timestep kismi [1:] alinir
    attn_ts = attn_w[:, 1:].cpu().numpy() if attn_w is not None else np.zeros((len(sample_idx), 24))
    np.savez(
        out_path / "transformer_attention_weights.npz",
        X=X_te[sample_idx].cpu().numpy(),
        attn=attn_ts,
        y=y_te_np[sample_idx],
    )
    log.info("transformer_attention_weights.npz kaydedildi (%d ornek)", len(sample_idx))


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def main(
    windows_npz: str,
    splits: str,
    processed_csv: str,
    out_dir: str,
    fig_dir: str,
    models_dir: str,
    profile: str,
) -> dict:
    """Transformer egitir, degerlendirir, kaydeder.

    Args:
        windows_npz: windows_train.npz yolu.
        splits: splits.json yolu.
        processed_csv: processed_setAB.csv yolu.
        out_dir: JSON cikti dizini.
        fig_dir: PNG grafik dizini.
        models_dir: .pt model kayit dizini.
        profile: Egitim profili ('quick' veya 'standard').

    Returns:
        Metrik sozlugu.
    """
    _set_seed()
    cfg = PROFILE_CONFIGS[profile]
    log.info("Profil: %s — %s", profile, cfg)

    out_path = Path(out_dir); out_path.mkdir(parents=True, exist_ok=True)
    fig_path = Path(fig_dir); fig_path.mkdir(parents=True, exist_ok=True)
    mdl_path = Path(models_dir); mdl_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Cihaz: %s", device)

    X_tr, y_tr, mask_tr, X_val, y_val, mask_val, X_te, y_te, mask_te = \
        load_and_split(windows_npz, splits, processed_csv)

    batch_size = 128
    pos_weight_val = float((y_tr == 0).sum()) / float((y_tr == 1).sum() + 1e-9)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight_val, device=device)
    )

    tr_loader = DataLoader(
        TensorDataset(X_tr.to(device), y_tr.to(device), mask_tr.to(device)),
        batch_size=batch_size, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, y_val, mask_val),
        batch_size=batch_size * 2, shuffle=False, num_workers=0,
    )
    te_loader = DataLoader(
        TensorDataset(X_te, y_te, mask_te),
        batch_size=batch_size * 2, shuffle=False, num_workers=0,
    )

    model = TemporalTransformerModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

    history: dict[str, list] = {"train_loss": [], "val_loss": [], "val_auroc": []}
    best_auroc = -1.0
    best_state: dict = {}
    patience_ctr = 0
    patience = cfg["patience"]

    for epoch in range(1, cfg["epochs"] + 1):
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
            "[transformer] epoch=%d/%d  tr_loss=%.4f  val_loss=%.4f  val_AUROC=%.4f",
            epoch, cfg["epochs"], tr_loss, val_loss, val_auroc,
        )

        if val_auroc > best_auroc:
            best_auroc = val_auroc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                log.info("[transformer] Early stopping (patience=%d)", patience)
                break

    if best_state:
        model.load_state_dict(best_state)

    # Test degerlendirme
    _, y_te_np, y_prob_te = evaluate(model, te_loader, criterion, device)
    thr = threshold_at_specificity(y_val_np, y_prob_val)
    m = compute_metrics(y_te_np, y_prob_te, thr)
    log.info(
        "Transformer — AUROC=%.4f AUPRC=%.4f Sens=%.4f F1=%.4f thr=%.4f",
        m["auroc"], m["auprc"], m["sens_at_spec85"], m["f1"], thr,
    )

    # Kaydet
    save_train_curves(history, fig_path)
    save_confusion_matrix_fig(y_te_np, y_prob_te, thr, fig_path)
    save_attention_weights(model, X_te, mask_te, y_te_np, out_path, device)

    pt_path = mdl_path / "transformer.pt"
    torch.save(model.state_dict(), pt_path)
    log.info(".pt kaydedildi: %s", pt_path.name)

    (out_path / "transformer_metrics.json").write_text(
        json.dumps({"transformer": m}, indent=2)
    )

    # window_thresholds.json guncelle
    thr_path = mdl_path / "window_thresholds.json"
    thr_data: dict = {}
    if thr_path.exists():
        thr_data = json.loads(thr_path.read_text())
    thr_data["transformer"] = {"threshold": thr}
    thr_path.write_text(json.dumps(thr_data, indent=2))
    log.info("window_thresholds.json guncellendi — transformer=%.4f", thr)

    return m


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Temporal Transformer egitimi")
    parser.add_argument("--profile", choices=["quick", "standard"], default="quick")
    parser.add_argument("--windows-npz",   default="../../data/processed/windows_train.npz")
    parser.add_argument("--splits",        default="../../adim_3_2026-05-07/ciktilar/splits.json")
    parser.add_argument("--processed-csv", default="../../data/processed/processed_setAB.csv")
    parser.add_argument("--out-dir",       default="../ciktilar")
    parser.add_argument("--fig-dir",       default="../grafik_diagramlar")
    parser.add_argument("--models-dir",    default="../../backend/artifacts/models")
    args = parser.parse_args()
    main(
        windows_npz=args.windows_npz,
        splits=args.splits,
        processed_csv=args.processed_csv,
        out_dir=args.out_dir,
        fig_dir=args.fig_dir,
        models_dir=args.models_dir,
        profile=args.profile,
    )
