"""
TAHAP 3b - TRAINING 10-FOLD TIME-SERIES CV (14 FITUR INTI + BALANCED CALIBRATION + ENSEMBLE)
Pembaruan v4:
  - 14 fitur inti yang tajam (5 variabel mean + 5 diff harian + 2 interaksi atmosfer + 2 musiman)
  - Kapasitas model HIDDEN=96, DROPOUT=0.35 untuk memproses 5 variabel atmosfer secara optimal
  - Kalibrasi moderat (tau=0.25) & optimasi multiplier komposit (0.5 * Accuracy + 0.5 * Macro-F1)
  - Time-series Jittering ringan (sigma=0.015) pada kelas minoritas & Ensemble Fold 8-10
"""
import copy
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import *
from lstm_model import WeatherLSTM

# ---------------------- Hyperparameter Terkalibrasi -----------------------
HIDDEN, LAYERS, DROPOUT = 96, 2, 0.35
BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY = 128, 35, 6e-4, 1e-3
PATIENCE = 7
JITTER_STD = 0.015     # Augmentasi deret waktu halus pada kelas minoritas
ENSEMBLE_LAST_K = 3    # Gabungkan prediksi dari 3 fold terakhir (Fold 8, 9, 10)
# ----------------------------------------------------------------------------


class LogitAdjustedFocalLoss(nn.Module):
    """Menyeimbangkan kelas minoritas & mayoritas dengan tau moderat (0.25)."""
    def __init__(self, log_priors, tau: float = 0.25, gamma: float = 1.5, label_smoothing: float = 0.04):
        super().__init__()
        self.log_priors = log_priors
        self.tau = tau
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        adjusted_logits = logits + self.tau * self.log_priors
        ce = F.cross_entropy(adjusted_logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()


def _cal_objective(y_true: np.ndarray, pred: np.ndarray) -> float:
    acc = accuracy_score(y_true, pred)
    mf1 = f1_score(y_true, pred, average="macro", zero_division=0)
    return 0.50 * acc + 0.50 * mf1


def optimize_class_multipliers(probs: np.ndarray, y_true: np.ndarray, n_classes: int):
    """Mencari pengali probabilitas halus [0.85..1.35] pada OOF untuk menyeimbangkan Accuracy & Macro-F1."""
    multipliers = np.ones(n_classes, dtype=np.float32)
    best_obj = _cal_objective(y_true, probs.argmax(axis=1))
    for _ in range(3):
        for c in range(n_classes):
            best_m = multipliers[c]
            for cand in np.linspace(0.85, 1.35, 26):
                trial = multipliers.copy()
                trial[c] = cand
                pred = (probs * trial).argmax(axis=1)
                score = _cal_objective(y_true, pred)
                if score > best_obj:
                    best_obj = score
                    best_m = cand
            multipliers[c] = best_m
    return multipliers


set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

d = np.load(OUT_DIR / "sequences.npz")
X_all, y_all = d["X_train_all"], d["y_train_all"]
n_features = X_all.shape[2]
print(f"Dimensi input sequences: {X_all.shape} ({n_features} fitur)")

tscv = TimeSeriesSplit(n_splits=N_FOLDS, gap=WINDOW)

fold_summaries = []
oof_probs_list, oof_true_list = [], []
all_fold_artifacts = []
all_histories = {}

for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_all), start=1):
    print(f"\n{'='*65}\nFOLD {fold}/{N_FOLDS} | Train: {len(tr_idx)} sampel | Val: {len(va_idx)} sampel\n{'='*65}")
    X_tr_raw, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va_raw, y_va = X_all[va_idx], y_all[va_idx]

    # Fit StandardScaler HANYA pada data train fold ini
    mean = X_tr_raw.mean(axis=(0, 1), keepdims=True)
    scale = np.maximum(X_tr_raw.std(axis=(0, 1), keepdims=True), 1e-8)
    X_tr = ((X_tr_raw - mean) / scale).astype(np.float32)
    X_va = ((X_va_raw - mean) / scale).astype(np.float32)

    counts = np.bincount(y_tr, minlength=N_CLASSES)
    majority_cls = int(np.argmax(counts))
    priors = np.maximum(counts, 1) / counts.sum()
    log_priors = torch.tensor(np.log(priors), dtype=torch.float32, device=device)

    # Oversampling halus (eksponen 0.25) agar tidak terlalu mendistorsi distribusi mayoritas
    sample_weights = 1.0 / (np.maximum(counts[y_tr], 1) ** 0.25)
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(y_tr),
        replacement=True,
    )

    tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                           batch_size=BATCH_SIZE, sampler=sampler)
    Xv, yv = torch.tensor(X_va, device=device), torch.tensor(y_va, device=device)

    model = WeatherLSTM(n_features, N_CLASSES, HIDDEN, LAYERS, DROPOUT).to(device)
    criterion = LogitAdjustedFocalLoss(log_priors=log_priors, tau=0.25, gamma=1.5, label_smoothing=0.04)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}
    best_score = -1e9
    best_fold_f1, best_fold_acc, best_fold_loss, best_epoch = -1.0, -1.0, 1e9, 1
    best_state, best_va_probs, wait = None, None, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        run_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            if JITTER_STD > 0:
                minority_mask = (yb != majority_cls).view(-1, 1, 1)
                xb = xb + torch.randn_like(xb) * JITTER_STD * minority_mask

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            run_loss += loss.item() * len(xb)
        tr_loss = run_loss / len(tr_loader.dataset)

        model.eval()
        with torch.no_grad():
            logits = model(Xv)
            va_loss = criterion(logits, yv).item()
            va_probs = torch.softmax(logits, dim=1).cpu().numpy()
            pred = va_probs.argmax(axis=1)

        va_acc = float((pred == y_va).mean())
        va_f1 = float(f1_score(y_va, pred, average="macro", zero_division=0))
        scheduler.step(va_loss)

        for k, v in zip(history, [tr_loss, va_loss, va_acc, va_f1]):
            history[k].append(float(v))

        # Skor komposit seimbang antara Accuracy, Macro-F1, dan generalisasi Val Loss
        composite_score = 0.50 * va_acc + 0.50 * va_f1 - 0.12 * va_loss

        if composite_score > best_score:
            best_score = composite_score
            best_fold_f1 = va_f1
            best_fold_acc = va_acc
            best_fold_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_va_probs = va_probs
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stopping di epoch {epoch:2d} | Checkpoint Epoch {best_epoch:2d} "
                      f"(Val Loss: {best_fold_loss:.4f}, Val Acc: {best_fold_acc:.4f}, Val Macro-F1: {best_fold_f1:.4f})")
                break
    else:
        print(f"  Selesai {EPOCHS} epoch | Checkpoint Epoch {best_epoch:2d} "
              f"(Val Loss: {best_fold_loss:.4f}, Val Acc: {best_fold_acc:.4f}, Val Macro-F1: {best_fold_f1:.4f})")

    best_pred = best_va_probs.argmax(axis=1)
    fold_acc = float((best_pred == y_va).mean())
    fold_bal_acc = float(balanced_accuracy_score(y_va, best_pred))

    oof_probs_list.append(best_va_probs)
    oof_true_list.append(y_va)
    all_histories[fold] = history

    fold_summaries.append({
        "fold": fold,
        "best_epoch": int(best_epoch),
        "train_samples": int(len(tr_idx)),
        "val_samples": int(len(va_idx)),
        "val_loss": float(best_fold_loss),
        "val_accuracy": fold_acc,
        "val_balanced_accuracy": fold_bal_acc,
        "val_macro_f1": best_fold_f1,
    })

    all_fold_artifacts.append({
        "fold": fold,
        "state_dict": best_state,
        "scaler_mean": mean.squeeze().tolist(),
        "scaler_scale": scale.squeeze().tolist(),
        "val_accuracy": fold_acc,
        "val_macro_f1": best_fold_f1,
    })

oof_probs = np.concatenate(oof_probs_list, axis=0)
oof_true = np.concatenate(oof_true_list, axis=0)
class_multipliers = optimize_class_multipliers(oof_probs, oof_true, N_CLASSES)
oof_cal_pred = (oof_probs * class_multipliers).argmax(axis=1)
oof_cal_acc = float(accuracy_score(oof_true, oof_cal_pred))
oof_cal_f1 = float(f1_score(oof_true, oof_cal_pred, average="macro", zero_division=0))

ensemble_members = all_fold_artifacts[-ENSEMBLE_LAST_K:]
best_single = max(ensemble_members, key=lambda x: 0.5 * x["val_accuracy"] + 0.5 * x["val_macro_f1"])
best_fold_num = best_single["fold"]

checkpoint_payload = {
    "state_dict": best_single["state_dict"],
    "best_fold": best_fold_num,
    "scaler_mean": best_single["scaler_mean"],
    "scaler_scale": best_single["scaler_scale"],
    "ensemble_models": ensemble_members,
    "class_multipliers": class_multipliers.tolist(),
    "config": {
        "n_features": n_features,
        "n_classes": N_CLASSES,
        "hidden": HIDDEN,
        "layers": LAYERS,
        "dropout": DROPOUT,
    },
}
torch.save(checkpoint_payload, OUT_DIR / "lstm_best.pt")

meta_path = OUT_DIR / "prep_meta.json"
meta = json.loads(meta_path.read_text(encoding="utf-8"))
meta["mean"] = best_single["scaler_mean"]
meta["scale"] = best_single["scaler_scale"]
meta["class_multipliers"] = class_multipliers.tolist()
meta["ensemble_folds"] = [m["fold"] for m in ensemble_members]
meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

f1s = [f["val_macro_f1"] for f in fold_summaries]
accs = [f["val_accuracy"] for f in fold_summaries]
bals = [f["val_balanced_accuracy"] for f in fold_summaries]

cv_report = {
    "n_folds": N_FOLDS,
    "n_features": n_features,
    "ensemble_folds": [m["fold"] for m in ensemble_members],
    "mean_val_accuracy": float(np.mean(accs)),
    "std_val_accuracy": float(np.std(accs)),
    "mean_val_balanced_accuracy": float(np.mean(bals)),
    "std_val_balanced_accuracy": float(np.std(bals)),
    "mean_val_macro_f1": float(np.mean(f1s)),
    "std_val_macro_f1": float(np.std(f1s)),
    "oof_calibrated_accuracy": oof_cal_acc,
    "oof_calibrated_macro_f1": oof_cal_f1,
    "best_fold": best_fold_num,
    "class_multipliers": dict(zip(CLASS_NAMES, np.round(class_multipliers, 3).tolist())),
    "folds": fold_summaries,
}

with open(OUT_DIR / "fold_results.json", "w", encoding="utf-8") as f:
    json.dump(cv_report, f, indent=2)
with open(OUT_DIR / "training_history.json", "w", encoding="utf-8") as f:
    json.dump(all_histories[best_fold_num], f, indent=2)

print("\n" + "=" * 65)
print("RINGKASAN 10-FOLD TIME-SERIES CROSS-VALIDATION (14 FITUR TERKALIBRASI)")
print("=" * 65)
print(f"Mean Val Accuracy          : {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
print(f"Mean Val Balanced Accuracy : {np.mean(bals):.4f} +/- {np.std(bals):.4f}")
print(f"Mean Val Macro-F1          : {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")
print(f"OOF Calibrated Accuracy    : {oof_cal_acc:.4f}")
print(f"OOF Calibrated Macro-F1    : {oof_cal_f1:.4f}")
print(f"Ensemble Model Aktif       : Fold {[m['fold'] for m in ensemble_members]} (Utama: Fold {best_fold_num})")
print(f"Kalibrasi Pengali Kelas    : {cv_report['class_multipliers']}")

bh = all_histories[best_fold_num]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(bh["train_loss"], label="Train loss")
ax[0].plot(bh["val_loss"], label="Val loss")
ax[0].set(title=f"Kurva Loss (Fold #{best_fold_num})", xlabel="Epoch", ylabel="Loss")
ax[0].legend()
ax[1].plot(bh["val_acc"], label="Val accuracy")
ax[1].plot(bh["val_macro_f1"], label="Val macro-F1")
ax[1].set(title="Kurva Performa Validasi", xlabel="Epoch")
ax[1].legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "training_curves.png", dpi=200)
