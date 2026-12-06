import json
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import *
from lstm_model import WeatherLSTM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

d = np.load(OUT_DIR / "sequences.npz")
X_te_raw, y_te = d["X_test"], d["y_test"]
test_dates, test_loc = d["test_dates"], d["test_loc"]
n_features = X_te_raw.shape[2]

ckpt = torch.load(OUT_DIR / "lstm_best.pt", map_location=device)
cfg = ckpt["config"]
multipliers = np.array(ckpt.get("class_multipliers", [1.0] * N_CLASSES), dtype=np.float32)

ensemble_members = ckpt.get("ensemble_models", [{
    "fold": ckpt.get("best_fold", 1),
    "state_dict": ckpt["state_dict"],
    "scaler_mean": ckpt["scaler_mean"],
    "scaler_scale": ckpt["scaler_scale"],
}])

probs_sum = np.zeros((len(y_te), N_CLASSES), dtype=np.float32)
for member in ensemble_members:
    mean = np.array(member["scaler_mean"], dtype=np.float32).reshape(1, 1, -1)
    scale = np.array(member["scaler_scale"], dtype=np.float32).reshape(1, 1, -1)
    X_te_scaled = (X_te_raw - mean) / scale

    model = WeatherLSTM(
        n_features=n_features,
        n_classes=N_CLASSES,
        hidden=cfg["hidden"],
        layers=cfg["layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(member["state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X_te_scaled, dtype=torch.float32, device=device))
        probs_sum += torch.softmax(logits, dim=1).cpu().numpy()

avg_probs = probs_sum / len(ensemble_members)
cal_probs = avg_probs * multipliers
cal_probs /= cal_probs.sum(axis=1, keepdims=True)
pred = cal_probs.argmax(axis=1)

pred_df = pd.DataFrame({
    "time": test_dates,
    "location_id": test_loc,
    "actual_class": y_te,
    "actual_label": [CLASS_NAMES[i] for i in y_te],
    "pred_class": pred,
    "pred_label": [CLASS_NAMES[i] for i in pred],
})
for idx_c, cname in enumerate(CLASS_NAMES):
    pred_df[f"prob_{cname}"] = np.round(cal_probs[:, idx_c], 4)
pred_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)

labels = list(range(N_CLASSES))
metrics = {
    "ensemble_folds": [int(m["fold"]) for m in ensemble_members],
    "accuracy": float(accuracy_score(y_te, pred)),
    "off_by_one_accuracy": float((np.abs(y_te - pred) <= 1).mean()),
    "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
    "macro_f1": float(f1_score(y_te, pred, average="macro", labels=labels, zero_division=0)),
    "weighted_f1": float(f1_score(y_te, pred, average="weighted", labels=labels, zero_division=0)),
    "baseline_majority_accuracy": float((y_te == np.bincount(y_te).argmax()).mean()),
}

print("\n=== HASIL PENGUJIAN ENSEMBLE BiLSTM (DATA TEST - 6 KELAS) ===")
for k, v in metrics.items():
    print(f"{k:28s} : {v:.4f}" if isinstance(v, float) else f"{k:28s} : {v}")

print("\n=== CLASSIFICATION REPORT (6 KELAS BMKG) ===")
print(classification_report(y_te, pred, labels=labels, target_names=CLASS_NAMES, zero_division=0))

with open(OUT_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

cm = confusion_matrix(y_te, pred, labels=labels)
cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=300)
for ax, mat, title, fmt in [
    (axes[0], cm, "Confusion Matrix (jumlah)", "d"),
    (axes[1], cm_norm, "Confusion Matrix (dinormalisasi per kelas aktual)", ".2f"),
]:
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=(1.0 if fmt == ".2f" else None))
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title)
    thresh = mat.max() / 2.0
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            val = format(mat[i, j], fmt)
            ax.text(
                j, i, val,
                ha="center", va="center",
                color="white" if mat[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.tight_layout()
cm_path = OUT_DIR / "confusion_matrix_lstm.png"
plt.savefig(cm_path, dpi=300)
plt.close()
print(f"Confusion matrix disimpan ke: {cm_path}")

label_map = {
    "accuracy": "Accuracy\n(Exact Match)",
    "off_by_one_accuracy": "Off-by-One\nAccuracy (+/-1)",
    "balanced_accuracy": "Balanced\nAccuracy",
    "macro_f1": "Macro-F1",
    "weighted_f1": "Weighted-F1",
    "baseline_majority_accuracy": "Baseline\nMajority",
}

keys = [k for k in label_map if k in metrics]
labels_plot = [label_map[k] for k in keys]
values_plot = [metrics[k] * 100 for k in keys]
colors = ["#2b5c8f", "#1b9e77", "#4e79a7", "#f28e2b", "#76b7b2", "#9c9c9c"]

fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
bars = ax.bar(labels_plot, values_plot, color=colors[:len(keys)], width=0.55, edgecolor="black", linewidth=0.6)

ax.set_ylim(0, 105)
ax.set_ylabel("Skor (%)", fontsize=11)
ax.set_title("Ringkasan Performa Pengujian Ensemble BiLSTM 10-Fold (Data Test)", fontsize=13, fontweight="bold", pad=12)
ax.grid(axis="y", linestyle="--", alpha=0.4)
ax.set_axisbelow(True)

for bar, val in zip(bars, values_plot):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        val + 1.8,
        f"{val:.2f}%",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )

plt.tight_layout()
chart_path = OUT_DIR / "test_metrics_chart.png"
plt.savefig(chart_path, dpi=300)
plt.close()
print(f"Grafik metrik pengujian disimpan ke: {chart_path}")
