import json
import numpy as np
import pandas as pd
from common import *

train = pd.read_csv(OUT_DIR / "train.csv", parse_dates=["time"])
test = pd.read_csv(OUT_DIR / "test.csv", parse_dates=["time"])

feats = get_features(train)
print(f"Fitur input ({len(feats)} fitur):", feats)
print("Window      :", WINDOW, "hari | Jumlah kelas:", N_CLASSES)

X_all, y_all, d_all, l_all = make_windows(train, feats, WINDOW)
X_te, y_te, d_te, l_te = make_windows(test, feats, WINDOW)

order = np.argsort(d_all)
X_all, y_all, d_all, l_all = X_all[order], y_all[order], d_all[order], l_all[order]

print(f"\nTotal Pool Train (untuk 10-Fold) : X={X_all.shape} | y={y_all.shape}")
print(f"Final Test Set (10% Terakhir)    : X={X_te.shape}  | y={y_te.shape}")
print("\nDistribusi sampel per kelas (Pool Train / Final Test):")
for k, name in enumerate(CLASS_NAMES):
    print(f"  {k} {name:14s} : {np.sum(y_all == k):6d} / {np.sum(y_te == k):6d}")

np.savez_compressed(
    OUT_DIR / "sequences.npz",
    X_train_all=X_all,
    y_train_all=y_all,
    train_dates=d_all.astype("datetime64[D]").astype(str),
    train_loc=l_all,
    X_test=X_te,
    y_test=y_te,
    test_dates=d_te.astype("datetime64[D]").astype(str),
    test_loc=l_te,
)

with open(OUT_DIR / "prep_meta.json", "w", encoding="utf-8") as f:
    json.dump({"features": feats, "window": WINDOW, "class_names": CLASS_NAMES}, f, indent=2)

print("\nTersimpan: output/sequences.npz & output/prep_meta.json")
