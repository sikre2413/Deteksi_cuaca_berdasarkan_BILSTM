"""90% Train : 10% Test, berdasarkan URUTAN WAKTU"""
import numpy as np
import pandas as pd
from common import *

df = pd.read_csv(OUT_DIR / "cleaned_data.csv", parse_dates=["time"])

dates = np.sort(df["time"].unique())
cut_date = dates[int(len(dates) * TRAIN_RATIO)]

train = df[df["time"] < cut_date].copy()
test = df[df["time"] >= cut_date].copy()

print(f"Tanggal potong : {pd.Timestamp(cut_date).date()}")
print(f"Train : {len(train):6d} baris | {train['time'].min().date()} s.d. {train['time'].max().date()} "
      f"({len(train) / len(df):.1%})")
print(f"Test  : {len(test):6d} baris | {test['time'].min().date()} s.d. {test['time'].max().date()} "
      f"({len(test) / len(df):.1%})")
assert train["time"].max() < test["time"].min(), "Tumpang tindih waktu train/test!"

dist = pd.DataFrame({
    "train_%": (train["weather_label"].value_counts(normalize=True).reindex(CLASS_NAMES) * 100).round(2),
    "test_%": (test["weather_label"].value_counts(normalize=True).reindex(CLASS_NAMES) * 100).round(2),
})
print("\nDistribusi kelas (%):\n", dist.to_string())

train.to_csv(OUT_DIR / "train.csv", index=False)
test.to_csv(OUT_DIR / "test.csv", index=False)
print("\nTersimpan: output/train.csv & output/test.csv")
