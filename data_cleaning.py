import numpy as np
import pandas as pd
from common import *

REPORT = []
def log(*args):
    s = " ".join(str(a) for a in args)
    print(s)
    REPORT.append(s)

RANGES = {
    "humidity": (0, 100),
    "temperature": (10, 40),
    "rain_sum": (0, 500),
    "wind_speed": (0, 45),
    "wind_speed_max": (0, 70),
    "cloud_cover": (0, 100),
    "surface_pressure": (900, 1050),
}
VALID_WMO = set(WMO_TO_CLASS)

df_raw, meta = load_raw()
df = df_raw.copy()
num_cols = [
    c for c in ["temperature", "rain_sum", "humidity", "wind_speed",
                "wind_speed_max", "cloud_cover", "surface_pressure"]
    if c in df.columns
]

log("=" * 70, "\nA. RINGKASAN DATASET\n", "=" * 70)
log("Jumlah baris x kolom :", df.shape)
log("Kolom               :", list(df.columns))
log("Rentang waktu        :", df["time"].min().date(), "s.d.", df["time"].max().date())
log("Jumlah lokasi        :", df["location_id"].nunique())
log("\nBaris per lokasi:\n", df.groupby("location_id").size().to_string())

log("\n" + "=" * 70, "\nB. MISSING VALUES\n", "=" * 70)
miss = pd.DataFrame({"jumlah_null": df.isna().sum(), "persen": (df.isna().mean() * 100).round(3)})
log(miss.to_string())

log("\n" + "=" * 70, "\nC. DUPLIKAT\n", "=" * 70)
log("Baris duplikat penuh                  :", int(df.duplicated().sum()))
log("Duplikat kunci (location_id + time)   :", int(df.duplicated(["location_id", "time"]).sum()))

log("\n" + "=" * 70, "\nD. NOISE / ANOMALI\n", "=" * 70)
log("D1. Nilai di luar batas fisik:")
for col, (lo, hi) in RANGES.items():
    if col in df.columns:
        n_bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        log(f"    {col:18s} rentang valid [{lo}, {hi}] -> melanggar: {n_bad}")
n_code = int((~df["weather_code"].isin(VALID_WMO) & df["weather_code"].notna()).sum())
log(f"    weather_code tidak dikenali (di luar pemetaan): {n_code}")

log("\nD2. Outlier statistik (3 x IQR, per lokasi) - hanya dilaporkan, tidak dihapus")
for col in num_cols:
    q1 = df.groupby("location_id")[col].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby("location_id")[col].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    n_out = int(((df[col] < q1 - 3 * iqr) | (df[col] > q3 + 3 * iqr)).sum())
    log(f"    {col:18s} outlier: {n_out}")

rainy_code = df["weather_code"] >= 51
inc1 = int(((df["rain_sum"] == 0) & rainy_code).sum()) if "rain_sum" in df else 0
inc2 = int(((df["rain_sum"] > 0) & ~rainy_code).sum()) if "rain_sum" in df else 0
log(f"\nD3. Inkonsistensi: kode hujan tapi rain_sum=0 -> {inc1}; rain_sum>0 tapi kode non-hujan -> {inc2}")

if "humidity" in df.columns:
    flat = 0
    for _, g in df.sort_values(["location_id", "time"]).groupby("location_id"):
        run_id = (g["humidity"] != g["humidity"].shift()).cumsum()
        flat += int((g.groupby(run_id)["humidity"].transform("size") >= 7).sum())
    log(f"D4. Baris dengan kelembapan 'macet' >=7 hari beruntun: {flat}")

log("\nD5. Celah tanggal (hari yang hilang) per lokasi:")
for loc, g in df.groupby("location_id"):
    full = pd.date_range(g["time"].min(), g["time"].max(), freq="D")
    log(f"    location_id={loc}: hari hilang = {len(full.difference(g['time']))}")

log("\n" + "=" * 70, "\nE. PROSES PEMBERSIHAN\n", "=" * 70)
n0 = len(df)

df = df.drop_duplicates().drop_duplicates(["location_id", "time"], keep="first")
df = df.dropna(subset=["location_id", "time"])
log(f"E1. Hapus duplikat & baris tanpa kunci : {n0 - len(df)} baris dibuang")

for col, (lo, hi) in RANGES.items():
    if col in df.columns:
        df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
df.loc[~df["weather_code"].isin(VALID_WMO), "weather_code"] = np.nan

parts = []
for loc, g in df.groupby("location_id"):
    g = g.set_index("time").sort_index()
    g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
    g.index.name = "time"
    g["location_id"] = loc
    g[num_cols] = g[num_cols].interpolate(method="time", limit=MAX_GAP_IMPUTE, limit_direction="both")
    parts.append(g.reset_index())
df = pd.concat(parts, ignore_index=True)

before = len(df)
req_cols = ["weather_code"] + [c for c in BASE_FEATURES if c in df.columns]
df = df.dropna(subset=req_cols)
log(f"E3/E4. Baris dibuang setelah imputasi    : {before - len(df)}")

df["weather_code"] = df["weather_code"].astype(int)
df["weather_class"] = df["weather_code"].map(WMO_TO_CLASS).astype(int)
df["weather_label"] = df["weather_class"].map(dict(enumerate(CLASS_NAMES)))
df = add_season(df)
df = add_derived_features(df)
if meta is not None:
    df = df.merge(meta[["location_id", "latitude", "longitude", "elevation"]], on="location_id", how="left")
    df["city"] = [infer_city(a, b) for a, b in zip(df["latitude"], df["longitude"])]
df = df.sort_values(["location_id", "time"]).reset_index(drop=True)

log(f"\nBaris awal {n0} -> baris bersih {len(df)}")
log("\nSisa missing value setelah pembersihan:\n", df.isna().sum().to_string())
log("\nDistribusi kategori cuaca:\n", df["weather_label"].value_counts().reindex(CLASS_NAMES).to_string())

df.to_csv(OUT_DIR / "cleaned_data.csv", index=False)
(OUT_DIR / "cleaning_report.txt").write_text("\n".join(REPORT), encoding="utf-8")
log("\nTersimpan: output/cleaned_data.csv & output/cleaning_report.txt")
