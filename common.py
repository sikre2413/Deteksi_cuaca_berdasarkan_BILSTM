import io
import re
import random
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "open-meteo.csv"
OUT_DIR = BASE_DIR / "output"
OUT_DIR.mkdir(exist_ok=True)

SEED = 42
TRAIN_RATIO = 0.90
N_FOLDS = 10
WINDOW = 7
MAX_GAP_IMPUTE = 3

# Semua parameter utama konsisten menggunakan nilai rata-rata harian (mean)
BASE_FEATURES = ["humidity", "wind_speed", "temperature", "cloud_cover", "surface_pressure"]
USE_SEASONAL = True
USE_RAIN_AS_FEATURE = False  # JANGAN diaktifkan: weather_code diturunkan dari curah hujan -> data leakage

WMO_TO_CLASS = {
    0: 0, 1: 0,            # Cerah
    2: 1,                  # Cerah Berawan
    3: 2,                  # Berawan
    51: 3, 53: 3, 61: 3,   # Hujan Ringan
    55: 4, 63: 4,          # Hujan Sedang
    65: 5,                 # Hujan Lebat
}
CLASS_NAMES = ["Cerah", "Cerah Berawan", "Berawan", "Hujan Ringan", "Hujan Sedang", "Hujan Lebat"]
N_CLASSES = len(CLASS_NAMES)

CITY_COORDS = {
    "Jakarta": (-6.2088, 106.8456), "Bandung": (-6.9175, 107.6191),
    "Yogyakarta": (-7.7956, 110.3695), "Semarang": (-6.9667, 110.4167),
    "Surabaya": (-7.2575, 112.7521),
}

_RENAME = {
    "weather_code": "weather_code",
    "temperature_2m_mean": "temperature",
    "rain_sum": "rain_sum",
    "cloud_cover_mean": "cloud_cover",
    "relative_humidity_2m_mean": "humidity",
    "surface_pressure_mean": "surface_pressure",
    "wind_speed_10m_mean": "wind_speed",
    "wind_speed_10m_max": "wind_speed_max",
}


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _strip_unit(col: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", col).strip()


def load_raw(path=RAW_CSV):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("location_id,time")]
    if not starts:
        raise ValueError("Header data 'location_id,time,...' tidak ditemukan.")
    i = starts[0]
    meta_lines = [l for l in lines[:i] if l.strip()]
    meta = pd.read_csv(io.StringIO("\n".join(meta_lines))) if meta_lines else None
    data = pd.read_csv(io.StringIO("\n".join(lines[i:])))
    data.columns = [_RENAME.get(_strip_unit(c), _strip_unit(c)) for c in data.columns]
    data["time"] = pd.to_datetime(data["time"], errors="coerce")
    return data, meta


def infer_city(lat, lon):
    return min(CITY_COORDS, key=lambda c: (CITY_COORDS[c][0] - lat) ** 2 + (CITY_COORDS[c][1] - lon) ** 2)


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    doy = df["time"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ekstraksi tren perubahan harian (_diff) & fitur interaksi fisika atmosfer."""
    df = df.sort_values(["location_id", "time"]).reset_index(drop=True)
    for col in [c for c in BASE_FEATURES if c in df.columns]:
        g = df.groupby("location_id")[col]
        df[f"{col}_diff"] = g.diff().fillna(0.0)

    if "temperature" in df.columns and "humidity" in df.columns:
        dew_point = df["temperature"] - ((100.0 - df["humidity"]) / 5.0)
        df["dew_spread"] = df["temperature"] - dew_point
    if "cloud_cover" in df.columns and "humidity" in df.columns:
        df["cloud_humidity_idx"] = (df["cloud_cover"] / 100.0) * (df["humidity"] / 100.0)
    return df


def get_features(df: pd.DataFrame):
    """Total 14 fitur inti yang tajam tanpa noise berlebih:
    5 base + 5 diff + 2 interaksi (dew_spread, cloud_humidity_idx) + 2 musiman (doy_sin, doy_cos).
    """
    base = [c for c in BASE_FEATURES if c in df.columns]
    if not any(c.startswith("wind_speed") for c in base):
        print("[PERINGATAN] Kolom kecepatan angin TIDAK ADA di dataset.")
    feats = list(base)
    for c in base:
        if f"{c}_diff" in df.columns:
            feats.append(f"{c}_diff")
    for extra in ["dew_spread", "cloud_humidity_idx"]:
        if extra in df.columns:
            feats.append(extra)
    if USE_RAIN_AS_FEATURE:
        feats.append("rain_sum")
    if USE_SEASONAL:
        feats += ["doy_sin", "doy_cos"]
    return feats


def make_windows(df: pd.DataFrame, feats, window: int = WINDOW):
    """Sliding window per lokasi. Input: hari [t-window, t-1] -> Target: kelas cuaca hari t."""
    Xs, ys, ds, ls = [], [], [], []
    for loc, g in df.sort_values(["location_id", "time"]).groupby("location_id"):
        F = g[feats].to_numpy(np.float32)
        y = g["weather_class"].to_numpy(np.int64)
        t = g["time"].to_numpy("datetime64[D]")
        n = len(g)
        if n <= window:
            continue
        idx = np.arange(n - window)
        idx = idx[(t[idx + window] - t[idx]) == np.timedelta64(window, "D")]
        if len(idx) == 0:
            continue
        Xs.append(np.stack([F[i:i + window] for i in idx]))
        ys.append(y[idx + window])
        ds.append(t[idx + window])
        ls.append(np.full(len(idx), loc))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ds), np.concatenate(ls)
