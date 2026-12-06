import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    import torch
    from lstm_model import WeatherLSTM
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

OUT_DIR = Path(__file__).resolve().parent / "output"
DAYS_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
MONTHS_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
# (humidity, wind_speed, temperature, cloud_cover, surface_pressure)
DEFAULT_CLIM = (80.0, 2.5, 27.0, 75.0, 1009.0)
ALL_JAVA = "Rata-rata Pulau Jawa (5 kota)"

V4_FEATURES = [
    "humidity",
    "wind_speed",
    "temperature",
    "cloud_cover",
    "surface_pressure",
    "humidity_diff",
    "wind_speed_diff",
    "temperature_diff",
    "cloud_cover_diff",
    "surface_pressure_diff",
    "dew_spread",
    "cloud_humidity_idx",
    "doy_sin",
    "doy_cos",
]

DEFAULT_META = {
    "features": V4_FEATURES,
    "window": 7,
    "mean": None,
    "scale": None,
    "class_names": ["Cerah", "Cerah Berawan", "Berawan", "Hujan Ringan", "Hujan Sedang", "Hujan Lebat"],
    "class_multipliers": [0.85, 0.85, 0.85, 1.07, 1.03, 1.21],
}

# Pemetaan label tampilan ke kategori WMO (sekaligus menjaga kompatibilitas jika prep_meta.json memakai nama Indonesia/Inggris)
DISPLAY_NAMES = {
    "Cerah": "Cerah (Clear)",
    "Cerah Berawan": "Cerah Berawan (Partly Cloudy)",
    "Berawan": "Berawan (Overcast)",
    "Hujan Ringan": "Hujan Ringan (Light Rain)",
    "Hujan Sedang": "Hujan Sedang (Moderate Rain)",
    "Hujan Lebat": "Hujan Lebat (Heavy Rain)",
    "Clear": "Cerah (Clear)",
    "Partly Cloudy": "Cerah Berawan (Partly Cloudy)",
    "Overcast": "Berawan (Overcast)",
    "Light Rain": "Hujan Ringan (Light Rain)",
    "Moderate Rain": "Hujan Sedang (Moderate Rain)",
    "Heavy Rain": "Hujan Lebat (Heavy Rain)",
}

COLORS = {
    "Cerah": "#F6B93B",
    "Cerah Berawan": "#78B7E6",
    "Berawan": "#95A5A6",
    "Hujan Ringan": "#4A90D9",
    "Hujan Sedang": "#2E5FA8",
    "Hujan Lebat": "#6C3FA0",
    "Clear": "#F6B93B",
    "Partly Cloudy": "#78B7E6",
    "Overcast": "#95A5A6",
    "Light Rain": "#4A90D9",
    "Moderate Rain": "#2E5FA8",
    "Heavy Rain": "#6C3FA0",
}

EMOJIS = {
    "Cerah": "☀️",
    "Cerah Berawan": "🌤️",
    "Berawan": "☁️",
    "Hujan Ringan": "🌦️",
    "Hujan Sedang": "🌧️",
    "Hujan Lebat": "☔",
    "Clear": "☀️",
    "Partly Cloudy": "🌤️",
    "Overcast": "☁️",
    "Light Rain": "🌦️",
    "Moderate Rain": "🌧️",
    "Heavy Rain": "☔",
}


def disp_name(raw_name: str) -> str:
    return DISPLAY_NAMES.get(raw_name, raw_name)


def is_rain_class(raw_name: str) -> bool:
    return raw_name.startswith("Hujan") or "Rain" in raw_name


@st.cache_resource(show_spinner="Memuat model ensemble v4...")
def load_artifacts():
    meta_p, ckpt_p = OUT_DIR / "prep_meta.json", OUT_DIR / "lstm_best.pt"
    fold_p = OUT_DIR / "fold_results.json"
    fold_info = json.loads(fold_p.read_text(encoding="utf-8")) if fold_p.exists() else None

    if not TORCH_OK:
        return {"mode": "demo", "reason": "PyTorch atau lstm_model.py belum terbaca.", "meta": DEFAULT_META, "fold_info": fold_info}
    if not (meta_p.exists() and ckpt_p.exists()):
        return {
            "mode": "demo",
            "reason": "File output/lstm_best.pt atau output/prep_meta.json belum ada. Jalankan training v4 terlebih dahulu.",
            "meta": DEFAULT_META,
            "fold_info": fold_info,
        }

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    ckpt = torch.load(ckpt_p, map_location="cpu")
    cfg = ckpt["config"]

    members = ckpt.get("ensemble_models", [{
        "fold": ckpt.get("best_fold", 1),
        "state_dict": ckpt["state_dict"],
        "scaler_mean": ckpt["scaler_mean"],
        "scaler_scale": ckpt["scaler_scale"],
    }])

    loaded_ensemble = []
    for m in members:
        model = WeatherLSTM(
            n_features=cfg["n_features"],
            n_classes=cfg["n_classes"],
            hidden=cfg["hidden"],
            layers=cfg["layers"],
            dropout=cfg["dropout"],
        )
        model.load_state_dict(m["state_dict"])
        model.eval()
        loaded_ensemble.append({
            "fold": m["fold"],
            "model": model,
            "mean": np.array(m["scaler_mean"], dtype=np.float32),
            "scale": np.array(m["scaler_scale"], dtype=np.float32),
        })

    return {"mode": "model", "reason": "", "meta": meta, "ensemble": loaded_ensemble, "cfg": cfg, "fold_info": fold_info}


@st.cache_data(show_spinner=False)
def load_climatology():
    p = OUT_DIR / "train.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["time"])
    if not all(c in df.columns for c in ["humidity", "wind_speed", "temperature"]):
        return None

    if "cloud_cover" not in df.columns:
        df["cloud_cover"] = 75.0
    if "surface_pressure" not in df.columns:
        df["surface_pressure"] = 1009.0

    df = df.rename(columns={
        "humidity": "h",
        "wind_speed": "ws",
        "temperature": "t",
        "cloud_cover": "cc",
        "surface_pressure": "sp",
    })
    df["month"] = df["time"].dt.month

    def monthly(g):
        return g.groupby("month")[["h", "ws", "t", "cc", "sp"]].mean().reindex(range(1, 13)).interpolate().bfill().ffill()

    per_city = {c: monthly(g) for c, g in df.groupby("city")} if "city" in df.columns else {}
    return {"all": monthly(df), "city": per_city}


def make_clim_fn(clim, city):
    def fn(month):
        if clim is None:
            return DEFAULT_CLIM
        tbl = clim["city"].get(city, clim["all"]) if city != ALL_JAVA else clim["all"]
        r = tbl.loc[month]
        return float(r["h"]), float(r["ws"]), float(r["t"]), float(r["cc"]), float(r["sp"])
    return fn


def build_row(feats, d, h, ws, t, cc, sp, hist_dict):
    """Menyusun vektor 14 fitur harian v4 tanpa fitur rolling 3 hari."""
    doy = d.timetuple().tm_yday
    dew_point = t - ((100.0 - h) / 5.0)
    vals = {
        "humidity": h,
        "wind_speed": ws,
        "temperature": t,
        "cloud_cover": cc,
        "surface_pressure": sp,
        "dew_spread": t - dew_point,
        "cloud_humidity_idx": (cc / 100.0) * (h / 100.0),
        "doy_sin": math.sin(2 * math.pi * doy / 365.25),
        "doy_cos": math.cos(2 * math.pi * doy / 365.25),
    }
    for name, cur in [("humidity", h), ("wind_speed", ws), ("temperature", t), ("cloud_cover", cc), ("surface_pressure", sp)]:
        seq = hist_dict[name]
        vals[f"{name}_diff"] = 0.0 if len(seq) == 0 else (cur - seq[-1])

    row = []
    for f in feats:
        if f in vals:
            row.append(vals[f])
        else:
            raise KeyError(f"Fitur '{f}' tidak didukung oleh aplikasi v4.")
    return np.array(row, dtype=np.float64)


def demo_probs(h, ws, cc, d, k):
    if k != 6:
        return np.full(k, 1.0 / k)
    doy = d.timetuple().tm_yday
    z = (h - 75) / 8 + (cc - 65) / 25 + 0.6 * math.cos(2 * math.pi * (doy - 15) / 365.25) + 0.1 * ws
    centers = np.array([-2.2, -1.1, 0.0, 1.0, 2.0, 3.2])
    s = -((z - centers) ** 2) / (2 * 0.8 ** 2)
    e = np.exp(s - s.max())
    return e / e.sum()


def predict_one(art, window_raw, h, ws, cc, d):
    meta = art["meta"]
    if art["mode"] == "model":
        probs_sum = np.zeros(len(meta["class_names"]), dtype=np.float32)
        for member in art["ensemble"]:
            X = (window_raw - member["mean"]) / member["scale"]
            with torch.no_grad():
                logits = member["model"](torch.tensor(X[None], dtype=torch.float32))
                probs_sum += torch.softmax(logits, dim=1)[0].numpy()

        probs = probs_sum / len(art["ensemble"])
        if "class_multipliers" in meta and meta["class_multipliers"] is not None:
            mult = np.array(meta["class_multipliers"], dtype=np.float32)
            probs = probs * mult
            probs /= probs.sum()
        return probs

    return demo_probs(h, ws, cc, d, len(meta["class_names"]))


def run_forecast(art, start, h0, ws0, cc0, sp0, clim_fn, phi):
    meta = art["meta"]
    feats, W = meta["features"], meta["window"]
    hist_rows = []
    hist_dict = {"humidity": [], "wind_speed": [], "temperature": [], "cloud_cover": [], "surface_pressure": []}

    for k in range(W, 0, -1):
        d = start - timedelta(days=k)
        _, _, ct, _, _ = clim_fn(d.month)
        hist_rows.append(build_row(feats, d, h0, ws0, ct, cc0, sp0, hist_dict))
        hist_dict["humidity"].append(h0)
        hist_dict["wind_speed"].append(ws0)
        hist_dict["temperature"].append(ct)
        hist_dict["cloud_cover"].append(cc0)
        hist_dict["surface_pressure"].append(sp0)

    h, ws, cc, sp = h0, ws0, cc0, sp0
    probs, used = [], []
    for i in range(7):
        d = start + timedelta(days=i)
        used.append((h, ws, cc, sp))
        probs.append(predict_one(art, np.stack(hist_rows[-W:]), h, ws, cc, d))

        ch, cws, ct, ccc, csp = clim_fn(d.month)
        h = float(np.clip(ch + phi * (h - ch), 0, 100))
        ws = max(0.0, cws + phi * (ws - cws))
        cc = float(np.clip(ccc + phi * (cc - ccc), 0, 100))
        sp = float(csp + phi * (sp - csp))

        hist_rows.append(build_row(feats, d, h, ws, ct, cc, sp, hist_dict))
        hist_dict["humidity"].append(h)
        hist_dict["wind_speed"].append(ws)
        hist_dict["temperature"].append(ct)
        hist_dict["cloud_cover"].append(cc)
        hist_dict["surface_pressure"].append(sp)

    return np.array(probs), used


def stretch(fn, *args, **kwargs):
    try:
        return fn(*args, width="stretch", **kwargs)
    except TypeError:
        return fn(*args, use_container_width=True, **kwargs)


def color_of(name):
    return COLORS.get(name, "#7F8C8D")


def cards_html(start, probs, names):
    parts = ['<div class="wgrid">']
    for i in range(7):
        d = start + timedelta(days=i)
        k = int(np.argmax(probs[i]))
        raw_n = names[k]
        c, label = color_of(raw_n), disp_name(raw_n)
        horizon_tag = "Validasi t+1" if i == 0 else f"Rekursif t+{i+1}"
        parts.append(
            f'<div class="wcard" style="border-top:6px solid {c}">'
            f'<div class="wday">{DAYS_ID[d.weekday()]}</div>'
            f'<div class="wdate">{d.day} {MONTHS_ID[d.month - 1]} {d.year}</div>'
            f'<div style="font-size:0.70rem;opacity:0.55;margin-top:2px">{horizon_tag}</div>'
            f'<div class="wemoji">{EMOJIS.get(raw_n, "🌡️")}</div>'
            f'<div class="wcat" style="color:{c}">{label}</div>'
            f'<div class="wprob">Peluang {probs[i][k] * 100:.0f}%</div></div>'
        )
    parts.append("</div>")
    return "".join(parts)


CSS = """
<style>
.wgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin:8px 0 18px 0}
.wcard{background:rgba(128,128,128,0.09);border-radius:14px;padding:14px 10px;text-align:center}
.wday{font-weight:700;font-size:1.05rem}
.wdate{font-size:0.78rem;opacity:0.65}
.wemoji{font-size:2.4rem;margin:6px 0 2px 0}
.wcat{font-weight:700;font-size:0.90rem;line-height:1.25}
.wprob{font-size:0.8rem;opacity:0.7;margin-top:4px}
</style>
"""


def day_labels(start):
    return [
        f"{DAYS_ID[(start + timedelta(days=i)).weekday()]}<br>{(start + timedelta(days=i)).day} "
        f"{MONTHS_ID[(start + timedelta(days=i)).month - 1]}"
        for i in range(7)
    ]


def fig_stacked(start, probs, names):
    fig = go.Figure()
    for k, raw_n in enumerate(names):
        label = disp_name(raw_n)
        fig.add_trace(go.Bar(
            name=label,
            x=day_labels(start),
            y=probs[:, k] * 100,
            marker_color=color_of(raw_n),
            hovertemplate=f"{label}: " + "%{y:.1f}%<extra></extra>",
        ))
    fig.update_layout(
        barmode="stack",
        yaxis=dict(title="Peluang (%)", range=[0, 100]),
        legend=dict(orientation="h", y=-0.25),
        margin=dict(t=30, b=10),
        title="Peluang Tiap Kategori Cuaca per Hari (6 Kategori WMO)",
    )
    return fig


def fig_heatmap(start, probs, names):
    z = probs.T * 100
    labels = [disp_name(n) for n in names]
    fig = go.Figure(go.Heatmap(
        z=z,
        x=day_labels(start),
        y=labels,
        colorscale="Blues",
        zmin=0,
        zmax=100,
        text=np.round(z).astype(int).astype(str),
        texttemplate="%{text}%",
        hovertemplate="%{y} - %{x}: %{z:.1f}%<extra></extra>",
        colorbar=dict(title="%"),
    ))
    fig.update_layout(
        yaxis=dict(autorange="reversed"),
        margin=dict(t=30, b=10),
        title="Peta Panas Peluang Cuaca (Kategori WMO x Hari)",
    )
    return fig


def fig_weekly(probs, names):
    m = probs.mean(axis=0) * 100
    order = np.argsort(m)
    fig = go.Figure(go.Bar(
        x=m[order],
        y=[disp_name(names[i]) for i in order],
        orientation="h",
        marker_color=[color_of(names[i]) for i in order],
        text=[f"{v:.1f}%" for v in m[order]],
        textposition="outside",
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        xaxis=dict(title="Rata-rata peluang selama 7 hari (%)", range=[0, max(100, m.max() + 10)]),
        margin=dict(t=30, b=10),
        title="Kemungkinan Kemunculan Tiap Jenis Cuaca (7 Hari)",
    )
    return fig


st.set_page_config(page_title="Prediksi Cuaca Pulau Jawa (v4)", page_icon="🌦️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

art = load_artifacts()
meta = art["meta"]
names = meta["class_names"]
clim = load_climatology()
cities = sorted(clim["city"].keys()) if clim and clim["city"] else []

st.title("🌦️ Prediksi Cuaca 7 Hari Pulau Jawa")
st.markdown(
    "**Penerapan Deep Learning (2-Layer Bidirectional LSTM + Temporal Attention, 10-Fold CV) "
    "Berbasis Parameter Atmosfer Rata-Rata Harian**"
)

with st.sidebar:
    st.header("ℹ️ Informasi Model (v4)")
    if art["mode"] == "model":
        folds_active = [m["fold"] for m in art["ensemble"]]
        st.success(f"Ensemble BiLSTM v4 aktif (Fold {folds_active} — file `.pt`).")
    else:
        st.warning(f"MODE DEMO aktif. {art['reason']}")

    fold_info = art.get("fold_info")
    if fold_info:
        st.info(
            f"**Validasi:** {fold_info['n_folds']}-Fold Expanding-Window Time-Series CV\n\n"
            f"**Ensemble Aktif:** Soft-voting Fold {fold_info.get('ensemble_folds', [8, 9, 10])}\n\n"
            f"**Mean Val Macro-F1:** {fold_info['mean_val_macro_f1']*100:.2f}% "
            f"(±{fold_info['std_val_macro_f1']*100:.2f}%)"
        )

    hidden_sz = art.get("cfg", {}).get("hidden", 96)
    st.markdown(
        f"- **Arsitektur:** 2-Layer Bidirectional LSTM + Temporal Attention (PyTorch, hidden size {hidden_sz}/arah)\n"
        f"- **Ensemble:** Soft-voting rata-rata Fold 8–10 (10-fold time-series CV)\n"
        f"- **Window input:** {meta['window']} hari, dimensi tensor `(1, {meta['window']}, {len(meta['features'])})`\n"
        f"- **5 Variabel Dasar (Mean Harian):**\n"
        f"  1. Kelembapan Relatif 2 m (`%`)\n"
        f"  2. Kecepatan Angin 10 m (`m/s`)\n"
        f"  3. Suhu Udara 2 m (`°C`)\n"
        f"  4. Tutupan Awan (`%`)\n"
        f"  5. Tekanan Permukaan (`hPa`)\n"
        f"- **14 Fitur Rekayasa:** 5 nilai rata-rata harian, 5 selisih harian (`_diff`), selisih titik embun (`dew_spread`), "
        f"indeks interaksi awan–kelembapan (`cloud_humidity_idx`), serta penyandian musiman siklikal (`doy_sin`, `doy_cos`)\n"
        f"- **Target Output:** {len(names)} Kategori Cuaca WMO"
    )
    st.markdown("**6 Kategori Cuaca WMO:**\n" + "\n".join(
        f"- **Kelas {idx}:** {EMOJIS.get(n, '🌡️')} {disp_name(n)}" for idx, n in enumerate(names)
    ))
    st.caption("Seluruh parameter input menggunakan nilai rata-rata harian (daily mean) dari Open-Meteo.")

if art["mode"] != "model":
    st.warning("⚠️ **MODE DEMO** - hasil di bawah dibuat dengan aturan sederhana untuk menguji tampilan, "
               "bukan oleh model BiLSTM v4 terlatih. Jangan dikutip sebagai hasil penelitian.")

st.subheader("📝 Masukkan Kondisi Atmosfer Harian (Rata-Rata)")
today = date.today()
default_start = today + timedelta(days=(7 - today.weekday()) % 7 or 7)

with st.form("form_prediksi"):
    c1, c2 = st.columns(2)
    h0 = c1.number_input(
        "Kelembapan Relatif Rata-Rata 2 m (%)",
        min_value=0.0,
        max_value=100.0,
        value=80.0,
        step=1.0,
        help="Kelembapan relatif rata-rata harian pada ketinggian 2 m (%).",
    )
    w_ms = c2.number_input(
        "Kecepatan Angin Rata-Rata 10 m (m/s)",
        min_value=0.0,
        max_value=45.0,
        value=2.5,
        step=0.1,
        help="Kecepatan angin rata-rata harian pada ketinggian 10 m (m/s).",
    )
    with st.expander("⚙️ Parameter atmosfer tambahan & pengaturan lanjutan"):
        p1, p2 = st.columns(2)
        cc0 = p1.slider("Tutupan Awan Rata-Rata (%)", 0, 100, 75, 5, help="Persentase tutupan awan rata-rata harian (%).")
        sp0 = p2.number_input("Tekanan Permukaan Rata-Rata (hPa)", min_value=900.0, max_value=1040.0, value=1009.0, step=0.5)
        a1, a2 = st.columns(2)
        city = a1.selectbox("Lokasi acuan klimatologi", [ALL_JAVA] + cities)
        start_in = a2.date_input("Minggu prediksi", value=default_start)
        phi = st.slider(
            "Faktor persistensi harian AR(1) (φ)",
            0.0,
            1.0,
            0.7,
            0.05,
            help="Parameter persistensi pada aturan mean-reversion x_{t+h} = φ·x_{t+h-1} + (1 - φ)·μ_clim(m).",
        )
    submitted = stretch(st.form_submit_button, "🔮 Prediksi Cuaca", type="primary")

if submitted:
    if w_ms > 45.0:
        st.error("Kecepatan angin di atas 45 m/s tidak realistis. Periksa kembali input.")
    else:
        start = start_in - timedelta(days=start_in.weekday())
        try:
            probs, used = run_forecast(art, start, float(h0), float(w_ms), float(cc0), float(sp0), make_clim_fn(clim, city), phi)
            st.session_state["result"] = {
                "probs": probs,
                "used": used,
                "start": start,
                "h0": h0,
                "w_ms": w_ms,
                "cc0": cc0,
                "sp0": sp0,
                "city": city,
                "phi": phi,
                "mode": art["mode"],
            }
        except KeyError as e:
            st.error(str(e))

res = st.session_state.get("result")
if res:
    probs, start = res["probs"], res["start"]
    st.divider()
    st.subheader(
        f"📅 Prediksi Cuaca Senin - Minggu ({start.day} {MONTHS_ID[start.month - 1]} - "
        f"{(start + timedelta(days=6)).day} {MONTHS_ID[(start + timedelta(days=6)).month - 1]} "
        f"{(start + timedelta(days=6)).year})"
    )
    st.caption(
        f"Input: kelembapan {res['h0']:.0f}% | angin {res['w_ms']:.1f} m/s | "
        f"awan {res['cc0']:.0f}% | tekanan {res['sp0']:.1f} hPa | acuan: {res['city']} | φ = {res.get('phi', 0.7):.2f}"
    )
    st.markdown(cards_html(start, probs, names), unsafe_allow_html=True)

    rain_idx = [i for i, n in enumerate(names) if is_rain_class(n)]
    p_rain = probs[:, rain_idx].sum(axis=1) if rain_idx else np.zeros(7)
    dominant_raw = names[int(np.argmax(probs.mean(axis=0)))]
    dominant_disp = disp_name(dominant_raw)

    m1, m2, m3 = st.columns(3)
    m1.metric("Cuaca dominan minggu ini", f"{EMOJIS.get(dominant_raw, '')} {dominant_disp}")
    m2.metric("Rata-rata peluang hujan", f"{p_rain.mean() * 100:.0f}%")
    m3.metric("Hari berpotensi hujan (≥50%)", f"{int((p_rain >= 0.5).sum())} dari 7 hari")

    st.subheader("📊 Grafik Peluang Cuaca")
    t1, t2, t3 = st.tabs(["Per Hari", "Peta Panas", "Ringkasan 7 Hari"])
    with t1:
        stretch(st.plotly_chart, fig_stacked(start, probs, names))
    with t2:
        stretch(st.plotly_chart, fig_heatmap(start, probs, names))
    with t3:
        stretch(st.plotly_chart, fig_weekly(probs, names))

    st.subheader("📋 Tabel Hasil")
    rows = []
    for i in range(7):
        d = start + timedelta(days=i)
        k = int(np.argmax(probs[i]))
        r = {
            "Hari": DAYS_ID[d.weekday()],
            "Tanggal": d.isoformat(),
            "Horizon": f"t+{i+1}",
            "Prediksi": disp_name(names[k]),
            "Peluang (%)": round(probs[i][k] * 100, 1),
        }
        r.update({f"P({disp_name(n)}) %": round(probs[i][j] * 100, 1) for j, n in enumerate(names)})
        rows.append(r)
    table = pd.DataFrame(rows)
    stretch(st.dataframe, table, hide_index=True)
    stretch(
        st.download_button,
        "⬇️ Unduh hasil (CSV)",
        table.to_csv(index=False).encode("utf-8"),
        file_name="prediksi_cuaca_7hari_v4.csv",
        mime="text/csv",
    )

    with st.expander("🔍 Asumsi simulasi kondisi harian yang dipakai model"):
        st.write(
            "Hanya prediksi hari pertama (t+1) yang dievaluasi langsung pada data uji. "
            "Variabel atmosfer hari-hari berikutnya (t+2 hingga t+7) disimulasikan secara rekursif "
            "menuju rata-rata klimatologi bulanan menggunakan aturan autoregresif AR(1) mean-reversion; "
            "suhu udara menggunakan rata-rata klimatologi bulanan."
        )
        stretch(
            st.dataframe,
            pd.DataFrame([
                {
                    "Hari": DAYS_ID[(start + timedelta(days=i)).weekday()],
                    "Horizon": f"t+{i+1}",
                    "Kelembapan (%)": round(u[0], 1),
                    "Angin (m/s)": round(u[1], 1),
                    "Tutupan Awan (%)": round(u[2], 1),
                    "Tekanan (hPa)": round(u[3], 1),
                }
                for i, u in enumerate(res["used"])
            ]),
            hide_index=True,
        )

st.divider()
st.caption(
    "⚠️ Aplikasi ini adalah prototipe pengujian berbasis kategori cuaca WMO (World Meteorological Organization). "
    "Prediksi 7 hari (t+2 hingga t+7) dibangun secara rekursif dari satu set input kondisi atmosfer harian "
    "dan belum divalidasi secara terpisah di luar horizon t+1."
)
