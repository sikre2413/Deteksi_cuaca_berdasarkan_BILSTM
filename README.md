================================================================================

PREDIKSI KATEGORI CUACA 6 KELAS DI PULAU JAWA

(Ensemble Bidirectional LSTM + Temporal Attention)

================================================================================



Proyek deep learning deret waktu (time-series) untuk mengklasifikasikan 6 kategori

cuaca berbasis kode WMO di Pulau Jawa menggunakan parameter atmosfer rata-rata

harian dari Open-Meteo. Sistem ini mengimplementasikan arsitektur 2-Layer

Bidirectional LSTM + Temporal Attention dengan 10-Fold Expanding-Window

Time-Series Cross-Validation, kalibrasi probabilitas kelas (Logit-Adjusted

Focal Loss + optimasi class multipliers), Time-Series Jittering pada kelas

minoritas, serta Soft-Voting Ensemble (Fold 8-10) yang terintegrasi dengan

dasbor interaktif Streamlit.



--------------------------------------------------------------------------------

1. FITUR UTAMA

--------------------------------------------------------------------------------

- Pipeline End-to-End Terstruktur:

  Mulai dari pengunduhan data historis Open-Meteo, pembersihan data & validasi

  batas fisik, pembagian data kronologis tanpa kebocoran waktu (data leakage),

  pembentukan sliding window, pelatihan 10-fold CV, evaluasi metrik lengkap,

  hingga deployment antarmuka web.

- Pencegahan Data Leakage:

  Fitur `rain_sum` dinonaktifkan secara eksplisit sebagai prediktor karena

  `weather_code` diturunkan langsung dari curah hujan, dan `StandardScaler`

  di-fit secara terpisah di dalam setiap fold pelatihan.

- Penanganan Ketidakseimbangan Kelas (Class Imbalance):

  Menggabungkan `WeightedRandomSampler` (eksponen 0.25), Time-Series Jittering

  (sigma = 0.015) khusus kelas minoritas, `LogitAdjustedFocalLoss`

  (tau = 0.25, gamma = 1.5), dan optimasi pengali probabilitas Out-of-Fold (OOF).

- Dasbor Interaktif Streamlit (`app.py`):

  Mendukung prediksi horizon 7 hari ke depan (t+1 langsung dari model dan t+2

  s.d. t+7 melalui simulasi autoregresif AR(1) mean-reversion terhadap

  klimatologi bulanan) lengkap dengan grafik interaktif Plotly dan ekspor hasil

  ke CSV.



--------------------------------------------------------------------------------

2. STRUKTUR PROYEK

--------------------------------------------------------------------------------

├── open-meteo.py            # Skrip pengambilan data arsip harian Open-Meteo (5 kota di Pulau Jawa)

├── common.py                # Konfigurasi global, pemetaan kelas WMO, rekayasa fitur, & sliding window

├── data_cleaning.py         # Validasi fisik, imputasi celah waktu (maks. 3 hari), & pembersihan data

├── data_splitting.py        # Pembagian data kronologis (90% Train Pool : 10% Final Test)

├── prepare_sequences.py     # Pembentukan tensor sekuens sliding window 7 hari (sequences.npz)

├── lstm_model.py            # Definisi arsitektur PyTorch WeatherLSTM (BiLSTM + Temporal Attention)

├── train_lstm.py            # Pelatihan 10-Fold Time-Series CV, kalibrasi OOF, & penyimpanan ensemble

├── evaluate_lstm.py         # Pengujian pada Final Test Set, laporan klasifikasi, & visualisasi grafik

├── app.py                   # Aplikasi web interaktif Streamlit untuk simulasi prediksi cuaca 7 hari

├── *.ipynb                  # Notebook Google Colab untuk eksekusi pipeline & deployment Localtunnel

└── output/                  # Direktori penyimpanan dataset bersih, model (.pt), metrik, & grafik



--------------------------------------------------------------------------------

3. DATASET & REKAYASA FITUR (14 FITUR INTI)

--------------------------------------------------------------------------------

Data bersumber dari Open-Meteo Historical Weather API untuk 5 kota utama di

Pulau Jawa (Jakarta, Bandung, Yogyakarta, Semarang, Surabaya) dengan rentang

waktu historis mulai 2010-01-01.



Dari 5 variabel atmosfer rata-rata harian utama, sistem mengekstrak 14 fitur

inti (`get_features()` di `common.py`):



A. 5 Variabel Dasar (Daily Mean):

   - humidity          : Kelembapan relatif 2 m (%)

   - wind_speed        : Kecepatan angin 10 m (m/s)

   - temperature       : Suhu udara 2 m (°C)

   - cloud_cover       : Tutupan awan (%)

   - surface_pressure  : Tekanan permukaan (hPa)



B. 5 Perubahan Harian (First-Order Diff):

   - humidity_diff, wind_speed_diff, temperature_diff, cloud_cover_diff,

     surface_pressure_diff

   - Deskripsi: Selisih nilai hari ke-t terhadap hari ke-(t-1) per lokasi

     untuk menangkap dinamika perubahan cuaca harian.



C. 2 Interaksi Fisika Atmosfer:

   - dew_spread         : Selisih suhu terhadap titik embun (T - Td)

   - cloud_humidity_idx : Indeks interaksi tutupan awan dan kelembapan

                          ((cloud_cover / 100) * (humidity / 100))



D. 2 Penyandian Musiman Siklikal:

   - doy_sin, doy_cos   : Transformasi sinus dan kosinus dari Day of Year

                          (doy / 365.25) untuk merepresentasikan pola monsun/musim.



--------------------------------------------------------------------------------

4. TARGET KLASIFIKASI (6 KATEGORI WMO)

--------------------------------------------------------------------------------

Kode cuaca WMO dari Open-Meteo dipetakan ke dalam 6 kelas target untuk

memprediksi kondisi cuaca hari ke-t berdasarkan urutan data 7 hari sebelumnya

([t-7, t-1]):



- Kelas 0 | Cerah (Clear)                | WMO: 0, 1      | Langit cerah hingga sebagian besar cerah

- Kelas 1 | Cerah Berawan (Partly Cloudy)| WMO: 2         | Berawan sebagian

- Kelas 2 | Berawan (Overcast)           | WMO: 3         | Tertutup awan penuh / mendung

- Kelas 3 | Hujan Ringan (Light Rain)    | WMO: 51, 53, 61| Gerimis ringan-sedang hingga hujan ringan

- Kelas 4 | Hujan Sedang (Moderate Rain) | WMO: 55, 63    | Gerimis lebat hingga hujan intensitas sedang

- Kelas 5 | Hujan Lebat (Heavy Rain)     | WMO: 65        | Hujan dengan intensitas lebat



--------------------------------------------------------------------------------

5. ARSITEKTUR & STRATEGI PELATIHAN

--------------------------------------------------------------------------------

Model (`WeatherLSTM`):

- Input Tensor       : (batch_size, 7, 14)

- Backbone           : 2-Layer Bidirectional LSTM (hidden_size = 96 per arah ->

                       dimensi konteks 192, dropout = 0.35)

- Temporal Attention : Lapisan atensi linear + Softmax untuk membobotkan

                       hari-hari transisi cuaca paling relevan dalam jendela 7 hari

- Classifier Head    : LayerNorm(192) -> Linear(192, 64) -> GELU ->

                       Dropout(0.35) -> Linear(64, 6)



Skema Validasi & Kalibrasi:

- Split Awal         : 90% data historis awal sebagai Train Pool dan 10% data

                       terbaru sebagai Final Test Set.

- Cross-Validation   : TimeSeriesSplit(n_splits=10, gap=7) untuk mencegah

                       tumpang tindih jendela antara train dan validation.

- Optimizer & Sched. : AdamW (lr=6e-4, weight_decay=1e-3), ReduceLROnPlateau,

                       gradient clipping (max_norm=1.0), dan Early Stopping

                       (patience=7) berdasarkan skor komposit:

                       (0.50 * Acc + 0.50 * Macro-F1 - 0.12 * Val_Loss).

- Inferensi Final    : Rata-rata probabilitas (soft-voting) dari Fold 8, 9,

                       dan 10 dikalikan dengan class multipliers terkalibrasi.



--------------------------------------------------------------------------------

6. CARA MENJALANKAN

--------------------------------------------------------------------------------

A. Instalasi Dependensi:

   Pastikan Python 3.10+ dan PyTorch telah terpasang, lalu jalankan:

   pip install numpy pandas scikit-learn matplotlib torch streamlit plotly openmeteo-requests requests-cache retry-requests



B. Eksekusi Pipeline Pelatihan & Evaluasi:

   Letakkan file dataset `open-meteo.csv` di direktori utama proyek, lalu

   jalankan skrip secara berurutan:

   1. python data_cleaning.py      # Pembersihan data & ekstraksi 14 fitur

   2. python data_splitting.py     # Pembagian data kronologis (90% Train : 10% Test)

   3. python prepare_sequences.py  # Pembentukan sliding window 7 hari

   4. python train_lstm.py         # Pelatihan BiLSTM + Attention (10-Fold CV)

   5. python evaluate_lstm.py      # Evaluasi model ensemble pada data uji & grafik



C. Menjalankan Dasbor Streamlit:

   Setelah model terlatih (`output/lstm_best.pt` dan `output/prep_meta.json`

   tersedia), jalankan aplikasi web secara lokal:

   streamlit run app.py

   (Jika dijalankan di Google Colab, gunakan `npx localtunnel --port 8501`).



--------------------------------------------------------------------------------

7. OUTPUT YANG DIHASILKAN

--------------------------------------------------------------------------------

Seluruh hasil pemrosesan dan evaluasi otomatis tersimpan di dalam folder `output/`:

- cleaned_data.csv & cleaning_report.txt : Dataset bersih beserta log audit anomali/imputasi.

- train.csv & test.csv                     : Dataset hasil pemisahan kronologis.

- sequences.npz & prep_meta.json           : Tensor sekuens siap latih dan metadata fitur/kalibrasi.

- lstm_best.pt                             : Checkpoint bobot ensemble (Fold 8-10), scaler, & multipliers.

- fold_results.json & training_history.json: Ringkasan metrik validasi silang 10-fold dan riwayat epoch.

- test_metrics.json & test_predictions.csv : Hasil evaluasi dan probabilitas prediksi pada Final Test Set.

- training_curves.png, confusion_matrix_lstm.png, & test_metrics_chart.png :

  Visualisasi kurva pelatihan, confusion matrix (jumlah & ternormalisasi), serta

  grafik perbandingan metrik pengujian (Accuracy, Off-by-One Accuracy, Balanced

  Accuracy, Macro-F1, Weighted-F1).

================================================================================
