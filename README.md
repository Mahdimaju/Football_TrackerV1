# Football Tracker — Analisis Konsistensi Arah Operan & Tendangan

Pipeline computer vision dan analitik olahraga untuk mengekstrak tracking pemain/bola dalam satuan meter dari video broadcast sepak bola, mendeteksi event operan/tendangan/restart, lalu mengukur konsistensi arah per zona lapangan dan per pita jarak ke gawang menggunakan **Google Colab GPU**.

## Struktur Repositori

```text
Football Tracker/
├── src/football_tracker/
│   ├── config.py          # Konfigurasi lapangan FIFA 32-keypoint, path Drive, dan aset pemula
│   ├── homography.py      # Estimasi homografi RANSAC & smoothing temporal
│   ├── trajectory.py      # Pembersihan lintasan bola, interpolasi, dan I/O Parquet
│   ├── team.py            # Klasifikasi jersey (SigLIP/HSV), inferensi arah serang, & penugasan kiper
│   ├── events.py          # Ekstraksi operan, tendangan, dan restart berbasis kinematika
│   ├── metadata.py        # Metadata klip, render swatch warna tim, & normalisasi event
│   ├── analytics.py       # Statistik sirkular per zona & pita jarak ke gawang
│   ├── visualization.py   # Peta vektor, peta konsistensi, rose plot, & anotasi QA video
│   └── pipeline.py        # Batch GPU Colab (YOLO + ByteTrack + sliced ball), highlight reel
├── notebooks/
│   ├── 01_extract_tracking.ipynb     # Notebook Colab GPU: ekstraksi tracking & event mentah
│   └── 02_directional_analysis.ipynb # Notebook Colab GPU: normalisasi, statistik, & grafik
└── tests/                 # Suite uji unit & integrasi CPU (pytest)
```

## Panduan Cepat Google Colab (GPU)

1. **Siapkan kode:** Unggah repositori ini ke **GitHub** (disarankan) atau salin ke Google Drive pada `/content/drive/MyDrive/FootballTracker/code`.
2. **Jalankan [`notebooks/01_extract_tracking.ipynb`](notebooks/01_extract_tracking.ipynb):**
   - Aktifkan **Runtime → Change runtime type → T4 GPU**.
   - Mount Google Drive dan instal dependensi.
   - Unduh 3 bobot model (pemain, bola, keypoint lapangan) serta 4 klip contoh Bundesliga via `download_starter_assets(config)`.
   - Jalankan `run_batch_extraction(config)` untuk menghasilkan Parquet tracking, CSV event mentah, video QA beranotasi, `clip_metadata.csv`, dan `clip_team_swatches.png`.
   - Klip yang sudah selesai otomatis dilewati saat dijalankan ulang kecuali `FORCE_REPROCESS = True`.
3. **Tinjau `clip_metadata.csv` (opsional, disarankan):**
   - Cocokkan warna jersey pada `outputs/reports/clip_team_swatches.png` dan cek video QA di `outputs/videos/`.
   - Koreksi `team_0_attack_dir` (`left_to_right` / `right_to_left`) atau samakan `team_0_label` / `team_1_label` antar klip jika berasal dari pertandingan yang sama.
   - Setel `verified_by_user` ke `True` agar baris yang sudah diperiksa tidak tertimpa saat rerun.
4. **Jalankan [`notebooks/02_directional_analysis.ipynb`](notebooks/02_directional_analysis.ipynb):**
   - Atur panel konfigurasi (`INCLUDE_RESTARTS`, `INCLUDE_UNVERIFIED_LOW_CONF`, `MIN_QUALITY`, `ZONE_PRESET`, `MIN_EVENTS`, `EVENT_TYPES`, `GROUP_BY_TEAM`, `TEAM_FILTER`).
   - Notebook membaca `clip_metadata.csv` dengan `dtype=str, keep_default_na=False`, mencetak laporan audit 5 kategori klip, menghitung ringkasan statistik CSV, menampilkan 4 visualisasi PNG di `outputs/reports/`, dan menyediakan sel opsional `export_filtered_event_highlights(...)`.

## Menambah Skala Data dengan Kaggle DFL Bundesliga

Agar ukuran sampel tiap zona memadai, gunakan sel opsional Kaggle di Notebook 1 untuk mengunduh klip tambahan dari kompetisi **DFL Bundesliga Data Shootout**:

1. Buat token API di akun Kaggle lalu unggah `kaggle.json` ke `~/.kaggle/kaggle.json` (`chmod 600`).
2. Ubah `RUN_KAGGLE_DOWNLOAD = True` pada Langkah 4 di `01_extract_tracking.ipynb`.
3. Ekstrak file `.zip` ke `input_clips/` (Notebook 1 otomatis meratakan file `.mp4`/`.MP4` dari subfolder zip ke `input_clips/` dan `run_batch_extraction` membaca ekstensi secara *case-insensitive*) lalu jalankan kembali `run_batch_extraction(config)` (klip lama tidak diproses ulang).

## Dua Kerangka Sudut Analisis

Setelah semua klip dinormalisasi agar arah serang selalu mengarah dari **kiri ke kanan**, setiap event menyimpan dua referensi sudut berbeda:

- **`pitch_angle_deg`** (`-180°` s.d. `180°`): Sudut relatif terhadap sumbu horizontal lapangan (`0°` lurus ke arah gawang lawan, `+90°` ke sayap atas/kiri lapangan). Cocok untuk peta vektor, konsistensi per zona, dan rose grid zona.
- **`goal_relative_angle_deg`** (`-180°` s.d. `180°`) dan **`goal_relative_folded_deg`** (`0°` s.d. `180°`): Sudut relatif terhadap garis lurus menuju pusat gawang lawan (`0°` tepat menuju gawang, versi *folded* mengabaikan bias kiri/kanan). Cocok untuk membandingkan kecenderungan arah berdasarkan pita jarak ke gawang.

## Pengujian Lokal (CPU)

Seluruh unit test dan tes integrasi dirancang berjalan cepat di CPU tanpa memerlukan bobot YOLO maupun GPU:

```bash
python -m pytest -v
```
