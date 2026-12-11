# Aplikasi Cek Risiko Stunting (Streamlit)

Aplikasi skrining dini risiko stunting balita untuk kader posyandu dan pemerintah desa.
Capstone Project CAMP Batch 5 DSGA, Track A (Predictive Modeling).

## Isi folder

| File / folder | Fungsi |
|---|---|
| `app.py` | Kode aplikasi (4 halaman: cek satu balita, cek banyak balita lewat CSV, performa model, data & alur sistem) |
| `model/stunting_model.joblib` | Pipeline preprocessing + model XGBoost hasil notebook |
| `model/metadata.json` | Daftar fitur, pilihan kategori, metrik test, versi library |
| `model/model_comparison.csv`, `model/feature_importance.csv` | Tabel untuk halaman performa |
| `data/` | Data train/validation/test (dipakai kalau model perlu dilatih ulang di server) |
| `figures/` | Grafik dari notebook |
| `contoh_input_balita.csv` | Template dan contoh 10 balita untuk fitur CSV |
| `requirements.txt` | Library yang dipasang Streamlit Cloud |
| `.streamlit/config.toml` | Warna tema aplikasi |

## Menjalankan di komputer sendiri

```bash
cd app
pip install -r requirements.txt
streamlit run app.py
```

Buka http://localhost:8501 di browser.

## Deploy ke Streamlit Cloud (link publik untuk penilai)

1. **Buat repository GitHub** (misal `capstone-stunting`), lalu upload **seluruh isi folder `app/`** ke root repository. Pastikan folder `.streamlit/` ikut terupload (folder ini tersembunyi di Windows Explorer; aktifkan *Hidden items*).
2. Buka https://share.streamlit.io, login dengan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub**.
4. Isi: Repository = repo tadi, Branch = `main`, Main file path = `app.py`.
5. Buka **Advanced settings**, pilih **Python 3.13** (sama dengan versi saat model dilatih).
6. Klik **Deploy**. Tunggu 2–5 menit sampai aplikasi terbuka.
7. Salin link `https://....streamlit.app` dan **tes buka di mode incognito** untuk memastikan penilai bisa membuka tanpa login.

### Kalau deploy gagal

- **Error saat install library** (versi tidak tersedia): ubah `requirements.txt` jadi tanpa nomor versi (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`), lalu commit ulang. Aplikasi sudah disiapkan untuk **melatih ulang model otomatis** dari folder `data/` jika file model tidak cocok dengan versi library di server (muncul keterangan "Model dilatih ulang..." di sidebar).
- **Aplikasi tidur** setelah lama tidak dibuka: buka link, klik tombol untuk membangunkan. Buka link ini sehari sebelum CP3 dan sebelum pengumpulan.

## Catatan penting

- Data yang dipakai adalah **data sintetis** (Kaggle, lisensi MIT), bukan data lapangan.
- Hasil aplikasi adalah **alat bantu skrining, bukan diagnosis medis**.
