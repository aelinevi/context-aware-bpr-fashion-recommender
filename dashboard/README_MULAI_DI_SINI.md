# Dashboard CA-BPR H&M — enam model, satu input, foto lokal

## Apa yang benar-benar dibuat?

Ini aplikasi Streamlit yang menghitung rekomendasi Top-10 dari enam checkpoint/konfigurasi *asli*, bukan rekomendasi dummy:

1. Baseline BPR V4
2. CA-BPR V5 Joint
3. CA-BPR V5 Joint Recent90
4. V5 Joint + Item-KNN bobot 8
5. Recent90 + Item-KNN bobot 8
6. Recent90 + Item-KNN bobot 8 Tail-6

Pengguna (warm-start), season, dan activity identik dalam semua model. Baseline tidak menggunakan context. Ranking diambil dari model, **tidak difilter hanya karena item tidak punya foto**. Tidak ada retraining dan tidak ada pembelian masa depan yang dijadikan fitur.

## Penempatan folder

Gunakan folder `dashboard` dalam repositori ini. Simpan dataset, foto, checkpoint, dan cache penelitian di folder TA lokal.

Di bawah `E:\TA` harus sudah terdapat output eksperimen *asli* ini:

```
E:\TA\
  articles_final.csv                       (atau dataset\data\articles_final.csv)
  GLOBAL_TEMPORAL_V4\
    checkpoints\baseline_best.npz
    cache\manifest_*.json
    cache\prepared_*.npz
  GLOBAL_TEMPORAL_V5_CA_NEG\
    checkpoints\context_best_57da79f90a5e397d.npz
  V5_ITEMKNN_TRAIN_ONLY\
    graphs\itemknn_train_c758caa0a8c7fa0e4938.npz
  CA_BPR_V5_TEMPORAL_DRIFT_BIMBINGAN\
    checkpoints\recent_90d_best_*.npz
    train_day_exact_*.npz
  dataset\data\transactions_train.csv
  context-aware-bpr-fashion-recommender\dashboard\
    app.py
    prepare_assets.py
    engine.py
    photos.py
    ...
```

**Folder gambar boleh berada di mana pun** (tidak harus E:\TA). Contoh struktur asli H&M dari Kaggle:

```
D:\H&M DATA\images\
   010\0108775015.jpg
   010\0108775044.jpg
   011\...
```

Atau folder gambar yang dinamai `data image` / `images`, bahkan jika ada subfolder tambahan. Isikan path folder foto lewat sidebar. `article_id` selalu diproses sebagai string 10-digit (misal `108775015` → `0108775015`).

**Tidak wajib download dataset Hugging Face Qdrant**. Dataset Qdrant URL tidak digunakan dalam aplikasi ini.

## Cara menjalankan (Windows + VS Code)

1. Buka folder `dashboard` hasil clone repositori.
2. Klik dua kali `1_INSTALL_WINDOWS.bat` untuk memasang dependensi dari `requirements.txt` pada venv lokal.
3. Klik dua kali `2_SIAPKAN_MODEL_WINDOWS.bat` untuk memeriksa signature + mengexport array checkpoint. Ini bisa butuh waktu dan ruang disk yang besar, **hanya sekali**. Jangan matikan laptop.
4. Klik dua kali `3_JALANKAN_DASHBOARD_WINDOWS.bat`. Browser akan membuka `http://localhost:8501`.
5. Di sidebar, pastikan folder TA, `articles_final.csv`, dan **folder gambar** benar.
6. Buka tab **PHOTO CHECK**, masukkan ID artikel yang ada foto; cek preview.
7. Pilih contoh user, season, activity, lalu periksa tab **THE COLLECTION** dan **MODEL COMPARISON**.

Alternatif lewat terminal VS Code (Python telah terpasang):

```powershell
cd "E:\TA\context-aware-bpr-fashion-recommender\dashboard"
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe prepare_assets.py --root "E:\TA"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Kalau model belum siap / gagal

Dashboard tetap bisa dibuka, termasuk tab **PHOTO CHECK**. Tapi Top-10 tidak akan dibuat sampai file asli ada dan lolos validasi. Kode **tidak boleh menyamar dengan skor acak**. Baca pesan error di terminal.

- `baseline_best.npz not found` → output notebook V4 belum ada di lokasi yang disebut.
- `context_best_57da79f90a5e397d.npz not found` → checkpoint V5 yang dibutuhkan belum ditemukan.
- `recent_90d_best_*.npz` lebih dari satu → beri path eksplisit:

  ```powershell
  .\.venv\Scripts\python.exe prepare_assets.py --root "E:\TA" --recent90 "E:\TA\...\checkpoints\recent_90d_best_ABC.npz"
  ```

- `train_day_exact_*.npz not found` → jalankan lagi notebook `CABPR_V5_TEMPORAL_DRIFT_FINETUNE_PATCH_ITEM_IDS.ipynb` yang membuat chronology verified. Ini **bukan** request untuk retraining model.
- `Signature mismatch` → jangan diabaikan. Bisa berarti checkpoint/caches berbeda versi.
- `Foto tidak ditemukan` → pastikan path gambar dan nama file cocok. Foto lokal tidak sama dengan CSV. Foto yang belum ada tidak boleh diganti dengan gambar produk acak.
- `MemoryError` → eksport model bisa perlu RAM > beberapa GB, memori untuk membaca sumber NPZ. Setelah ekspor, dashboard menggunakan memory-mapped `.npy` lebih ringan. Sediakan ruang disk tambahan.

## Validitas demonstrasi

- Model trained sampai sebelum **2020-05-07** dari sumber global split utama.
- User yang diuji harus user lama dengan histori TRAIN; cold-start tidak didukung.
- Item yang sudah dibeli di TRAIN dikeluarkan dari kandidat.
- KNN bobot 8, bukan 8 tetangga. KNN Original memakai sampai 12 sumber unik yang dipilih merata dari CSR sejarah TRAIN. Tail-6 memakai enam produk unik terakhir dari kronologi transaksi TRAIN yang sudah diverifikasi.
- Input season/activity manual adalah konteks **simulasi inferensi**. Jangan sebut hasilnya sebagai *akurasi* seasonal test. Nilai NDCG, Recall, dll. tetap dari eksperimen offline yang punya ground truth sendiri.
- Meniru skor notebook dengan sangat dekat; perbedaan pembulatan floating-point/BLAS bisa menyebabkan perubahan pada item yang skornya benar-benar sama/nyaris sama. Untuk klaim parity numerik ketat, bandingkan dengan notebook asli pada cohort referensi.

## File dalam paket

- `app.py`: UI Streamlit, perbandingan dan foto produk.
- `engine.py`: scoring enam konfigurasi (source: notebook adaptive activity fusion).
- `prepare_assets.py`: verifikasi provenance dan ekspor `.npy` untuk inference.
- `photos.py`: pencarian foto lokal dengan ID zfill10.
- `validation_hits.py`: verifikasi cache validasi V4 dan pencocokan target novel warm dengan Top-10.
- `tests/`: unit test resolver foto dan scoring 6 model pada data sintetis *untuk menguji kode*, **bukan** hasil ilmiah H&M.

## Diskusi tentang Qdrant

Kalau kelak ingin fallback gambar online, boleh buat pemetaan `article_id → image_url` dari Qdrant; **jangan** mengganti gambar dari produk lain hanya agar semua kartu terlihat terisi. Aplikasi ini sengaja menjadikan folder H&M lokal sebagai sumber utama dan bekerja offline.
