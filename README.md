# Analisis Sentimen Ulasan Shopee

Tugas UAS NLP. Memprediksi sentimen (Positif/Negatif) satu ulasan berbahasa Indonesia beserta keyakinan model. Pengambilan data sampai evaluasi ada di notebook `sentimen_shopee.ipynb`; web demo ada di folder `web/`.

Metode: preprocessing teks → TF-IDF (unigram + bigram) → Logistic Regression.

## Cara menjalankan

Pasang dependensi: `pip install -r requirements.txt`.

Dataset ulasan (`data/ulasan_*.csv` dan `reports/cek_label_manual.csv`) tidak ikut di repositori ini. Saat notebook dijalankan pertama kali, file-file itu dibuat otomatis (ulasan diambil ulang dari Play Store, jadi isinya bisa sedikit berbeda dari hasil yang dilaporkan). Model terlatih, metrik, dan laporan sudah ada di repositori sehingga web demo bisa langsung dijalankan.

1. Buka `sentimen_shopee.ipynb` (Jupyter atau VS Code).
2. Jalankan semua sel dari atas ke bawah (Run All). Output tersimpan di notebook, jadi hasilnya juga bisa langsung dilihat tanpa menjalankan ulang.
   - Ulasan hanya diambil dari Play Store bila `data/ulasan_mentah.csv` belum ada. Bila file sudah ada, scraping dilewati (`AMBIL_ULANG = False`).
   - Proses stemming Sastrawi memakan beberapa menit.
3. Isi `reports/cek_label_manual.csv` (kolom `label_manual`: `1` = Positif, `0` = Negatif, berdasarkan isi teks, bukan rating), lalu jalankan ulang sel pemeriksaan label untuk melihat persentase kesesuaian.

### Menjalankan web demo

Web demo ada di folder `web/`, terpisah dari notebook. Jalankan notebook sampai selesai lebih dulu (supaya `models/` dan `reports/` terbentuk), lalu dari folder proyek:

Dependensi web: `pip install fastapi uvicorn jinja2 python-multipart`.

```
python web/app.py
```

Buka `http://127.0.0.1:5000`. Selain prediksi, halaman menampilkan kata yang disorot menurut pengaruhnya di model, confusion matrix, metrik, dan kata berpengaruh. Hentikan dengan Ctrl+C. Fungsi preprocessing di `web/app.py` disalin dari notebook dan harus tetap sama dengan `bersihkan` di notebook.

## Isi folder

- `data/`: `ulasan_mentah.csv` (tidak diubah setelah terbentuk), `slang.csv`, `ulasan_berlabel.csv`, `ulasan_bersih.csv`
- `models/`: `model_sentimen.joblib`, `metrics.json`
- `web/`: `app.py` dan `templates/index.html` (web demo FastAPI)
- `reports/`: metrik, confusion matrix (PNG dan CSV), kata berpengaruh, contoh salah prediksi, perbandingan stemming, `cek_label_manual.csv`

## Keterbatasan

- Label berasal dari rating, sehingga bisa noisy (misalnya ulasan bintang 1 yang isinya positif, atau sebaliknya). Periksa kesesuaiannya lewat `reports/cek_label_manual.csv`.
- Distribusi kelas sengaja diseimbangkan lewat pengambilan ulasan per skor (1, 2, 4, 5), jadi bukan distribusi asli ulasan Shopee.
- Data hanya berasal dari satu aplikasi (Shopee Indonesia di Google Play Store).
- Ulasan campuran (misalnya "bagus tapi sering lemot") sulit diklasifikasikan ke dua kelas.
- Persentase di web adalah keyakinan model, bukan akurasi. Akurasi dilaporkan dari data uji di `models/metrics.json`.
- `google-play-scraper` adalah library tidak resmi dan bisa berhenti bekerja bila Play Store berubah. Karena itu data disimpan sekali ke CSV. Dataset mentah tidak untuk disebarkan.
