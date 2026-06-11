# IndoBERT Sentiment Analysis for Product Reviews

Repositori ini memuat *pipeline* **End-to-End** untuk melakukan *fine-tuning* model bahasa **IndoBERT** (`indobenchmark/indobert-base-p2`) pada tugas analisis sentimen (*binary classification*: Positif dan Negatif) menggunakan dataset ulasan produk.

---

## ⚙️ Persyaratan Sistem

Pastikan Anda memiliki **Python >= 3.8**.  
Install seluruh library yang dibutuhkan dengan perintah:

```bash
pip install -r requirements.txt
```

## 📁 Struktur Data

Unduh dataset PRDECT-ID Dataset.csv dan tempatkan di dalam folder data/ sebelum melakukan training.

```bash
project/
│
├── data/
│   └── PRDECT-ID Dataset.csv
├── saved_model/
├── outputs/
├── train.py
├── predict.py
└── requirements.txt
```

## 🚀 Cara Penggunaan
1. **Melatih Model (Training)**

   Untuk memproses dataset, melatih model, dan mengevaluasi hasil (beserta grafik loss dan confusion matrix), jalankan:

   ```bash
   python train.py
   ```

   > *Catatan: Model dengan akurasi validasi terbaik akan otomatis disimpan ke dalam folder saved_model/ dan gambar evaluasi akan disimpan di folder outputs/.* <
   
2. **Memprediksi Teks Baru (Inference)**

   Setelah model berhasil dilatih dan disimpan, Anda dapat menguji sentimen pada teks ulasan kustom Anda dengan menjalankan:

   ```bash
   python predict.py
   ```

## 📌 Catatan Tambahan
* Pastikan struktur folder sesuai sebelum menjalankan train.py.
* Jika ingin menggunakan model lain, sesuaikan parameter di dalam script train.py.
   
