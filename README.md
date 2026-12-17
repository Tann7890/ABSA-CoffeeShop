# Pipeline Penelitian - ABSA Coffee Shop Chain vs Independen

Kode pipeline skripsi analisis sentimen berbasis aspek (DINESERV) pada ulasan Google Maps coffee shop chain dan independen di Kota Malang. Data penelitian tidak disertakan di repositori ini.

## Persiapan
Butuh Python 3.11 dan Google Chrome (untuk scraping dengan Selenium).
```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe main.py --help
```
Notebook `notebooks/01`–`04` (fine-tuning, evaluasi, prediksi) dijalankan di Google Colab dengan GPU. `torch` dan `transformers` sudah tersedia di Colab.

## Sumber eksternal
Unduh ke folder di kolom Lokasi (buat foldernya bila belum ada).

| Sumber | URL | Commit/versi | Tanggal unduh | Lokasi |
|---|---|---|---|---|
| Colloquial Indonesian Lexicon (Salsabila dkk., 2018) | https://github.com/nasalsabila/kamus-alay | 5d8b1ce | 26 November 2026 | `07_preprocessing/sumber/` |
| fastText `lid.176.bin` (Joulin dkk., 2016) | https://fasttext.cc/docs/en/language-identification.html | `lid.176.bin` | 19 November 2026 | `03_analisis_isi/sumber/` |
| SmSA IndoNLU (`train/valid/test_preprocess.tsv`) | https://github.com/IndoNLP/indonlu | 5ec863d | 26 November 2026 | `09_model/sumber/smsa/` |

Daftar 57 kelurahan Kota Malang sudah tercantum di `config.yaml` (`kelurahan`).
