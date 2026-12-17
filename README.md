# Pipeline Penelitian v3 — ABSA Coffee Shop Chain vs Independen

## Persiapan
```
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
```
Isi `kelurahan` (57 kelurahan) dan `catatan_kelurahan` di `config.yaml` sebelum menjalankan perintah apa pun; `load_config` menolak jumlah yang salah.

## Sumber eksternal (diisi peneliti)

| Sumber | URL | Commit/versi | Tanggal unduh | Lokasi |
|---|---|---|---|---|
| Colloquial Indonesian Lexicon (Salsabila dkk., 2018) | https://github.com/nasalsabila/kamus-alay | 5d8b1ce | 26 November 2026 | `07_preprocessing/sumber/` |
| fastText `lid.176.bin` (Joulin dkk., 2016) | | | | `03_analisis_isi/sumber/` |
| SmSA IndoNLU (`train/valid/test_preprocess.tsv`) | https://github.com/IndoNLP/indonlu | 5ec863d | 26 November 2026 | `09_model/sumber/smsa/` |
| Daftar kelurahan Kota Malang | | | | `config.yaml` → `catatan_kelurahan` |

