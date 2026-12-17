"""Titik masuk CLI: membaca argumen, memuat config.yaml, lalu menjalankan satu perintah tahap dengan exit code 0, 1 (GalatPipeline), atau 2 (DiblokirGoogle)."""

import argparse
import importlib
import sys

from src.config import load_config
from src.galat import DiblokirGoogle, GalatPipeline

PERINTAH = {
    "uji_cari": ("src.pipeline.kandidat", "jalankan_uji_cari", "Uji satu kueri pencarian dan detail tempat pertama (hasil di uji_coba/)"),
    "cari": ("src.pipeline.kandidat", "jalankan_cari", "Pencarian per kelurahan + log kejenuhan"),
    "kejenuhan": ("src.pipeline.kandidat", "jalankan_kejenuhan", "Gerbang kejenuhan pencarian"),
    "detail": ("src.pipeline.kandidat", "jalankan_detail", "Detail tempat"),
    "saring_wilayah": ("src.pipeline.kandidat", "jalankan_saring_wilayah", "Saring wilayah dan status"),
    "saring_jenis": ("src.pipeline.merek", "jalankan_saring_jenis", "Saring jenis tempat: kopi atau bukan"),
    "merek_draf": ("src.pipeline.merek", "jalankan_merek_draf", "Draf pemetaan merek untuk calon gerai (setelah validasi_kata_kunci)"),
    "merek_final": ("src.pipeline.merek", "jalankan_merek_final", "Terapkan keputusan kelompok merek ke merek_toko.csv"),
    "saring_kasar": ("src.pipeline.merek", "jalankan_saring_kasar", "Saring gerai dengan review_count >= min_ulasan_id"),
    "cek_coffee_shop": ("src.pipeline.klasifikasi", "jalankan_cek_coffee_shop", "Cek coffee shop per gerai (isian manual)"),
    "daftar_gerai": ("src.pipeline.ulasan", "jalankan_daftar_gerai", "Daftar gerai yang di-scrape"),
    "uji": ("src.pipeline.ulasan", "jalankan_uji", "Uji scraping ulasan (hasil di uji_coba/)"),
    "ambil": ("src.pipeline.ulasan", "jalankan_ambil", "Pengambilan ulasan per gerai"),
    "gabung": ("src.pipeline.ulasan", "jalankan_gabung", "Gabung ulasan, gerbang 7 hari, jendela waktu"),
    "cek_bahasa": ("src.pipeline.analisis_isi", "jalankan_cek_bahasa", "Deteksi bahasa fastText"),
    "ekspor_terjemahan": ("src.pipeline.analisis_isi", "jalankan_ekspor_terjemahan", "Ekspor ulasan en/jw untuk Google Translate"),
    "impor_terjemahan": ("src.pipeline.analisis_isi", "jalankan_impor_terjemahan", "Impor terjemahan dan susun bahasa_ulasan"),
    "analisis": ("src.pipeline.analisis_isi", "jalankan_analisis", "Penandaan kata kunci dan rekap per gerai"),
    "validasi_kata_kunci": ("src.pipeline.analisis_isi", "jalankan_validasi_kata_kunci", "Validasi kata kunci"),
    "tipe": ("src.pipeline.klasifikasi", "jalankan_tipe", "Tipe franchise/independen calon objek (manual, bukti pengelolaan)"),
    "objek": ("src.pipeline.analisis_isi", "jalankan_objek", "Objek penelitian final"),
    "sensitivitas": ("src.pipeline.analisis_isi", "jalankan_sensitivitas", "Sensitivitas ambang"),
    "eda": ("src.pipeline.eda", "jalankan_eda", "Data Understanding: EDA ulasan layak objek final (sebelum preprocessing)"),
    "preprocessing": ("src.pipeline.persiapan", "jalankan_preprocessing", "Pecah kalimat, bersihkan, normalisasi ulasan objek"),
    "kunci_acuan": ("src.pipeline.persiapan", "jalankan_kunci_acuan", "Ambil dan kunci data acuan"),
    "lembar_anotasi": ("src.pipeline.anotasi", "jalankan_lembar_anotasi", "Lembar anotasi data acuan"),
    "kappa_acuan": ("src.pipeline.anotasi", "jalankan_kappa_acuan", "Kappa data acuan (gerbang)"),
    "setujui_kappa": ("src.pipeline.anotasi", "jalankan_setujui_kappa", "Catat keputusan pembimbing bila gerbang kappa gagal di putaran 2"),
    "lembar_peneliti": ("src.pipeline.anotasi", "jalankan_lembar_peneliti", "Lembar pelabelan aspek oleh peneliti (buta)"),
    "label_akhir": ("src.pipeline.anotasi", "jalankan_label_akhir", "Label akhir data acuan"),
    "kecocokan_peneliti": ("src.pipeline.anotasi", "jalankan_kecocokan_peneliti", "Kecocokan label peneliti dengan mayoritas"),
    "sampel_latih": ("src.pipeline.anotasi", "jalankan_sampel_latih", "Sampel data latih aspek acak"),
    "sampel_latih_terarah": ("src.pipeline.anotasi", "jalankan_sampel_latih_terarah", "Sampel latih terarah kata penanda untuk aspek di bawah min_per_kelas_latih"),
    "sampel_latih_tambahan": ("src.pipeline.anotasi", "jalankan_sampel_latih_tambahan", "Batch sampel latih tambahan untuk kelas aspek lemah (rencana cadangan aspek)"),
    "bagi_latih": ("src.pipeline.anotasi", "jalankan_bagi_latih", "Bagi data latih aspek 80:20"),
    "bagi_latih_sentimen": ("src.pipeline.anotasi", "jalankan_bagi_latih_sentimen", "Bagi data latih sentimen coffee shop 80:20"),
    "setujui_cadangan": ("src.pipeline.evaluasi", "jalankan_setujui_cadangan", "Catat persetujuan aturan cadangan sebelum evaluasi"),
    "kelayakan": ("src.pipeline.evaluasi", "jalankan_kelayakan", "Gerbang F1 macro kedua model dan aspek indikatif"),
    "agregasi": ("src.pipeline.hasil", "jalankan_agregasi", "Agregasi sentimen per aspek dan deskriptif"),
    "uji_beda": ("src.pipeline.hasil", "jalankan_uji_beda", "Uji beda chain vs independen per aspek (Mann-Whitney per merek)"),
    "ketahanan": ("src.pipeline.hasil", "jalankan_ketahanan", "Uji ketahanan"),
    "ipa": ("src.pipeline.hasil", "jalankan_ipa", "Importance-Performance Analysis"),
}


def buat_parser() -> argparse.ArgumentParser:
    """Membuat ArgumentParser berisi semua subperintah dari PERINTAH beserta argumen tambahannya."""
    parser = argparse.ArgumentParser(prog="main.py")
    parser.add_argument("--config", default="config.yaml")
    subparsers = parser.add_subparsers(dest="perintah", required=True)
    for nama, (_, _, deskripsi) in PERINTAH.items():
        sub = subparsers.add_parser(nama, help=deskripsi)
        if nama == "uji_cari":
            sub.add_argument("--kueri", type=str, required=True)
        elif nama == "uji":
            sub.add_argument("--n", type=int, default=2)
        elif nama == "ambil":
            sub.add_argument("--ulang", type=str, default=None)
            sub.add_argument("--alasan", type=str, default=None)
        elif nama == "kappa_acuan":
            sub.add_argument("--putaran", type=int, default=1)
        elif nama in ("setujui_cadangan", "setujui_kappa"):
            sub.add_argument("--catatan", type=str, required=True)
    return parser


def main(argv=None) -> int:
    """Menjalankan perintah dari argumen CLI dan mengembalikan exit code."""
    args = buat_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        modul, fungsi, _ = PERINTAH[args.perintah]
        getattr(importlib.import_module(modul), fungsi)(cfg, args)
    except DiblokirGoogle as e:
        print(f"DIBLOKIR: {e}", file=sys.stderr)
        return 2
    except GalatPipeline as e:
        print(f"GALAT: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
