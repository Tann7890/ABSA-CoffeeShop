"""Lapisan konfigurasi: satu-satunya sumber path berkas, nama label, dan validasi config.yaml."""

import re
from pathlib import Path

import yaml

from src.galat import GalatPipeline

BERKAS: dict[str, str] = {
    "logbook": "00_logbook/logbook.csv",
    "kandidat_mentah": "01_kandidat/kandidat_mentah.csv",
    "log_pencarian": "01_kandidat/log_pencarian.csv",
    "detail_tempat": "01_kandidat/detail_tempat.csv",
    "kandidat_wilayah": "01_kandidat/kandidat_wilayah.csv",
    "kandidat_jenis": "01_kandidat/kandidat_jenis.csv",
    "merek_kelompok": "01_kandidat/merek_kelompok.xlsx",
    "merek_toko": "01_kandidat/merek_toko.csv",
    "gerai_kasar": "01_kandidat/gerai_kasar.csv",
    "tipe_isian": "05_klasifikasi/tipe_isian.xlsx",
    "tipe_merek": "05_klasifikasi/tipe_merek.csv",
    "cek_coffee_shop": "05_klasifikasi/cek_coffee_shop.csv",
    "coffee_shop_gerai": "05_klasifikasi/coffee_shop_gerai.csv",
    "pilot_kandidat_bersih": "hasil_pilot/kandidat_bersih.csv",
    "pilot_kandidat_tambahan": "hasil_pilot/kandidat_tambahan.csv",
    "pilot_merek_toko": "hasil_pilot/merek_toko.csv",
    "pilot_tipe_merek": "hasil_pilot/tipe_merek.csv",
    "uji_cari": "uji_coba/uji_cari.csv",
    "daftar_gerai": "02_ulasan_mentah/daftar_gerai.csv",
    "per_toko": "02_ulasan_mentah/per_toko",
    "arsip_ulang": "02_ulasan_mentah/arsip_ulang",
    "laporan_ambil": "02_ulasan_mentah/laporan_ambil.csv",
    "config_snapshot": "02_ulasan_mentah/config_snapshot.yaml",
    "ulasan_mentah": "02_ulasan_mentah/ulasan_mentah.csv",
    "uji_ulasan": "uji_coba/uji_ulasan",
    "sumber_bahasa": "03_analisis_isi/sumber",
    "cek_bahasa": "03_analisis_isi/cek_bahasa.xlsx",
    "terjemahan": "03_analisis_isi/terjemahan.csv",
    "bahasa_ulasan": "03_analisis_isi/bahasa_ulasan.csv",
    "penanda_ulasan": "03_analisis_isi/penanda_ulasan.csv",
    "rekap_gerai": "03_analisis_isi/rekap_gerai.csv",
    "validasi": "04_validasi",
    "objek_penelitian": "06_objek_final/objek_penelitian.csv",
    "sensitivitas_objek": "06_objek_final/sensitivitas_objek.csv",
    "eda": "06_objek_final/eda",
    "sumber_preprocessing": "07_preprocessing/sumber",
    "kalimat_bersih": "07_preprocessing/kalimat_bersih.csv",
    "anotasi": "08_anotasi",
    "lembar_anotasi": "08_anotasi/lembar",
    "data_acuan_ids": "08_anotasi/data_acuan_ids.csv",
    "sidik_jari": "08_anotasi/sidik_jari.csv",
    "contoh_panduan_ids": "08_anotasi/contoh_panduan_ids.csv",
    "kappa_acuan": "08_anotasi/kappa_acuan.csv",
    "tidak_sepakat_acuan": "08_anotasi/tidak_sepakat_acuan.csv",
    "penengah_acuan": "08_anotasi/penengah_acuan.xlsx",
    "data_acuan_final": "08_anotasi/data_acuan_final.csv",
    "lembar_peneliti": "08_anotasi/lembar/peneliti_acuan.xlsx",
    "kecocokan_peneliti": "08_anotasi/kecocokan_peneliti.csv",
    "beda_peneliti": "08_anotasi/beda_peneliti.csv",
    "sampel_latih_ids": "08_anotasi/sampel_latih_ids.csv",
    "latih_acak": "08_anotasi/latih_acak.xlsx",
    "latih_terarah": "08_anotasi/latih_terarah.xlsx",
    "data_latih_aspek": "08_anotasi/data_latih_aspek.csv",
    "laporan_data_latih": "08_anotasi/laporan_data_latih.csv",
    "laporan_terarah": "08_anotasi/laporan_terarah.csv",
    "laporan_tambahan": "08_anotasi/laporan_tambahan.csv",
    "data_latih_sentimen": "08_anotasi/data_latih_sentimen.csv",
    "laporan_data_latih_sentimen": "08_anotasi/laporan_data_latih_sentimen.csv",
    "model": "09_model",
    "runs": "09_model/runs.csv",
    "smsa": "09_model/sumber/smsa",
    "evaluasi": "10_evaluasi",
    "kelayakan_aspek": "10_evaluasi/kelayakan_aspek.csv",
    "validasi_aspek": "10_evaluasi/validasi_aspek.csv",
    "hasil": "11_hasil",
    "kalimat_berlabel": "11_hasil/kalimat_berlabel.csv",
}

JUMLAH_KELURAHAN: dict[str, int] = {
    "Blimbing": 11,
    "Kedungkandang": 12,
    "Klojen": 11,
    "Lowokwaru": 12,
    "Sukun": 11,
}

LABEL: dict[str, list[str]] = {
    "metode_merek": ["otomatis", "manual", "AI"],
    "keputusan_kelompok": ["gabung", "pisah", "pisah_semua"],
    "wilayah": ["masuk", "keluar", "cek_wilayah"],
    "wilayah_manual": ["masuk", "keluar"],
    "jenis": ["kopi", "bukan"],
    "jangkauan": ["malang_raya", "jawa_timur", "nasional"],
    "tipe": ["chain", "independen"],
    "status_tempat": ["buka", "tutup_sementara", "tutup_permanen"],
    "bahasa_manual": ["id", "en", "jw", "lainnya"],
    "bahasa_layak": ["id", "en", "jw"],
    "bahasa_terjemahan": ["en", "jw"],
    "disunting": ["ya", "tidak"],
    "benar_ruang_belajar": ["ya", "tidak"],
    "ya_tidak": ["ya", "tidak"],
    "alasan_tidak_coffee_shop": ["bukan_kafe_kopi", "tidak_permanen", "tanpa_tempat_duduk"],
    "aspek": ["tangibles", "reliability", "responsiveness", "assurance", "empathy", "lainnya"],
    "sentimen": ["positif", "netral", "negatif"],
    "sumber_label": ["mayoritas", "diskusi", "penengah"],
    "penengah": ["diskusi", "penengah"],
}

SELECTOR_WAJIB = [
    "feed",
    "hasil_tautan",
    "akhir_daftar",
    "panel_utama",
    "nama",
    "alamat",
    "rating_blok",
    "kategori",
    "tab_ulasan",
    "tombol_urutkan",
    "menu_urutkan",
    "panel_ulasan",
    "kartu_ulasan",
    "teks_ulasan",
    "bintang_ulasan",
    "label_waktu",
    "tombol_lainnya",
]

KUNCI_WAJIB = [
    "kelurahan",
    "catatan_kelurahan",
    "jenis",
    "kueri_tambahan",
    "batas_hasil_pencarian",
    "bahasa_ui",
    "zoom_koordinat",
    "kejenuhan",
    "ambang_kemiripan_nama",
    "min_ulasan_id",
    "ambang_proporsi",
    "ambang_sensitivitas",
    "ambang_kappa",
    "maks_hari_ambil",
    "kata_kunci",
    "kata_jenis_kopi",
    "versi_kata_kunci",
    "model_deteksi_bahasa",
    "n_sampel_validasi_bahasa",
    "pemisah_kalimat",
    "kamus_normalisasi",
    "jumlah_anotator",
    "target_data_latih_acak",
    "min_per_kelas_latih",
    "kelipatan_kandidat_terarah",
    "kata_penanda_latih",
    "ukuran_batch_tambahan",
    "model",
    "ambang_f1",
    "ambang_kurva",
    "min_merek_per_kelompok",
    "seed",
    "profil_chrome",
    "jeda_aksi",
    "jeda_detail",
    "jeda_toko",
    "batas_gulir",
    "batas_gulir_tanpa_tambahan",
    "jeda_gulir",
    "batas_gulir_ulasan",
    "teks_terbaru",
    "teks_lihat_asli",
    "ukuran_sampel_validasi",
    "maks_putaran_validasi",
    "selector",
]

BILANGAN_BULAT_POSITIF = [
    "batas_hasil_pencarian",
    "min_ulasan_id",
    "maks_hari_ambil",
    "jumlah_anotator",
    "target_data_latih_acak",
    "min_per_kelas_latih",
    "kelipatan_kandidat_terarah",
    "ukuran_batch_tambahan",
    "min_merek_per_kelompok",
    "batas_gulir",
    "batas_gulir_tanpa_tambahan",
    "batas_gulir_ulasan",
    "ukuran_sampel_validasi",
    "maks_putaran_validasi",
    "n_sampel_validasi_bahasa",
]

AMBANG_PROPORSI = [
    "ambang_proporsi",
    "ambang_kemiripan_nama",
    "ambang_kappa",
    "ambang_f1",
    "ambang_kurva",
]

DAFTAR_STRING_WAJIB = ["jenis", "pemisah_kalimat", "teks_lihat_asli"]

STRING_WAJIB = ["versi_kata_kunci", "model_deteksi_bahasa", "profil_chrome", "catatan_kelurahan", "teks_terbaru", "kamus_normalisasi"]

JEDA_WAJIB = ["jeda_aksi", "jeda_detail", "jeda_toko", "jeda_gulir"]

POLA_KOORDINAT = re.compile(r"^-?\d+(\.\d+)?,\s*-?\d+(\.\d+)?$")


def load_config(path: str | Path = "config.yaml") -> dict:
    """Membaca dan memvalidasi config.yaml, lalu mengembalikan dict dengan kunci _root berisi folder config."""
    lokasi = Path(path)
    if not lokasi.exists():
        raise GalatPipeline(f"Config tidak ditemukan: {path}")
    with lokasi.open(encoding="utf-8") as berkas:
        try:
            cfg = yaml.safe_load(berkas)
        except yaml.YAMLError as kesalahan:
            raise GalatPipeline(f"config.yaml tidak bisa dibaca: {kesalahan}") from kesalahan
    if not isinstance(cfg, dict):
        raise GalatPipeline("config.yaml harus berupa mapping")
    galat = _validasi(cfg)
    if galat:
        raise GalatPipeline("Config tidak valid:\n- " + "\n- ".join(galat))
    cfg["_root"] = lokasi.resolve().parent
    return cfg


def jalur(cfg: dict, kunci: str) -> Path:
    """Mengembalikan path lengkap berkas yang dikenal dengan kunci BERKAS."""
    return cfg["_root"] / BERKAS[kunci]


def jalur_putaran(cfg: dict, kunci: str, putaran: int) -> Path:
    """Mengembalikan path berkas untuk putaran tertentu; putaran selain 1 diberi akhiran _p<putaran>."""
    path = jalur(cfg, kunci)
    return path if putaran == 1 else path.with_name(f"{path.stem}_p{putaran}{path.suffix}")


def _validasi(cfg) -> list[str]:
    if not isinstance(cfg, dict):
        return ["isi config harus berupa mapping YAML"]
    galat = [f"Kunci hilang: {kunci}" for kunci in KUNCI_WAJIB if kunci not in cfg]
    for kunci in BILANGAN_BULAT_POSITIF:
        _cek_teratas(cfg, galat, kunci, _bulat(1), "harus bilangan bulat > 0")
    _cek_teratas(cfg, galat, "zoom_koordinat", _bulat(1, 21), "harus bilangan bulat antara 1 dan 21")
    _cek_teratas(cfg, galat, "seed", _bulat(0), "harus bilangan bulat >= 0")
    for kunci in AMBANG_PROPORSI:
        _cek_teratas(cfg, galat, kunci, _proporsi, "harus angka dalam rentang (0, 1]")
    _cek_teratas(
        cfg,
        galat,
        "ambang_sensitivitas",
        _daftar_tidak_kosong(_sensitivitas),
        "harus list tidak kosong berisi angka dalam rentang (0, 1)",
    )
    for kunci in DAFTAR_STRING_WAJIB:
        _cek_teratas(cfg, galat, kunci, _daftar_tidak_kosong(_string_terisi), "harus list tidak kosong berisi string tidak kosong")
    _cek_teratas(cfg, galat, "bahasa_ui", lambda nilai: nilai in ("id", "en"), "harus 'id' atau 'en'")
    for kunci in STRING_WAJIB:
        _cek_teratas(cfg, galat, kunci, _string_terisi, "harus string tidak kosong")
    for kunci in JEDA_WAJIB:
        _cek_teratas(cfg, galat, kunci, _pasangan_jeda, "harus list 2 angka dengan 0 <= a <= b")
    _cek_bagian(cfg, galat, "kejenuhan", _cek_kejenuhan)
    _cek_bagian(cfg, galat, "kata_kunci", _cek_kata_kunci)
    _cek_bagian(cfg, galat, "kata_jenis_kopi", _cek_kata_jenis_kopi)
    _cek_bagian(cfg, galat, "kata_penanda_latih", _cek_kata_penanda_latih)
    _cek_bagian(cfg, galat, "model", _cek_model)
    _cek_bagian(cfg, galat, "selector", _cek_selector)
    if "kueri_tambahan" in cfg:
        _cek_kueri_tambahan(cfg["kueri_tambahan"], galat)
    if "kelurahan" in cfg:
        _cek_kelurahan(cfg["kelurahan"], galat)
    return galat


def _cek(wadah: dict, galat: list[str], kunci: str, syarat, pesan: str, awalan: str = "") -> None:
    if not syarat(wadah.get(kunci)):
        galat.append(f"{awalan}{kunci} {pesan}")


def _cek_teratas(cfg: dict, galat: list[str], kunci: str, syarat, pesan: str) -> None:
    if kunci in cfg:
        _cek(cfg, galat, kunci, syarat, pesan)


def _cek_bagian(cfg: dict, galat: list[str], kunci: str, pemeriksa) -> None:
    if kunci not in cfg:
        return
    if not isinstance(cfg[kunci], dict):
        galat.append(f"{kunci} harus berupa dict")
        return
    pemeriksa(cfg[kunci], galat)


def _cek_kejenuhan(bagian: dict, galat: list[str]) -> None:
    _cek(bagian, galat, "jendela", _bulat(1), "harus bilangan bulat >= 1", "kejenuhan.")
    _cek(bagian, galat, "maks_baru", _bulat(0), "harus bilangan bulat >= 0", "kejenuhan.")


def _cek_kata_kunci(bagian: dict, galat: list[str]) -> None:
    for kunci in ("kuat", "lemah"):
        _cek(bagian, galat, kunci, _daftar_tidak_kosong(_string_terisi), "harus list tidak kosong berisi string tidak kosong", "kata_kunci.")


def _cek_kata_jenis_kopi(bagian: dict, galat: list[str]) -> None:
    for kunci in ("kategori", "nama"):
        _cek(bagian, galat, kunci, _daftar_tidak_kosong(_string_terisi), "harus list tidak kosong berisi string tidak kosong", "kata_jenis_kopi.")


def _cek_kata_penanda_latih(bagian: dict, galat: list[str]) -> None:
    for aspek in bagian:
        if aspek not in LABEL["aspek"]:
            galat.append(f"kata_penanda_latih.{aspek} bukan aspek")
            continue
        _cek(bagian, galat, aspek, _daftar_tidak_kosong(_string_terisi), "harus list tidak kosong berisi string tidak kosong", "kata_penanda_latih.")


def _cek_model(bagian: dict, galat: list[str]) -> None:
    awalan = "model."
    _cek(bagian, galat, "nama", _string_terisi, "harus string tidak kosong", awalan)
    _cek(bagian, galat, "learning_rate", _daftar_tidak_kosong(_positif), "harus list tidak kosong berisi angka > 0", awalan)
    for kunci in ("batch", "epoch", "seed_fase2"):
        _cek(bagian, galat, kunci, _daftar_tidak_kosong(_bulat()), "harus list tidak kosong berisi bilangan bulat", awalan)
    for kunci in ("seed_fase1", "max_token"):
        _cek(bagian, galat, kunci, _bulat(), "harus bilangan bulat", awalan)


def _cek_selector(bagian: dict, galat: list[str]) -> None:
    for kunci in SELECTOR_WAJIB:
        _cek(bagian, galat, kunci, _string_terisi, "harus string tidak kosong", "selector.")


def _cek_kueri_tambahan(daftar, galat: list[str]) -> None:
    if not isinstance(daftar, list):
        galat.append("kueri_tambahan harus list")
        return
    for indeks, item in enumerate(daftar):
        awalan = f"kueri_tambahan[{indeks}]."
        if not isinstance(item, dict):
            galat.append(f"kueri_tambahan[{indeks}] harus dict")
            continue
        _cek(item, galat, "kueri", _string_terisi, "harus string tidak kosong", awalan)
        _cek(item, galat, "untuk_kueri", _string_terisi, "harus string tidak kosong", awalan)
        if "koordinat" in item:
            _cek(item, galat, "koordinat", _koordinat, "harus berformat 'lintang,bujur'", awalan)


def _cek_kelurahan(daftar, galat: list[str]) -> None:
    if not isinstance(daftar, list):
        galat.append("kelurahan harus list")
        return
    nama_terpakai: set[str] = set()
    jumlah = {kecamatan: 0 for kecamatan in JUMLAH_KELURAHAN}
    for indeks, item in enumerate(daftar):
        awalan = f"kelurahan[{indeks}]."
        if not isinstance(item, dict):
            galat.append(f"kelurahan[{indeks}] harus dict")
            continue
        _cek(item, galat, "nama", _string_terisi, "harus string tidak kosong", awalan)
        _cek(item, galat, "kecamatan", _kecamatan, f"harus salah satu dari {list(JUMLAH_KELURAHAN)}", awalan)
        nama = item.get("nama")
        if _string_terisi(nama):
            if nama in nama_terpakai:
                galat.append(f"Nama kelurahan ganda: {nama}")
            nama_terpakai.add(nama)
        kecamatan = item.get("kecamatan")
        if _kecamatan(kecamatan):
            jumlah[kecamatan] += 1
    for kecamatan, seharusnya in JUMLAH_KELURAHAN.items():
        if jumlah[kecamatan] != seharusnya:
            galat.append(f"Jumlah kelurahan {kecamatan}: ditemukan {jumlah[kecamatan]}, seharusnya {seharusnya}")
    total_seharusnya = sum(JUMLAH_KELURAHAN.values())
    total = sum(jumlah.values())
    if total != total_seharusnya:
        galat.append(f"Total kelurahan: ditemukan {total}, seharusnya {total_seharusnya}")


def _adalah_int(nilai) -> bool:
    return isinstance(nilai, int) and not isinstance(nilai, bool)


def _adalah_angka(nilai) -> bool:
    return isinstance(nilai, (int, float)) and not isinstance(nilai, bool)


def _string_terisi(nilai) -> bool:
    return isinstance(nilai, str) and nilai.strip() != ""


def _bulat(minimal: int | None = None, maksimal: int | None = None):
    def cek(nilai) -> bool:
        return (
            _adalah_int(nilai)
            and (minimal is None or nilai >= minimal)
            and (maksimal is None or nilai <= maksimal)
        )

    return cek


def _proporsi(nilai) -> bool:
    return _adalah_angka(nilai) and 0 < nilai <= 1


def _sensitivitas(nilai) -> bool:
    return _adalah_angka(nilai) and 0 < nilai < 1


def _positif(nilai) -> bool:
    return _adalah_angka(nilai) and nilai > 0


def _daftar_tidak_kosong(pemeriksa):
    def cek(nilai) -> bool:
        return isinstance(nilai, list) and len(nilai) > 0 and all(pemeriksa(elemen) for elemen in nilai)

    return cek


def _pasangan_jeda(nilai) -> bool:
    return (
        isinstance(nilai, list)
        and len(nilai) == 2
        and all(_adalah_angka(elemen) for elemen in nilai)
        and 0 <= nilai[0] <= nilai[1]
    )


def _koordinat(nilai) -> bool:
    return isinstance(nilai, str) and POLA_KOORDINAT.fullmatch(nilai) is not None


def _kecamatan(nilai) -> bool:
    return isinstance(nilai, str) and nilai in JUMLAH_KELURAHAN
