"""Tahap kandidat: menyusun kueri Google Maps, mengumpulkan dan mengambil detail tempat, lalu menyaring wilayah."""

import argparse
from datetime import datetime
from urllib.parse import quote_plus

import pandas as pd

from src.config import BERKAS, JUMLAH_KELURAHAN, jalur
from src.galat import GalatPipeline
from src.logbook import catat
from src.parsing import ekstrak_koordinat, ekstrak_place_id, tentukan_wilayah
from src.pipeline import browser
from src.storage import baca_csv, tulis_csv, wajib_ada

KOLOM_KANDIDAT = ["place_id", "nama_hasil", "link", "lat", "lng", "kueri_pertama", "kelurahan"]
KOLOM_LOG = ["urutan", "kueri", "kelurahan", "jenis", "untuk_kueri", "koordinat", "n_hasil", "n_baru", "n_tanpa_id", "terpotong", "waktu"]
KOLOM_DETAIL = ["place_id", "link", "nama", "alamat", "rating", "review_count", "kategori_gmaps", "status", "catatan_detail", "waktu_ambil"]


def susun_kueri(cfg: dict) -> list[dict]:
    """Menyusun daftar kueri dari kombinasi kelurahan dan jenis tempat ditambah kueri_tambahan dari config."""
    kueri = [
        {
            "kueri": f"{jenis} {kelurahan['nama']} Malang",
            "kelurahan": kelurahan["nama"],
            "jenis": jenis,
            "untuk_kueri": "",
            "koordinat": "",
        }
        for kelurahan in cfg["kelurahan"]
        for jenis in cfg["jenis"]
    ]
    kueri += [
        {
            "kueri": item["kueri"],
            "kelurahan": "",
            "jenis": "tambahan",
            "untuk_kueri": item["untuk_kueri"],
            "koordinat": item.get("koordinat", ""),
        }
        for item in cfg["kueri_tambahan"]
    ]
    return kueri


def buat_url_pencarian(kueri: str, koordinat: str, bahasa_ui: str, zoom: int) -> str:
    """Membentuk URL pencarian Google Maps dari kueri, koordinat opsional, bahasa antarmuka, dan zoom."""
    url = "https://www.google.com/maps/search/" + quote_plus(kueri)
    if koordinat:
        url += f"/@{koordinat.replace(' ', '')},{zoom}z"
    return url + f"?hl={bahasa_ui}"


def evaluasi_kejenuhan(log_df: pd.DataFrame, cfg: dict) -> list[str]:
    """Mengembalikan daftar masalah gerbang kejenuhan: kueri yang belum dijalankan, kueri terpotong tanpa lanjutan, dan tempat baru yang masih banyak."""
    masalah = []
    dijalankan = set(log_df["kueri"])
    belum = [q["kueri"] for q in susun_kueri(cfg) if q["kueri"] not in dijalankan]
    if belum:
        masalah.append(f"{len(belum)} kueri belum dijalankan (jalankan: python main.py cari)")

    lanjutan = {t["untuk_kueri"] for t in cfg["kueri_tambahan"] if t["kueri"] in dijalankan}
    terpotong = log_df[log_df["terpotong"].astype(str) == "True"]["kueri"]
    for kueri in dict.fromkeys(terpotong):
        if kueri not in lanjutan:
            masalah.append(
                f"Kueri terpotong tanpa kueri lanjutan: '{kueri}' (tambahkan kueri_tambahan dengan untuk_kueri: '{kueri}')"
            )

    if not log_df.empty:
        tambahan = log_df[log_df["untuk_kueri"].astype(str).str.strip().ne("")]
        if not tambahan.empty:
            urut = tambahan.sort_values(by="urutan", key=lambda kolom: pd.to_numeric(kolom))
            jendela = cfg["kejenuhan"]["jendela"]
            total = int(pd.to_numeric(urut.tail(jendela)["n_baru"]).sum())
            maks_baru = cfg["kejenuhan"]["maks_baru"]
            if total > maks_baru:
                masalah.append(
                    f"Belum jenuh: {total} tempat baru pada {jendela} kueri_tambahan terakhir (maks {maks_baru}); tambahkan kueri_tambahan"
                )
    return masalah


def _tanpa_ulasan(df: pd.DataFrame) -> pd.Series:
    return (df["catatan_detail"] == "gagal_parse_ulasan") & (df["review_count"].astype(str).str.strip() == "")


def saring_wilayah(detail_df: pd.DataFrame, daftar_kecamatan: list[str]) -> pd.DataFrame:
    """Menambahkan status wilayah dan alasan keluar pada setiap baris detail tempat."""
    hasil = detail_df.copy()
    hasil.loc[_tanpa_ulasan(hasil), "review_count"] = "0"
    wilayah = [
        _wilayah_baris(status, alamat, daftar_kecamatan)
        for status, alamat in zip(hasil["status"], hasil["alamat"])
    ]
    hasil["wilayah_status"] = [status for status, _ in wilayah]
    hasil["alasan_keluar"] = [alasan for _, alasan in wilayah]
    hasil["wilayah_manual"] = ""
    return hasil


def _wilayah_baris(status: str, alamat: str, daftar_kecamatan: list[str]) -> tuple[str, str]:
    if status == "tutup_permanen":
        return "keluar", "tutup permanen"
    return tentukan_wilayah(alamat, daftar_kecamatan)


def jalankan_uji_cari(cfg: dict, args: argparse.Namespace) -> None:
    """Membuka satu kueri di Google Maps dan menulis hasil pencarian ke uji_coba/uji_cari.csv."""
    url = buat_url_pencarian(args.kueri, "", cfg["bahasa_ui"], cfg["zoom_koordinat"])
    driver = browser.buat_driver(cfg)
    try:
        hasil = browser.cari_tempat(driver, url, cfg)
        print(f"Jumlah hasil: {len(hasil)}")
        for item in hasil[:5]:
            print(f"- {item['nama']}")
        if hasil:
            detail = browser.ambil_detail(driver, hasil[0]["link"], cfg)
            for kunci, nilai in detail.items():
                print(f"{kunci}: {nilai}")
    finally:
        driver.quit()

    df = pd.DataFrame(
        [
            {
                "nama_hasil": item["nama"],
                "link": item["link"],
                "place_id": ekstrak_place_id(item["link"]) or "",
            }
            for item in hasil
        ],
        columns=["nama_hasil", "link", "place_id"],
    )
    tulis_csv(df, jalur(cfg, "uji_cari"), boleh_timpa=True)
    catat(cfg, "uji_cari", f"kueri '{args.kueri}'", "", len(hasil), BERKAS["uji_cari"])


def _baca_atau_kosong(path, kolom: list[str]) -> pd.DataFrame:
    return baca_csv(path) if path.exists() else pd.DataFrame(columns=kolom)


def _pastikan_jenuh(masalah: list[str]) -> None:
    if masalah:
        raise GalatPipeline("Gerbang kejenuhan belum lolos:\n- " + "\n- ".join(masalah))


def jalankan_cari(cfg: dict, args: argparse.Namespace) -> None:
    """Menjalankan kueri yang belum ada di log, lalu menambah kandidat_mentah.csv dan log_pencarian.csv."""
    path_log = jalur(cfg, "log_pencarian")
    path_kandidat = jalur(cfg, "kandidat_mentah")
    daftar_log = _baca_atau_kosong(path_log, KOLOM_LOG).to_dict("records")
    daftar_kandidat = _baca_atau_kosong(path_kandidat, KOLOM_KANDIDAT).to_dict("records")

    sudah = {baris["kueri"] for baris in daftar_log}
    pending = [q for q in susun_kueri(cfg) if q["kueri"] not in sudah]
    if not pending:
        raise GalatPipeline(
            "Semua kueri sudah dijalankan. Untuk kueri lanjutan, tambahkan kueri_tambahan di config.yaml lalu jalankan lagi."
        )

    sebelum = len(daftar_kandidat)
    ids = {baris["place_id"] for baris in daftar_kandidat}
    driver = browser.buat_driver(cfg)
    try:
        for q in pending:
            urutan = len(daftar_log) + 1
            url = buat_url_pencarian(q["kueri"], q["koordinat"], cfg["bahasa_ui"], cfg["zoom_koordinat"])
            hasil = browser.cari_tempat(driver, url, cfg)

            n_tanpa_id = 0
            pid_unik: set[str] = set()
            n_baru = 0
            for item in hasil:
                pid = ekstrak_place_id(item["link"])
                if pid is None:
                    n_tanpa_id += 1
                    continue
                pid_unik.add(pid)
                if pid in ids:
                    continue
                ids.add(pid)
                n_baru += 1
                koordinat = ekstrak_koordinat(item["link"])
                daftar_kandidat.append(
                    {
                        "place_id": pid,
                        "nama_hasil": item["nama"],
                        "link": item["link"],
                        "lat": koordinat[0] if koordinat else "",
                        "lng": koordinat[1] if koordinat else "",
                        "kueri_pertama": q["kueri"],
                        "kelurahan": q["kelurahan"],
                    }
                )

            n_hasil = len(pid_unik)
            terpotong = n_hasil >= cfg["batas_hasil_pencarian"]
            daftar_log.append(
                {
                    "urutan": urutan,
                    "kueri": q["kueri"],
                    "kelurahan": q["kelurahan"],
                    "jenis": q["jenis"],
                    "untuk_kueri": q["untuk_kueri"],
                    "koordinat": q["koordinat"],
                    "n_hasil": n_hasil,
                    "n_baru": n_baru,
                    "n_tanpa_id": n_tanpa_id,
                    "terpotong": terpotong,
                    "waktu": datetime.now().isoformat(timespec="seconds"),
                }
            )
            tulis_csv(pd.DataFrame(daftar_kandidat, columns=KOLOM_KANDIDAT), path_kandidat, boleh_timpa=True)
            tulis_csv(pd.DataFrame(daftar_log, columns=KOLOM_LOG), path_log, boleh_timpa=True)
            print(f"[{urutan}] {q['kueri']}: hasil {n_hasil}, baru {n_baru}, terpotong {terpotong}")
            browser.jeda(cfg["jeda_toko"])
    finally:
        driver.quit()

    catat(cfg, "cari", f"{len(pending)} kueri dijalankan", sebelum, len(daftar_kandidat), BERKAS["kandidat_mentah"])


def jalankan_kejenuhan(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca log_pencarian.csv dan memeriksa gerbang kejenuhan pencarian, tanpa menulis berkas data."""
    path_log = jalur(cfg, "log_pencarian")
    wajib_ada((path_log, "cari"))
    log = baca_csv(path_log)
    masalah = evaluasi_kejenuhan(log, cfg)
    total = int(pd.to_numeric(log["n_baru"]).sum())
    terpotong = int((log["terpotong"].astype(str) == "True").sum())
    print(f"Kueri: {len(log)}, terpotong: {terpotong}, tempat baru total: {total}")
    _pastikan_jenuh(masalah)
    print("Gerbang kejenuhan LOLOS")
    catat(cfg, "kejenuhan", "lolos", len(log), len(log), BERKAS["log_pencarian"])


def jalankan_detail(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kandidat_mentah.csv dan log_pencarian.csv, lalu menambah detail_tempat.csv untuk tiap tempat yang belum diambil."""
    path_kandidat = jalur(cfg, "kandidat_mentah")
    path_log = jalur(cfg, "log_pencarian")
    path_detail = jalur(cfg, "detail_tempat")
    wajib_ada((path_kandidat, "cari"), (path_log, "cari"))
    _pastikan_jenuh(evaluasi_kejenuhan(baca_csv(path_log), cfg))

    kandidat = baca_csv(path_kandidat)
    daftar_detail = _baca_atau_kosong(path_detail, KOLOM_DETAIL).to_dict("records")
    sudah = {baris["place_id"] for baris in daftar_detail}
    pending = [baris for baris in kandidat.to_dict("records") if baris["place_id"] not in sudah]
    if not pending:
        raise GalatPipeline("detail_tempat.csv sudah lengkap.")

    sebelum = len(daftar_detail)
    driver = browser.buat_driver(cfg)
    try:
        for indeks, baris in enumerate(pending, start=1):
            d = browser.ambil_detail(driver, baris["link"], cfg)
            daftar_detail.append(
                {
                    "place_id": baris["place_id"],
                    "link": baris["link"],
                    **d,
                    "waktu_ambil": datetime.now().isoformat(timespec="seconds"),
                }
            )
            tulis_csv(pd.DataFrame(daftar_detail, columns=KOLOM_DETAIL), path_detail, boleh_timpa=True)
            print(f"{indeks}/{len(pending)} {baris['nama_hasil']}")
            browser.jeda(cfg["jeda_detail"])
    finally:
        driver.quit()

    catat(cfg, "detail", f"{len(pending)} tempat diambil", sebelum, len(daftar_detail), BERKAS["detail_tempat"])


def jalankan_saring_wilayah(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca detail_tempat.csv dan kandidat_mentah.csv, lalu menulis kandidat_wilayah.csv dengan status wilayah tiap tempat."""
    path_detail = jalur(cfg, "detail_tempat")
    path_kandidat = jalur(cfg, "kandidat_mentah")
    path_wilayah = jalur(cfg, "kandidat_wilayah")
    wajib_ada((path_detail, "detail"), (path_kandidat, "cari"))

    detail = baca_csv(path_detail)
    kandidat = baca_csv(path_kandidat)
    sudah = set(detail["place_id"])
    kurang = [pid for pid in kandidat["place_id"] if pid not in sudah]
    if kurang:
        raise GalatPipeline(f"Detail belum lengkap untuk {len(kurang)} tempat (jalankan: python main.py detail)")

    hasil = saring_wilayah(detail, list(JUMLAH_KELURAHAN))
    tulis_csv(hasil, path_wilayah)
    n_tanpa_ulasan = int(_tanpa_ulasan(detail).sum())
    print(f"{n_tanpa_ulasan} tempat gagal_parse_ulasan (tanpa ulasan) diisi review_count = 0")

    hitung = hasil["wilayah_status"].value_counts()
    for status, jumlah in hitung.items():
        print(f"{status}: {jumlah}")
    if (hasil["wilayah_status"] == "cek_wilayah").any():
        print(
            f"Isi kolom wilayah_manual (masuk/keluar) untuk baris cek_wilayah di {path_wilayah} sebelum merek_draf."
        )

    ringkasan = ", ".join(f"{status} {jumlah}" for status, jumlah in hitung.items())
    catat(cfg, "saring_wilayah", ringkasan, len(detail), int((hasil["wilayah_status"] == "masuk").sum()), BERKAS["kandidat_wilayah"])
