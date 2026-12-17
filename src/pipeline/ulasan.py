"""Tahap ulasan: mengambil ulasan per gerai dari Google Maps, menyaring ke jendela waktu, dan menggabungkannya menjadi ulasan mentah."""

import argparse
import os
from datetime import date, datetime

import pandas as pd
import yaml

from src.config import BERKAS, jalur
from src.galat import DiblokirGoogle, GalatPipeline, daftar_contoh
from src.logbook import catat
from src.parsing import dalam_jendela, umur_bulan
from src.pipeline import browser
from src.storage import baca_csv, tulis_csv, wajib_ada

KOLOM_DAFTAR = ["place_id", "link", "nama"]
KOLOM_HASIL_SCRAPE = ["review_id", "teks", "rating", "label_waktu", "diedit", "terjemahan_google"]
KOLOM_ULASAN = ["review_id", "place_id", "link", "teks", "rating", "label_waktu", "diedit", "terjemahan_google", "tanggal_ambil", "waktu_ambil"]
KOLOM_LAPORAN = ["place_id", "nama", "n_total", "n_dalam_jendela", "n_label_tak_dikenal", "alasan_berhenti", "n_terpotong", "perlu_cek", "tanggal_ambil", "waktu_ambil"]
ALASAN_BERSIH = ("label_tahunan", "ulasan_habis")


def nama_berkas_toko(place_id: str) -> str:
    """Mengembalikan nama berkas CSV per gerai dari place_id dengan tanda titik dua diganti garis bawah."""
    return place_id.replace(":", "_") + ".csv"


def susun_daftar_gerai(coffee_shop_df: pd.DataFrame, wilayah_df: pd.DataFrame) -> pd.DataFrame:
    """Menyusun daftar gerai coffee shop beserta link dan nama dari kandidat wilayah."""
    coffee_shop = coffee_shop_df.loc[coffee_shop_df["keputusan"] == "coffee_shop", ["place_id"]]
    hasil = (
        coffee_shop
        .merge(wilayah_df[["place_id", "link", "nama"]], on="place_id")
        .sort_values(["nama", "place_id"])
        .reset_index(drop=True)
    )
    return hasil[KOLOM_DAFTAR]


def ringkas_ambil(place_id: str, nama: str, ulasan: list[dict], info: dict, tanggal: str, waktu: str) -> dict:
    """Merangkum hasil pengambilan satu gerai menjadi satu baris laporan beserta penanda perlu cek."""
    labels = [item["label_waktu"] for item in ulasan]
    n_label_tak_dikenal = sum(umur_bulan(label) is None for label in labels)
    perlu_cek = info["alasan_berhenti"] not in ALASAN_BERSIH or info["n_terpotong"] > 0 or n_label_tak_dikenal > 0
    return {
        "place_id": place_id,
        "nama": nama,
        "n_total": len(ulasan),
        "n_dalam_jendela": sum(dalam_jendela(label) for label in labels),
        "n_label_tak_dikenal": n_label_tak_dikenal,
        "alasan_berhenti": info["alasan_berhenti"],
        "n_terpotong": info["n_terpotong"],
        "perlu_cek": perlu_cek,
        "tanggal_ambil": tanggal,
        "waktu_ambil": waktu,
    }


def ringkas_galat(place_id: str, nama: str, galat: Exception, tanggal: str, waktu: str) -> dict:
    """Merangkum galat pengambilan satu gerai menjadi baris laporan dengan jenis galat sebagai alasan berhenti."""
    alasan = f"galat: {type(galat).__name__}: {galat}"[:200]
    return ringkas_ambil(place_id, nama, [],{"alasan_berhenti": alasan, "n_terpotong": 0}, tanggal, waktu)


def ganti_baris_laporan(laporan_df: pd.DataFrame, baris: dict) -> pd.DataFrame:
    """Mengganti baris laporan dengan place_id yang sama, atau menambahkannya bila belum ada."""
    sisa = laporan_df[laporan_df["place_id"] != baris["place_id"]]
    return pd.concat([sisa, pd.DataFrame([baris])], ignore_index=True)[KOLOM_LAPORAN]


def rentang_hari(daftar_tanggal: list[str]) -> int:
    """Menghitung jumlah hari inklusif dari tanggal pengambilan paling awal sampai paling akhir."""
    if not daftar_tanggal:
        return 0
    tanggal = [date.fromisoformat(item) for item in daftar_tanggal]
    return (max(tanggal) - min(tanggal)).days + 1


def gabung_ulasan(semua_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Menghapus ulasan ganda, menyaring ke jendela waktu, dan mengembalikan ulasan beserta ringkasan jumlahnya."""
    tanpa_ganda = semua_df.drop_duplicates(subset="review_id", keep="first")
    labels = tanpa_ganda["label_waktu"]
    dalam = labels.map(dalam_jendela).astype(bool)
    hasil = tanpa_ganda[dalam].reset_index(drop=True)
    info = {
        "n_total": len(semua_df),
        "n_ganda": len(semua_df) - len(tanpa_ganda),
        "n_luar_jendela": int((~dalam).sum()),
        "label_tak_dikenal": sorted(set(labels[labels.map(umur_bulan).isna()])),
    }
    return hasil[KOLOM_ULASAN], info


def _baca_laporan(path) -> pd.DataFrame:
    return baca_csv(path) if path.exists() else pd.DataFrame(columns=KOLOM_LAPORAN)


def _simpan_snapshot(cfg: dict) -> None:
    path = jalur(cfg, "config_snapshot")
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    isi = {kunci: nilai for kunci, nilai in cfg.items() if kunci != "_root"}
    tmp.write_text(yaml.safe_dump(isi, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _siapkan_ulang(cfg: dict, daftar: pd.DataFrame, args: argparse.Namespace) -> list[dict]:
    place_id = args.ulang
    baris = daftar[daftar["place_id"] == place_id]
    if baris.empty:
        raise GalatPipeline(f"place_id {place_id} tidak ada di daftar_gerai")
    if not (args.alasan or "").strip():
        raise GalatPipeline("--alasan wajib diisi untuk --ulang")
    berkas = jalur(cfg, "per_toko") / nama_berkas_toko(place_id)
    if not berkas.exists():
        raise GalatPipeline(f"Berkas {berkas} belum ada. Jalankan: python main.py ambil")
    arsip = jalur(cfg, "arsip_ulang") / f"{berkas.stem}_{datetime.now():%Y%m%d%H%M%S}.csv"
    arsip.parent.mkdir(parents=True, exist_ok=True)
    os.replace(berkas, arsip)
    catat(cfg, "ambil_ulang", f"{place_id}: {args.alasan}", "", "", str(arsip.relative_to(cfg["_root"])))
    return baris.to_dict("records")


def _urutan_terbaru_ok(labels: list[str]) -> bool:
    umur = [u for u in (umur_bulan(label) for label in labels) if u is not None]
    return all(a <= b for a, b in zip(umur, umur[1:]))


def _cetak_uji(nama: str, df: pd.DataFrame, info: dict) -> None:
    labels = list(df["label_waktu"])
    tak_dikenal = sorted({label for label in labels if umur_bulan(label) is None})
    print(f"Gerai: {nama}")
    print(f"Jumlah ulasan: {len(df)}, alasan_berhenti: {info['alasan_berhenti']}, n_terpotong: {info['n_terpotong']}")
    print(f"Teks kosong: {int((df['teks'] == '').sum())}, terjemahan_google: {int(df['terjemahan_google'].sum())}")
    print(f"Label tak dikenal: {daftar_contoh(tak_dikenal)}")
    print(f"3 label pertama: {labels[:3]}")
    print(f"3 label terakhir: {labels[-3:]}")
    print(f"Urutan Terbaru: {'OK' if _urutan_terbaru_ok(labels) else 'PERIKSA'}")


def jalankan_daftar_gerai(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca coffee_shop_gerai.csv dan kandidat_wilayah.csv, lalu menulis daftar_gerai.csv."""
    path_coffee_shop = jalur(cfg, "coffee_shop_gerai")
    path_wilayah = jalur(cfg, "kandidat_wilayah")
    wajib_ada((path_coffee_shop, "cek_coffee_shop"), (path_wilayah, "saring_wilayah"))
    coffee_shop = baca_csv(path_coffee_shop)
    hasil = susun_daftar_gerai(coffee_shop, baca_csv(path_wilayah))
    tulis_csv(hasil, jalur(cfg, "daftar_gerai"))
    print(f"Jumlah gerai: {len(hasil)}")
    catat(cfg, "daftar_gerai", f"{len(hasil)} gerai coffee shop", len(coffee_shop), len(hasil), BERKAS["daftar_gerai"])


def jalankan_uji(cfg: dict, args: argparse.Namespace) -> None:
    """Mengambil ulasan beberapa gerai pertama sebagai uji coba dan menulis hasilnya ke folder uji_coba/uji_ulasan."""
    path_daftar = jalur(cfg, "daftar_gerai")
    wajib_ada((path_daftar, "daftar_gerai"))
    gerai = baca_csv(path_daftar).head(args.n)
    folder = jalur(cfg, "uji_ulasan")
    driver = browser.buat_driver(cfg)
    total = 0
    try:
        for baris in gerai.to_dict("records"):
            ulasan, info = browser.ambil_ulasan(driver, baris["link"], cfg)
            df = pd.DataFrame(ulasan, columns=KOLOM_HASIL_SCRAPE)
            tulis_csv(df, folder / nama_berkas_toko(baris["place_id"]), boleh_timpa=True)
            total += len(df)
            _cetak_uji(baris["nama"], df, info)
    finally:
        driver.quit()
    catat(cfg, "uji", f"{len(gerai)} gerai uji", "", total, BERKAS["uji_ulasan"])


def jalankan_ambil(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca daftar_gerai.csv dan mengambil ulasan tiap gerai ke folder per_toko, sambil memperbarui laporan_ambil.csv."""
    path_daftar = jalur(cfg, "daftar_gerai")
    wajib_ada((path_daftar, "daftar_gerai"))
    daftar = baca_csv(path_daftar)
    _simpan_snapshot(cfg)

    folder = jalur(cfg, "per_toko")
    if args.ulang:
        pending = _siapkan_ulang(cfg, daftar, args)
    else:
        pending = [
            baris for baris in daftar.to_dict("records")
            if not (folder / nama_berkas_toko(baris["place_id"])).exists()
        ]
        if not pending:
            raise GalatPipeline(
                'Semua gerai sudah diambil. Untuk mengambil ulang satu gerai: ambil --ulang <place_id> --alasan "..."'
            )

    path_laporan = jalur(cfg, "laporan_ambil")
    laporan = _baca_laporan(path_laporan)
    selesai = 0
    galat = 0
    driver = browser.buat_driver(cfg)
    try:
        for baris in pending:
            pid = baris["place_id"]
            nama = baris["nama"]
            tanggal = date.today().isoformat()
            waktu = datetime.now().isoformat(timespec="seconds")
            try:
                ulasan, info = browser.ambil_ulasan(driver, baris["link"], cfg)
            except DiblokirGoogle:
                raise
            except Exception as galat_ambil:
                laporan = ganti_baris_laporan(laporan, ringkas_galat(pid, nama, galat_ambil, tanggal, waktu))
                tulis_csv(laporan, path_laporan, boleh_timpa=True)
                galat += 1
                print(f"{nama}: GALAT {type(galat_ambil).__name__}: {galat_ambil}")
                continue

            df = pd.DataFrame(ulasan, columns=KOLOM_HASIL_SCRAPE).assign(
                place_id=pid, link=baris["link"], tanggal_ambil=tanggal, waktu_ambil=waktu
            )[KOLOM_ULASAN]
            tulis_csv(df, folder / nama_berkas_toko(pid))

            ringkasan = ringkas_ambil(pid, nama, ulasan, info, tanggal, waktu)
            laporan = ganti_baris_laporan(laporan, ringkasan)
            tulis_csv(laporan, path_laporan, boleh_timpa=True)
            selesai += 1
            print(
                f"{nama}: total {ringkasan['n_total']}, dalam jendela {ringkasan['n_dalam_jendela']}, "
                f"alasan {ringkasan['alasan_berhenti']}, perlu_cek {ringkasan['perlu_cek']}"
            )
            browser.jeda(cfg["jeda_toko"])
    finally:
        driver.quit()
        catat(cfg, "ambil", f"{selesai} gerai selesai, {galat} galat", len(pending), selesai, BERKAS["laporan_ambil"])


def jalankan_gabung(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca folder per_toko dan laporan_ambil.csv, lalu menulis ulasan_mentah.csv berisi ulasan dalam jendela waktu."""
    path_daftar = jalur(cfg, "daftar_gerai")
    path_laporan = jalur(cfg, "laporan_ambil")
    wajib_ada((path_daftar, "daftar_gerai"), (path_laporan, "ambil"))
    daftar = baca_csv(path_daftar)
    folder = jalur(cfg, "per_toko")

    belum = [
        baris["place_id"] for baris in daftar.to_dict("records")
        if not (folder / nama_berkas_toko(baris["place_id"])).exists()
    ]
    if belum:
        raise GalatPipeline(
            f"{len(belum)} gerai belum diambil (jalankan: python main.py ambil): {daftar_contoh(belum)}"
        )
    semua = pd.concat(
        [baca_csv(folder / nama_berkas_toko(pid)) for pid in daftar["place_id"]], ignore_index=True
    )

    r = rentang_hari(list(semua["tanggal_ambil"].unique()))
    maks = cfg["maks_hari_ambil"]
    if r > maks:
        raise GalatPipeline(f"Rentang pengambilan {r} hari, maksimal {maks} hari. Ambil ulang dalam satu blok.")

    laporan = baca_csv(path_laporan)
    bermasalah = laporan[laporan["perlu_cek"] == "True"]["place_id"].tolist()
    if bermasalah:
        print(f"PERINGATAN: {len(bermasalah)} gerai perlu dicek: {daftar_contoh(bermasalah)}")

    hasil, info = gabung_ulasan(semua)
    tulis_csv(hasil, jalur(cfg, "ulasan_mentah"))
    print(
        f"Total: {info['n_total']}, ganda: {info['n_ganda']}, luar jendela: {info['n_luar_jendela']}, "
        f"dalam jendela: {len(hasil)}"
    )
    print(f"Rentang pengambilan: {r} hari")
    print(f"Label tak dikenal: {daftar_contoh(info['label_tak_dikenal'], maks=20)}")
    catat(
        cfg,
        "gabung",
        f"rentang {r} hari; ganda {info['n_ganda']}; luar jendela {info['n_luar_jendela']}",
        info["n_total"],
        len(hasil),
        BERKAS["ulasan_mentah"],
    )
