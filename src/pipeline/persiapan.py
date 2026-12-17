"""Tahap persiapan: memecah ulasan layak menjadi kalimat, lalu mengunci data acuan dengan sidik jari berkas."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import BERKAS, jalur
from src.galat import GalatPipeline
from src.logbook import catat
from src.preprocessing import bersihkan, muat_kamus, pecah_kalimat, siapkan_teks_model
from src.statistik import alokasi_hamilton, ukuran_cochran
from src.storage import baca_csv, sidik_jari, tulis_csv, wajib_ada

KOLOM_KALIMAT = [
    "id_kalimat",
    "review_id",
    "place_id",
    "merek",
    "tipe",
    "rating",
    "diterjemahkan",
    "objek_utama",
    "kalimat",
    "teks_model",
]
KOLOM_META_ULASAN = ["review_id", "place_id", "merek", "tipe", "rating", "diterjemahkan", "objek_utama"]
KOLOM_SIDIK = ["berkas", "sha256", "waktu"]
KUNCI_CONFIG = "config_preprocessing"


def susun_kalimat(ulasan_df: pd.DataFrame, pemisah: list[str], kamus: dict[str, str]) -> pd.DataFrame:
    """Memecah ulasan menjadi kalimat minimal dua kata beserta teks model hasil normalisasinya."""
    baris = []
    for ulasan in ulasan_df.to_dict("records"):
        meta = {kolom: ulasan[kolom] for kolom in KOLOM_META_ULASAN}
        potongan = [kalimat for kalimat in pecah_kalimat(ulasan["teks"], pemisah) if len(bersihkan(kalimat).split()) >= 2]
        for nomor, kalimat in enumerate(potongan, start=1):
            baris.append(
                {
                    "id_kalimat": f"{ulasan['review_id']}_{nomor}",
                    **meta,
                    "kalimat": kalimat,
                    "teks_model": siapkan_teks_model(kalimat, kamus),
                }
            )
    return pd.DataFrame(baris, columns=KOLOM_KALIMAT)


def jalankan_preprocessing(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca sensitivitas_objek.csv, bahasa_ulasan.csv, dan ulasan_mentah.csv serta kamus, lalu menulis kalimat_bersih.csv."""
    path_sidik = jalur(cfg, "sidik_jari")
    if path_sidik.exists():
        raise GalatPipeline("Data acuan sudah dikunci; preprocessing tidak dijalankan ulang.")
    path_sensitivitas = jalur(cfg, "sensitivitas_objek")
    path_bahasa = jalur(cfg, "bahasa_ulasan")
    path_ulasan = jalur(cfg, "ulasan_mentah")
    wajib_ada((path_sensitivitas, "sensitivitas"), (path_bahasa, "impor_terjemahan"), (path_ulasan, "gabung"))
    path_kamus = _jalur_kamus(cfg)
    sensitivitas = baca_csv(path_sensitivitas)
    kolom_objek = [kolom for kolom in sensitivitas.columns if kolom.startswith("objek_")]
    gerai = sensitivitas.loc[(sensitivitas[kolom_objek] == "True").any(axis=1)]
    bahasa = baca_csv(path_bahasa)
    layak = bahasa.loc[(bahasa["layak"] == "True") & bahasa["place_id"].isin(gerai["place_id"])]
    rating = baca_csv(path_ulasan)[["review_id", "rating"]].drop_duplicates("review_id")
    ulasan = layak.merge(rating, on="review_id", how="left").fillna({"rating": ""})
    peta = gerai.set_index("place_id")
    ulasan = ulasan.assign(
        teks=ulasan["teks_analisis"],
        merek=ulasan["place_id"].map(peta["merek"]),
        tipe=ulasan["place_id"].map(peta["tipe"]),
        objek_utama=ulasan["place_id"].map(peta["objek_utama"]),
    )
    kalimat = susun_kalimat(ulasan, cfg["pemisah_kalimat"], muat_kamus(path_kamus))
    tulis_csv(kalimat, jalur(cfg, "kalimat_bersih"))
    objek = kalimat.loc[kalimat["objek_utama"] == "True"]
    print(f"Ulasan: {len(ulasan)}; kalimat: {len(kalimat)}")
    for tipe, n in objek.groupby("tipe").size().items():
        print(f"{tipe}: {n} kalimat objek_utama")
    catat(cfg, "preprocessing", f"{len(ulasan)} ulasan, {len(kalimat)} kalimat", len(ulasan), len(kalimat), BERKAS["kalimat_bersih"])


def periksa_kunci(cfg: dict) -> None:
    """Memastikan berkas yang sudah dikunci tidak hilang atau berubah dengan membandingkan sidik jarinya."""
    path_sidik = jalur(cfg, "sidik_jari")
    if not path_sidik.exists():
        raise GalatPipeline("Data acuan belum dikunci. Jalankan: python main.py kunci_acuan")
    for baris in baca_csv(path_sidik).itertuples(index=False):
        if baris.berkas == KUNCI_CONFIG:
            sekarang = _sidik_config(cfg)
        else:
            path = cfg["_root"] / baris.berkas
            sekarang = sidik_jari(path) if path.exists() else ""
        if sekarang != baris.sha256:
            raise GalatPipeline(f"{baris.berkas} hilang atau berubah sejak dikunci.")


def jalankan_kunci_acuan(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kalimat_bersih.csv, lalu menulis data_acuan_ids.csv dan sidik_jari.csv sebagai pengunci data acuan."""
    path_kalimat = jalur(cfg, "kalimat_bersih")
    path_acuan = jalur(cfg, "data_acuan_ids")
    path_sidik = jalur(cfg, "sidik_jari")
    wajib_ada((path_kalimat, "preprocessing"))
    _pastikan_belum_dikunci(path_acuan, path_sidik)
    path_kamus = _jalur_kamus(cfg)
    kalimat = baca_csv(path_kalimat)
    populasi = kalimat.loc[kalimat["objek_utama"] == "True"]
    if populasi.empty:
        raise GalatPipeline("Tidak ada kalimat objek_utama. Jalankan: python main.py preprocessing")
    n = ukuran_cochran(len(populasi))
    alokasi = alokasi_hamilton(dict(Counter(populasi["tipe"])), n)
    acuan = pd.concat(
        [populasi.loc[populasi["tipe"] == tipe].sample(n=jumlah, random_state=cfg["seed"]) for tipe, jumlah in alokasi.items()]
    )
    tulis_csv(acuan[["id_kalimat", "tipe"]], path_acuan)
    sidik = pd.DataFrame(
        [_baris_sidik_berkas(cfg, path) for path in (path_kalimat, path_acuan, path_kamus)]
        + [{"berkas": KUNCI_CONFIG, "sha256": _sidik_config(cfg), "waktu": _sekarang()}],
        columns=KOLOM_SIDIK,
    )
    tulis_csv(sidik, path_sidik)
    print(f"Populasi: {len(populasi)}; n Cochran: {n}")
    for tipe, jumlah in alokasi.items():
        print(f"{tipe}: {jumlah}")
    catat(cfg, "kunci_acuan", f"data acuan {len(acuan)}", len(populasi), len(acuan), BERKAS["data_acuan_ids"])


def _jalur_kamus(cfg: dict) -> Path:
    path = jalur(cfg, "sumber_preprocessing") / cfg["kamus_normalisasi"]
    if not path.exists():
        raise GalatPipeline(
            f"Kamus {path} belum ada. Unduh Colloquial Indonesian Lexicon (Salsabila dkk., 2018) dari GitHub resminya ke folder itu."
        )
    return path


def _pastikan_belum_dikunci(*paths: Path) -> None:
    if any(path.exists() for path in paths):
        raise GalatPipeline("Data acuan sudah dikunci dan tidak ditimpa. Pindahkan berkas lama ke arsip_<keterangan>_<tanggal>/ lalu jalankan lagi.")


def _sidik_config(cfg: dict) -> str:
    isi = json.dumps(
        {"pemisah_kalimat": cfg["pemisah_kalimat"], "kamus_normalisasi": cfg["kamus_normalisasi"]},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(isi.encode("utf-8")).hexdigest()


def _baris_sidik_berkas(cfg: dict, path: Path) -> dict:
    return {"berkas": path.relative_to(cfg["_root"]).as_posix(), "sha256": sidik_jari(path), "waktu": _sekarang()}


def _sekarang() -> str:
    return datetime.now().isoformat(timespec="seconds")
