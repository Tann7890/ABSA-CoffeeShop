"""Pembacaan hasil pilot untuk keputusan cek manual dan tipe merek yang dipakai tahap klasifikasi dan merek; tidak menulis berkas."""

import pandas as pd

from src.config import jalur
from src.storage import baca_csv

KOLOM_PILOT = ["place_id", "cek_manual", "merek", "tipe"]


def keputusan_pilot_per_place(kandidat_bersih_df: pd.DataFrame, kandidat_tambahan_df: pd.DataFrame) -> dict[str, str]:
    """Memetakan place_id ke keputusan cek manual pilot dalam huruf kecil dari kandidat bersih dan tambahan."""
    gabung = pd.concat(
        [kandidat_bersih_df[["place_id", "cek_manual"]], kandidat_tambahan_df[["place_id", "cek_manual"]]],
        ignore_index=True,
    )
    return dict(zip(gabung["place_id"], gabung["cek_manual"].str.lower()))


def ringkas_per_merek(place_ids: list[str], nilai_per_place: dict[str, str]) -> str:
    """Menggabungkan nilai pilot unik dari gerai-gerai satu merek menjadi teks yang dipisahkan ' | '."""
    nilai = {nilai_per_place.get(place_id, "") for place_id in place_ids} - {""}
    return " | ".join(sorted(nilai))


def tipe_pilot_per_place(pilot_merek_df: pd.DataFrame, pilot_tipe_df: pd.DataFrame) -> dict[str, str]:
    """Memetakan place_id ke tipe merek dari hasil pilot merek toko dan tipe merek."""
    gabung = pilot_merek_df[["place_id", "merek"]].merge(pilot_tipe_df[["merek", "tipe"]], on="merek")
    return dict(zip(gabung["place_id"], gabung["tipe"]))


def baca_pilot(cfg: dict, kunci: str) -> pd.DataFrame:
    """Membaca berkas hasil pilot bila ada, selainnya mengembalikan tabel kosong dengan kolom pilot."""
    path = jalur(cfg, kunci)
    if path.exists():
        return baca_csv(path)
    return pd.DataFrame(columns=KOLOM_PILOT)
