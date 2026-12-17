"""Logbook penelitian: mencatat satu baris per perintah ke logbook.csv dan memeriksa apakah sebuah tahap sudah tercatat."""

import csv
from datetime import datetime
from pathlib import Path

from src.config import jalur
from src.storage import baca_csv

KOLOM_LOGBOOK = ["waktu", "tahap", "keputusan", "jumlah_sebelum", "jumlah_sesudah", "berkas"]


def catat(cfg: dict, tahap: str, keputusan: str, jumlah_sebelum, jumlah_sesudah, berkas: str) -> None:
    """Menambahkan satu baris logbook (waktu, tahap, keputusan, jumlah, berkas) dan membuat header bila berkas belum ada."""
    path = jalur(cfg, "logbook")
    path.parent.mkdir(parents=True, exist_ok=True)
    baris = [datetime.now().isoformat(timespec="seconds"), tahap, keputusan, jumlah_sebelum, jumlah_sesudah, berkas]
    if not path.exists():
        with open(path, "w", encoding="utf-8-sig", newline="") as berkas_csv:
            penulis = csv.writer(berkas_csv)
            penulis.writerow(KOLOM_LOGBOOK)
            penulis.writerow(baris)
    else:
        with open(path, "a", encoding="utf-8", newline="") as berkas_csv:
            csv.writer(berkas_csv).writerow(baris)


def tercatat(cfg: dict, tahap: str) -> bool:
    """Mengembalikan True jika logbook sudah memuat minimal satu baris untuk tahap tersebut."""
    path = jalur(cfg, "logbook")
    return path.exists() and (baca_csv(path)["tahap"] == tahap).any()
