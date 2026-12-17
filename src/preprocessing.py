"""Lapisan murni praproses teks ulasan: pemecahan kalimat, pembersihan, dan normalisasi slang sebelum masuk model."""

import re

from src.galat import GalatPipeline
from src.storage import baca_csv

POLA_URL = re.compile(r"http\S+|www\.\S+")
POLA_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
POLA_HURUF_BERULANG = re.compile(r"([a-z])\1{2,}", re.IGNORECASE)
POLA_TITIK_BATAS = r"(?<!\brp)(?:(?<!\d)\.|\.(?!\d))"


def muat_kamus(path) -> dict[str, str]:
    """Membaca kamus slang ke formal dari CSV menjadi dict huruf kecil; slang yang sama hanya diambil sekali."""
    df = baca_csv(path)
    if not {"slang", "formal"}.issubset(df.columns):
        raise GalatPipeline("kamus tidak punya kolom slang/formal")
    kamus: dict[str, str] = {}
    for slang, formal in zip(df["slang"], df["formal"]):
        kunci, nilai = slang.strip().lower(), formal.strip().lower()
        if kunci and nilai:
            kamus.setdefault(kunci, nilai)
    return kamus


def pecah_kalimat(teks: str, pemisah: list[str]) -> list[str]:
    """Memecah teks menjadi kalimat pada tanda titik, tanda seru atau tanya, baris baru, emoji, dan kata pemisah."""
    alternatif = [POLA_TITIK_BATAS, r"[!?]+", r"[\r\n]+", POLA_EMOJI.pattern]
    if pemisah:
        kata = "|".join(re.escape(kata_pemisah) for kata_pemisah in sorted(pemisah, key=len, reverse=True))
        alternatif.append(rf"(?=\b(?:{kata})\b)")
    pola = re.compile("|".join(alternatif), re.IGNORECASE)
    return [potongan.strip() for potongan in pola.split(teks) if potongan.strip()]


def bersihkan(kalimat: str) -> str:
    """Mengubah kalimat menjadi huruf kecil tanpa URL, emoji, dan karakter selain huruf a-z, angka, dan spasi."""
    teks = POLA_URL.sub(" ", kalimat.lower())
    teks = POLA_EMOJI.sub(" ", teks)
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)
    return " ".join(teks.split())


def rapatkan_berulang(teks: str) -> str:
    """Menyusutkan huruf yang berulang tiga kali atau lebih menjadi satu huruf."""
    return POLA_HURUF_BERULANG.sub(r"\1", teks)


def normalisasi(teks: str, kamus: dict[str, str]) -> str:
    """Menyusutkan huruf berulang lalu mengganti tiap token dengan padanan formal dari kamus."""
    return " ".join(kamus.get(token, token) for token in rapatkan_berulang(teks).split())


def siapkan_teks_model(kalimat: str, kamus: dict[str, str]) -> str:
    """Mengembalikan teks masukan model: hasil bersihkan lalu normalisasi."""
    return normalisasi(bersihkan(kalimat), kamus)
