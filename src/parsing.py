"""Lapisan murni parsing teks dan URL hasil scraping Google Maps: koordinat, rating, jumlah ulasan, status tempat, wilayah, dan umur ulasan."""

import re
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

POLA_PLACE_ID = re.compile(r"!1s(0x[0-9a-fA-F]+:0x[0-9a-fA-F]+)")
POLA_KOORDINAT = re.compile(r"!3d(-?\d+(?:\.\d+)?)!4d(-?\d+(?:\.\d+)?)")
POLA_ANGKA_ID = re.compile(r"(\d+(?:[.,]\d+)*)\s*(rb|ribu|k)?\b")
POLA_RATING = re.compile(r"(?<!\d)([0-5])[,.](\d)(?!\d)")
POLA_JUMLAH_KURUNG = re.compile(r"\(([^)]*)\)")
POLA_JUMLAH_ULASAN = re.compile(r"([\d.,]+\s*(?:rb|ribu|k)?)\s*ulasan")
PENANDA_LUAR_KOTA = ["kabupaten malang", "kab. malang", "kab malang", "kota batu"]
POLA_AWALAN_DIEDIT = re.compile(r"^(diedit|edited)\s*:?\s*")
POLA_AKHIRAN_DIEDIT = re.compile(r"\s*\((diedit|edited)\)$")
POLA_AKHIRAN_SUMBER = re.compile(r"\s+(di|on)\s+\S+$")
POLA_UMUR_ID = re.compile(r"(\d+ ?|se)(menit|jam|hari|minggu|bulan|tahun) lalu")
POLA_UMUR_EN = re.compile(r"(\d+|a|an|one) (minute|hour|day|week|month|year)s? ago")
POLA_BINTANG = re.compile(r"(?<!\d)([1-5])(?!\d)")
SATUAN_BULAN = {
    "menit": 0,
    "jam": 0,
    "hari": 0,
    "minggu": 0,
    "bulan": 1,
    "tahun": 12,
    "minute": 0,
    "hour": 0,
    "day": 0,
    "week": 0,
    "month": 1,
    "year": 12,
}


def ekstrak_place_id(url: str) -> str | None:
    """Mengambil place ID (format 0x...:0x...) dari URL, atau None jika tidak ada."""
    cocok = POLA_PLACE_ID.search(url)
    return cocok.group(1) if cocok else None


def ekstrak_koordinat(url: str) -> tuple[float, float] | None:
    """Mengambil pasangan lintang dan bujur dari segmen !3d...!4d pada URL, atau None jika tidak ada."""
    cocok = POLA_KOORDINAT.search(url)
    if not cocok:
        return None
    return float(cocok.group(1)), float(cocok.group(2))


def tambah_hl(url: str, bahasa: str) -> str:
    """Mengembalikan URL dengan parameter hl diganti menjadi bahasa yang diberikan."""
    skema, lokasi, jalur, kueri, fragmen = urlsplit(url)
    pasangan = [(kunci, nilai) for kunci, nilai in parse_qsl(kueri, keep_blank_values=True) if kunci != "hl"]
    pasangan.append(("hl", bahasa))
    return urlunsplit((skema, lokasi, jalur, urlencode(pasangan), fragmen))


def parse_angka_id(teks: str) -> int | None:
    """Mengubah angka format Indonesia, dengan sufiks rb, ribu, atau k bila ada, menjadi int; None jika tidak ada angka."""
    cocok = POLA_ANGKA_ID.search(teks.lower())
    if not cocok:
        return None
    angka, sufiks = cocok.group(1), cocok.group(2)
    if sufiks:
        return int(round(float(angka.replace(",", ".")) * 1000))
    return int(angka.replace(".", "").replace(",", ""))


def parse_rating_ulasan(teks: str) -> tuple[float | None, int | None]:
    """Mengambil rating dan jumlah ulasan dari teks; mengembalikan (None, 0) jika belum ada ulasan."""
    t = teks or ""
    if "belum ada ulasan" in t.lower() or "no reviews" in t.lower():
        return None, 0
    rating = None
    cocok_rating = POLA_RATING.search(t)
    if cocok_rating:
        rating = float(f"{cocok_rating.group(1)}.{cocok_rating.group(2)}")
    jumlah = None
    cocok_kurung = POLA_JUMLAH_KURUNG.search(t)
    if cocok_kurung:
        jumlah = parse_angka_id(cocok_kurung.group(1))
    else:
        cocok_ulasan = POLA_JUMLAH_ULASAN.search(t.lower())
        if cocok_ulasan:
            jumlah = parse_angka_id(cocok_ulasan.group(1))
    return rating, jumlah


def deteksi_status(teks_halaman: str) -> str:
    """Mengembalikan status tempat: tutup_permanen, tutup_sementara, atau buka."""
    t = teks_halaman.lower()
    if "tutup permanen" in t or "permanently closed" in t:
        return "tutup_permanen"
    if "tutup sementara" in t or "temporarily closed" in t:
        return "tutup_sementara"
    return "buka"


def tentukan_wilayah(alamat: str, daftar_kecamatan: list[str]) -> tuple[str, str]:
    """Mengembalikan (wilayah, keterangan): masuk bila nama kecamatan ditemukan, keluar bila penanda luar kota, selain itu cek_wilayah."""
    a = (alamat or "").lower()
    if not a.strip():
        return "cek_wilayah", "alamat kosong"
    if any(penanda in a for penanda in PENANDA_LUAR_KOTA):
        return "keluar", "di luar Kota Malang"
    for kecamatan in daftar_kecamatan:
        if re.search(r"\b" + re.escape(kecamatan.lower()) + r"\b", a):
            return "masuk", ""
    return "cek_wilayah", "alamat tanpa nama kecamatan"


def bilangan_bulat(teks: str) -> int | None:
    """Mengubah teks yang hanya berisi digit ASCII menjadi int; None jika tidak demikian."""
    return int(teks) if teks.isascii() and teks.isdigit() else None


def pecah_daftar(teks: str) -> list[str]:
    """Memecah teks menurut pemisah ';' atau '|' dan membuang bagian kosong."""
    return [bagian.strip() for bagian in re.split(r"[;|]", teks) if bagian.strip()]


def normalisasi_nama_merek(nama: str, kata_wilayah: list[str]) -> str:
    """Membersihkan nama merek dari aksen, tanda baca, keterangan cabang, dan nama wilayah."""
    s = unicodedata.normalize("NFKD", nama.lower())
    s = "".join(huruf for huruf in s if not unicodedata.combining(huruf))
    s = re.sub(r"\([^)]*\)?", " ", s)
    s = re.split(r"\s+[-–]\s*|\s*[|@,]", s)[0]
    s = re.sub(r"\bcab(ang)?\b.*$", "", s)
    s = re.sub(r"\b(jl|jln|jalan)\b.*$", "", s)
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = " ".join(s.split())
    cadangan = s
    for wilayah in kata_wilayah:
        pola = r"\s?".join(re.escape(huruf) for huruf in wilayah.lower().replace(" ", ""))
        s = re.sub(rf"\b{pola}\b", " ", s)
        s = " ".join(s.split())
    return s if s else cadangan


def umur_bulan(label: str) -> int | None:
    """Mengubah label umur ulasan (Indonesia atau Inggris) menjadi jumlah bulan; None jika tidak dikenali."""
    t = (label or "").lower().strip()
    t = POLA_AWALAN_DIEDIT.sub("", t)
    t = POLA_AKHIRAN_DIEDIT.sub("", t)
    t = POLA_AKHIRAN_SUMBER.sub("", t)
    t = " ".join(t.split())
    if t in ("baru saja", "just now"):
        return 0
    cocok = POLA_UMUR_ID.fullmatch(t)
    if cocok:
        angka = cocok.group(1).strip()
        jumlah = 1 if angka == "se" else int(angka)
        return jumlah * SATUAN_BULAN[cocok.group(2)]
    cocok = POLA_UMUR_EN.fullmatch(t)
    if cocok:
        angka = cocok.group(1)
        jumlah = 1 if angka in ("a", "an", "one") else int(angka)
        return jumlah * SATUAN_BULAN[cocok.group(2)]
    return None


def dalam_jendela(label: str) -> bool:
    """Mengembalikan True jika umur ulasan tidak lebih dari 11 bulan."""
    umur = umur_bulan(label)
    return umur is not None and umur <= 11


def label_diedit(label: str) -> bool:
    """Mengembalikan True jika label menandai ulasan sudah diedit."""
    t = label.lower()
    return "diedit" in t or "edited" in t


def parse_bintang(teks: str) -> int | None:
    """Mengambil angka bintang 1 sampai 5 yang pertama dari teks; None jika tidak ada."""
    cocok = POLA_BINTANG.search(teks or "")
    return int(cocok.group(1)) if cocok else None


def rapatkan_huruf(teks: str) -> str:
    """Mengubah teks ke huruf kecil dan menyusutkan huruf yang berulang berturut-turut menjadi satu."""
    return re.sub(r"([a-z])\1+", r"\1", (teks or "").lower())


def cocokkan_kata_kunci(teks: str, daftar: list[str]) -> list[str]:
    """Mengembalikan kata kunci dari daftar yang ditemukan utuh di teks, terurut tanpa duplikat."""
    t = " ".join(rapatkan_huruf(teks).split())
    kunci = {" ".join(rapatkan_huruf(k).split()) for k in daftar} - {""}
    if not kunci:
        return []
    alternatif = "|".join(re.escape(k) for k in sorted(kunci, key=len, reverse=True))
    return sorted(set(re.findall(r"\b(" + alternatif + r")\b", t)))
