"""Lapisan murni statistik: kesepakatan anotator (Cohen dan Fleiss kappa), persen sepakat, ukuran sampel Cochran, dan alokasi Hamilton."""

import math
from collections.abc import Sequence

from statsmodels.stats.inter_rater import fleiss_kappa as _fleiss_kappa


def cohen_kappa(a: Sequence[str], b: Sequence[str], kategori: Sequence[str]) -> float:
    """Menghitung Cohen kappa dua anotator; NaN jika data kosong atau peluang sepakat kebetulan sama dengan 1."""
    if len(a) != len(b):
        raise ValueError("panjang a dan b harus sama")
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((sum(1 for x in a if x == k) / n) * (sum(1 for y in b if y == k) / n) for k in kategori)
    if pe == 1:
        return float("nan")
    return (po - pe) / (1 - pe)


def fleiss_kappa(label_per_anotator: list[Sequence[str]], kategori: Sequence[str]) -> float:
    """Menghitung Fleiss kappa dari label beberapa anotator; NaN jika tidak ada data."""
    if len({len(label) for label in label_per_anotator}) > 1:
        raise ValueError("panjang label tiap anotator harus sama")
    if not label_per_anotator or not label_per_anotator[0]:
        return float("nan")
    tabel = [
        [sum(1 for label in label_per_anotator if label[i] == k) for k in kategori]
        for i in range(len(label_per_anotator[0]))
    ]
    return float(_fleiss_kappa(tabel, method="fleiss"))


def persen_sepakat(a: Sequence[str], b: Sequence[str]) -> float:
    """Mengembalikan persentase kesepakatan dua anotator (0 sampai 100); NaN jika data kosong."""
    if len(a) == 0:
        return float("nan")
    return 100 * sum(1 for x, y in zip(a, b) if x == y) / len(a)


def sebaran(nilai: Sequence[str], kategori: Sequence[str]) -> str:
    """Mengembalikan jumlah tiap kategori dalam bentuk kategori=jumlah yang dipisah titik koma."""
    return ";".join(f"{k}={nilai.count(k)}" for k in kategori)


def ukuran_cochran(n_populasi: int, z: float = 1.96, p: float = 0.5, e: float = 0.05) -> int:
    """Menghitung ukuran sampel Cochran dengan koreksi populasi terbatas; default z 1.96, p 0.5, e 0.05."""
    if n_populasi <= 0:
        return 0
    n0 = z**2 * p * (1 - p) / e**2
    n = n0 / (1 + (n0 - 1) / n_populasi)
    return min(math.ceil(n), n_populasi)


def alokasi_hamilton(jumlah: dict[str, int], n: int) -> dict[str, int]:
    """Membagi n secara proporsional ke tiap kunci memakai metode largest remainder (Hamilton)."""
    total = sum(jumlah.values())
    if total == 0:
        return {kunci: 0 for kunci in jumlah}
    bagian = {kunci: n * nilai // total for kunci, nilai in jumlah.items()}
    sisa = n - sum(bagian.values())
    urutan_pecahan = sorted(jumlah, key=lambda kunci: (-(n * jumlah[kunci] % total), kunci))
    for kunci in urutan_pecahan[:sisa]:
        bagian[kunci] += 1
    return bagian
