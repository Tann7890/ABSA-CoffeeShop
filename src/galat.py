"""Tipe galat bersama pipeline: GalatPipeline (exit 1) dan DiblokirGoogle (exit 2)."""

class GalatPipeline(Exception):
    """Galat pipeline yang menghentikan perintah dengan exit code 1."""
    pass


class DiblokirGoogle(Exception):
    """Galat saat Google memblokir akses otomatis, yang berakhir dengan exit code 2."""
    pass


def daftar_contoh(daftar, maks: int = 10) -> str:
    """Mengembalikan hingga maks item pertama dari daftar sebagai teks dipisah koma."""
    return ", ".join(str(item) for item in list(daftar)[:maks])
