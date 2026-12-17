"""Lapisan murni baca dan tulis berkas: CSV dan XLSX, penulisan atomik, sidik jari SHA-256, dan pemeriksaan prasyarat."""

import hashlib
import os
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from src.galat import GalatPipeline


def baca_csv(path: str | Path) -> pd.DataFrame:
    """Membaca CSV dengan pemisah ',' atau ';' yang ditebak, semua kolom sebagai teks, dan spasi di tepi dipotong."""
    with open(path, encoding="utf-8-sig") as berkas:
        baris = berkas.readline()
    sep = ";" if baris.count(";") > baris.count(",") else ","
    df = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return _potong_spasi(df)


def baca_xlsx(path: str | Path) -> pd.DataFrame:
    """Membaca sheet pertama XLSX sebagai teks, menghapus jam 00:00:00 pada tanggal, dan memotong spasi."""
    df = pd.read_excel(path, dtype=str, keep_default_na=False, engine="openpyxl")
    df = df.replace(r"^(\d{4}-\d{2}-\d{2}) 00:00:00$", r"\1", regex=True)
    return _potong_spasi(df)


def sidik_jari(path: str | Path) -> str:
    """Mengembalikan SHA-256 (heksadesimal) dari isi berkas."""
    sha = hashlib.sha256()
    with open(path, "rb") as berkas:
        for blok in iter(lambda: berkas.read(1024 * 1024), b""):
            sha.update(blok)
    return sha.hexdigest()


def baca_isian(path: str | Path) -> pd.DataFrame:
    """Membaca berkas isian: XLSX lewat baca_xlsx, selain itu lewat baca_csv."""
    if Path(path).suffix == ".xlsx":
        return baca_xlsx(path)
    return baca_csv(path)


def tulis_csv(df: pd.DataFrame, path: str | Path, boleh_timpa: bool = False) -> None:
    """Menulis DataFrame ke CSV utf-8-sig secara atomik melalui berkas .tmp."""
    path = Path(path)
    _pastikan_boleh_tulis(path, boleh_timpa)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def simpan_workbook(wb, path: str | Path, boleh_timpa: bool = False) -> None:
    """Menyimpan workbook openpyxl secara atomik melalui berkas .tmp."""
    path = Path(path)
    _pastikan_boleh_tulis(path, boleh_timpa)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    wb.save(tmp)
    os.replace(tmp, path)


def tulis_xlsx(
    df: pd.DataFrame,
    path: str | Path,
    pilihan: dict[str, list[str]] | None = None,
    boleh_timpa: bool = False,
    terbuka: list[str] | None = None,
) -> None:
    """Menulis DataFrame ke XLSX dengan header beku, filter, validasi daftar pilihan, dan proteksi lembar dengan kolom terbuka yang bisa diedit."""
    wb = Workbook()
    ws = wb.active
    ws.append(list(df.columns))
    for baris in df.astype(str).itertuples(index=False):
        ws.append([ILLEGAL_CHARACTERS_RE.sub("", nilai) for nilai in baris])
    for baris in ws.iter_rows(min_row=2):
        for sel in baris:
            if isinstance(sel.value, str) and sel.value.startswith("="):
                sel.data_type = "s"
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for indeks, kolom in enumerate(df.columns, start=1):
        panjang = [len(str(nilai)) for nilai in df[kolom].head(1000)]
        ws.column_dimensions[get_column_letter(indeks)].width = max(8, min(80, max(len(str(kolom)), *panjang) + 2))
    for kolom, nilai in (pilihan or {}).items():
        if df.empty:
            continue
        huruf = get_column_letter(list(df.columns).index(kolom) + 1)
        dv = DataValidation(type="list", formula1='"' + ",".join(nilai) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"{huruf}2:{huruf}{len(df) + 1}")
    if terbuka is not None:
        ws.protection.sheet = True
        ws.protection.autoFilter = False
        ws.protection.sort = False
        for kolom in terbuka:
            indeks = list(df.columns).index(kolom) + 1
            for baris in range(2, len(df) + 2):
                ws.cell(row=baris, column=indeks).protection = Protection(locked=False)
    simpan_workbook(wb, path, boleh_timpa)


def wajib_ada(*prasyarat: tuple[Path, str]) -> None:
    """Melempar GalatPipeline bila ada berkas prasyarat yang belum ada, disertai perintah yang harus dijalankan."""
    hilang = [(path, perintah) for path, perintah in prasyarat if not Path(path).exists()]
    if hilang:
        raise GalatPipeline(
            "Prasyarat belum ada:\n"
            + "\n".join(f"- {path} (jalankan: python main.py {perintah})" for path, perintah in hilang)
        )


def pastikan_isian(
    path: str | Path,
    template: pd.DataFrame,
    petunjuk: str,
    pilihan: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Mengembalikan isi berkas isian; bila berkas belum ada, membuatnya dari template lalu melempar GalatPipeline."""
    if not Path(path).exists():
        if Path(path).suffix == ".xlsx":
            tulis_xlsx(template, path, pilihan=pilihan)
        else:
            tulis_csv(template, path)
        raise GalatPipeline(f"Berkas isian dibuat: {path}. {petunjuk} Setelah diisi, jalankan perintah ini lagi.")
    return baca_isian(path)


def _pastikan_boleh_tulis(path: Path, boleh_timpa: bool) -> None:
    if path.exists() and not boleh_timpa:
        raise GalatPipeline(
            f"{path} sudah ada dan tidak ditimpa. Untuk mengulang, pindahkan ke arsip_<keterangan>_<tanggal>/ lalu jalankan lagi."
        )


def _potong_spasi(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.apply(lambda kolom: kolom.str.strip())
