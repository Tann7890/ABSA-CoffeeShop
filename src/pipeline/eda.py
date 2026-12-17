"""Tahap EDA: tabel ringkasan dan grafik ulasan layak dari gerai objek penelitian.
Perintah: eda."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import BERKAS, LABEL, jalur
from src.galat import GalatPipeline
from src.logbook import catat
from src.parsing import umur_bulan
from src.storage import baca_csv, tulis_csv, wajib_ada

KOLOM_ULASAN_OBJEK = ["review_id", "place_id", "merek", "tipe", "bahasa_akhir", "diterjemahkan", "rating", "umur_bulan", "n_kata"]
KOLOM_RINGKAS = [
    "kelompok",
    "n_merek",
    "n_gerai",
    "n_ulasan",
    "ulasan_per_merek_median",
    "ulasan_per_merek_min",
    "ulasan_per_merek_maks",
    "n_diterjemahkan",
    "persen_diterjemahkan",
    "kata_rerata",
    "kata_median",
    "kata_p95",
    "kata_p99",
    "kata_maks",
    "persen_maks_2_kata",
]


def susun_ulasan_objek(objek_df: pd.DataFrame, bahasa_df: pd.DataFrame, ulasan_df: pd.DataFrame) -> pd.DataFrame:
    """Menggabungkan ulasan layak dari gerai objek dengan merek, tipe, rating, umur, dan jumlah kata."""
    objek = objek_df.loc[objek_df["objek"].astype(str) == "True"].set_index("place_id")
    layak = bahasa_df.loc[(bahasa_df["layak"].astype(str) == "True") & bahasa_df["place_id"].isin(objek.index)]
    layak = layak.assign(merek=layak["place_id"].map(objek["merek"]), tipe=layak["place_id"].map(objek["tipe"]))
    rating = ulasan_df[["review_id", "rating", "label_waktu"]].drop_duplicates("review_id")
    df = layak.merge(rating, on="review_id", how="left")
    df[["rating", "label_waktu"]] = df[["rating", "label_waktu"]].fillna("")
    df = df.assign(
        n_kata=df["teks_analisis"].str.split().str.len().astype(int),
        umur_bulan=df["label_waktu"].map(umur_bulan).astype("Int64"),
    )
    return df[KOLOM_ULASAN_OBJEK].reset_index(drop=True)


def ulasan_per_merek(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung jumlah ulasan per merek dalam tiap tipe beserta persentasenya."""
    per = df.groupby(["tipe", "merek"]).size().rename("n_ulasan").reset_index()
    total = df.groupby("tipe").size()
    per["persen_dalam_tipe"] = (per["n_ulasan"] / per["tipe"].map(total) * 100).round(2)
    return per.sort_values(["tipe", "n_ulasan"], ascending=[True, False]).reset_index(drop=True)


def ringkas_tipe(df: pd.DataFrame) -> pd.DataFrame:
    """Menyusun ringkasan statistik per tipe dan untuk seluruh ulasan."""
    baris = []
    for kelompok in LABEL["tipe"] + ["semua"]:
        subset = df if kelompok == "semua" else df.loc[df["tipe"] == kelompok]
        if subset.empty:
            continue
        baris.append(_ringkas(kelompok, subset))
    return pd.DataFrame(baris, columns=KOLOM_RINGKAS)


def _ringkas(kelompok: str, subset: pd.DataFrame) -> dict:
    n = len(subset)
    per_merek = subset.groupby("merek").size()
    kata = subset["n_kata"]
    diterjemahkan = int((subset["diterjemahkan"].astype(str) == "True").sum())
    return {
        "kelompok": kelompok,
        "n_merek": int(subset["merek"].nunique()),
        "n_gerai": int(subset["place_id"].nunique()),
        "n_ulasan": n,
        "ulasan_per_merek_median": round(per_merek.median(), 2),
        "ulasan_per_merek_min": int(per_merek.min()),
        "ulasan_per_merek_maks": int(per_merek.max()),
        "n_diterjemahkan": diterjemahkan,
        "persen_diterjemahkan": round(diterjemahkan / n * 100, 2),
        "kata_rerata": round(kata.mean(), 2),
        "kata_median": round(kata.median(), 2),
        "kata_p95": round(kata.quantile(0.95), 2),
        "kata_p99": round(kata.quantile(0.99), 2),
        "kata_maks": int(kata.max()),
        "persen_maks_2_kata": round((kata <= 2).mean() * 100, 2),
    }


def sebaran_per_tipe(df: pd.DataFrame, kolom: str) -> pd.DataFrame:
    """Menghitung sebaran kolom tertentu per tipe dalam jumlah dan persen."""
    sebaran = df.groupby(["tipe", kolom], dropna=False).size().rename("n").reset_index()
    total = df.groupby("tipe").size()
    sebaran["persen"] = (sebaran["n"] / sebaran["tipe"].map(total) * 100).round(2)
    return sebaran.sort_values(["tipe", kolom]).reset_index(drop=True)[["tipe", kolom, "n", "persen"]]


def _simpan(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gambar_eda(df: pd.DataFrame, per_merek: pd.DataFrame, folder: Path) -> None:
    """Menyimpan empat grafik EDA (ulasan per merek, rating, umur, dan panjang kata) sebagai PNG ke folder."""
    folder.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(per_merek))))
    per_merek.pivot(index="merek", columns="tipe", values="n_ulasan").fillna(0).plot(kind="barh", stacked=True, ax=ax)
    ax.set_title("Jumlah ulasan layak per merek")
    ax.set_xlabel("Jumlah ulasan")
    ax.set_ylabel("Merek")
    _simpan(fig, folder / "ulasan_per_merek.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    sebaran_per_tipe(df, "rating").pivot(index="rating", columns="tipe", values="persen").fillna(0).plot(kind="bar", ax=ax)
    ax.set_title("Distribusi rating per tipe")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Persen dalam tipe (%)")
    _simpan(fig, folder / "rating_per_tipe.png")

    umur = sebaran_per_tipe(df, "umur_bulan").dropna(subset=["umur_bulan"]).astype({"umur_bulan": int})
    fig, ax = plt.subplots(figsize=(8, 5))
    umur.pivot(index="umur_bulan", columns="tipe", values="n").fillna(0).plot(ax=ax)
    ax.set_title("Jumlah ulasan per umur ulasan")
    ax.set_xlabel("Umur ulasan (bulan)")
    ax.set_ylabel("Jumlah ulasan")
    _simpan(fig, folder / "umur_per_tipe.png")

    batas = max(1, int(df["n_kata"].quantile(0.99)))
    fig, ax = plt.subplots(figsize=(8, 5))
    for tipe in LABEL["tipe"]:
        kata = df.loc[df["tipe"] == tipe, "n_kata"]
        if not kata.empty:
            kata.plot(kind="hist", ax=ax, alpha=0.5, density=True, bins=50, range=(0, batas), label=tipe)
    ax.set_title("Sebaran panjang ulasan (jumlah kata) per tipe")
    ax.set_xlabel("Jumlah kata")
    ax.set_ylabel("Kepadatan")
    ax.legend()
    _simpan(fig, folder / "panjang_kata_per_tipe.png")


def jalankan_eda(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah eda: membaca objek, bahasa ulasan, dan ulasan mentah, lalu menulis tabel CSV dan grafik PNG ke folder eda."""
    path_objek = jalur(cfg, "objek_penelitian")
    path_bahasa = jalur(cfg, "bahasa_ulasan")
    path_ulasan = jalur(cfg, "ulasan_mentah")
    wajib_ada((path_objek, "objek"), (path_bahasa, "impor_terjemahan"), (path_ulasan, "gabung"))
    df = susun_ulasan_objek(baca_csv(path_objek), baca_csv(path_bahasa), baca_csv(path_ulasan))
    if df.empty:
        raise GalatPipeline(
            "Tidak ada ulasan layak dari gerai objek; periksa 06_objek_final/objek_penelitian.csv (jalankan: python main.py objek)"
        )
    folder = jalur(cfg, "eda")
    per_merek = ulasan_per_merek(df)
    ringkas = ringkas_tipe(df)
    tulis_csv(per_merek, folder / "ulasan_per_merek.csv", boleh_timpa=True)
    tulis_csv(ringkas, folder / "ringkas_tipe.csv", boleh_timpa=True)
    tulis_csv(sebaran_per_tipe(df, "rating"), folder / "rating_per_tipe.csv", boleh_timpa=True)
    tulis_csv(sebaran_per_tipe(df, "umur_bulan"), folder / "umur_per_tipe.csv", boleh_timpa=True)
    tulis_csv(sebaran_per_tipe(df, "bahasa_akhir"), folder / "bahasa_per_tipe.csv", boleh_timpa=True)
    gambar_eda(df, per_merek, folder)
    print(ringkas.to_string(index=False))
    print(f"Tabel dan grafik EDA ditulis ke {folder}")
    catat(cfg, "eda", f"{len(df)} ulasan layak, {df['merek'].nunique()} merek objek", len(df), len(df), BERKAS["eda"])
