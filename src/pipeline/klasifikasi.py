"""Tahap klasifikasi: menetapkan tipe chain atau independen per merek dan keputusan coffee shop per gerai dari isian manual."""

import argparse
from datetime import datetime

import pandas as pd

from src.config import BERKAS, LABEL, jalur
from src.galat import GalatPipeline, daftar_contoh
from src.logbook import catat
from src.pipeline import pilot
from src.pipeline.analisis_isi import muat_calon_gerai
from src.parsing import bilangan_bulat, pecah_daftar
from src.storage import baca_csv, pastikan_isian, tulis_csv, wajib_ada

KOLOM_TIPE_ISIAN = [
    "merek",
    "n_gerai_malang",
    "usulan_tipe",
    "tipe_pilot",
    "tipe",
    "bukti_url",
    "tanggal_cek",
    "jangkauan",
    "catatan",
]
KOLOM_TIPE = [
    "merek",
    "n_gerai_malang",
    "tipe",
    "tipe_lokal",
    "bukti_url",
    "tanggal_cek",
    "jangkauan",
    "catatan",
]
KOLOM_CEK_COFFEE_SHOP = [
    "place_id",
    "nama",
    "review_count",
    "kategori_gmaps",
    "link",
    "keputusan_pilot",
    "coffee_shop",
    "alasan_tidak",
    "catatan",
]
KOLOM_COFFEE_SHOP_GERAI = ["place_id", "nama", "coffee_shop", "alasan_tidak", "keputusan", "catatan"]


def usulan_tipe(n_gerai: int) -> str:
    """Mengusulkan tipe chain untuk merek dengan minimal dua gerai di Kota Malang, selainnya independen."""
    return "chain" if n_gerai >= 2 else "independen"


def tipe_lokal(tipe: str, jangkauan: str) -> str:
    """Mengembalikan chain hanya bila merek chain dengan jangkauan di luar Malang Raya, selainnya independen."""
    return "chain" if tipe == "chain" and jangkauan != "malang_raya" else "independen"


def template_tipe(calon: list[str], n_gerai: dict[str, int], tipe_pilot: dict[str, str] | None = None) -> pd.DataFrame:
    """Menyusun template isian tipe merek untuk calon objek beserta jumlah gerai dan tipe pilot yang sudah ada."""
    hasil = pd.DataFrame({"merek": sorted(calon)})
    hasil["n_gerai_malang"] = hasil["merek"].map(lambda merek: n_gerai.get(merek, 0))
    hasil["usulan_tipe"] = hasil["n_gerai_malang"].map(usulan_tipe)
    hasil["tipe_pilot"] = hasil["merek"].map(lambda merek: (tipe_pilot or {}).get(merek, ""))
    return hasil.reindex(columns=KOLOM_TIPE_ISIAN, fill_value="")


def _masalah_isian_tipe(isi: dict) -> list[str]:
    awalan = f"{isi['merek']}: "
    masalah = []
    n = bilangan_bulat(isi["n_gerai_malang"])
    if n is None:
        masalah.append(f"{awalan}n_gerai_malang harus bilangan bulat")
    if isi["tipe"] not in LABEL["tipe"]:
        masalah.append(f"{awalan}tipe harus salah satu dari {LABEL['tipe']}")
    url = isi["bukti_url"]
    if url and not url.startswith(("http://", "https://")):
        masalah.append(f"{awalan}bukti_url harus berupa tautan http(s)")
    if n is not None:
        if isi["tipe"] == "independen" and n >= 2:
            masalah.append(f"{awalan}punya >= 2 gerai di Kota Malang; tipe harus chain")
        if isi["tipe"] == "chain" and n < 2 and not url:
            masalah.append(f"{awalan}chain dengan 1 gerai di Kota Malang wajib bukti_url (bukti cabang lain)")
    if isi["tipe"] == "independen" and isi["jangkauan"] != "malang_raya":
        masalah.append(f"{awalan}independen hanya punya satu gerai; jangkauan harus malang_raya")
    if not _tanggal_valid(isi["tanggal_cek"]):
        masalah.append(f"{awalan}tanggal_cek harus format YYYY-MM-DD")
    if isi["jangkauan"] not in LABEL["jangkauan"]:
        masalah.append(f"{awalan}jangkauan harus salah satu dari {LABEL['jangkauan']}")
    return masalah


def putuskan_tipe(isian_df: pd.DataFrame, calon: list[str]) -> pd.DataFrame:
    """Memvalidasi isian tipe merek terhadap daftar calon objek lalu mengembalikan tabel tipe merek final."""
    diisi = set(isian_df["merek"])
    seharusnya = set(calon)
    masalah = []
    if diisi - seharusnya:
        masalah.append(f"{len(diisi - seharusnya)} merek bukan calon objek: {daftar_contoh(sorted(diisi - seharusnya))}")
    if seharusnya - diisi:
        masalah.append(f"{len(seharusnya - diisi)} calon objek belum ada: {daftar_contoh(sorted(seharusnya - diisi))}")
    for isi in isian_df.to_dict("records"):
        masalah.extend(_masalah_isian_tipe(isi))
    if masalah:
        raise GalatPipeline(f"{BERKAS['tipe_isian']} belum valid:\n- " + "\n- ".join(masalah[:10]))
    hasil = isian_df.copy()
    hasil["n_gerai_malang"] = hasil["n_gerai_malang"].map(bilangan_bulat)
    hasil["tipe_lokal"] = [tipe_lokal(tipe, jangkauan) for tipe, jangkauan in zip(hasil["tipe"], hasil["jangkauan"])]
    return hasil[KOLOM_TIPE].reset_index(drop=True)


def template_cek_coffee_shop(gerai_df: pd.DataFrame, keputusan_pilot: dict[str, str]) -> pd.DataFrame:
    """Menyusun template cek coffee shop per gerai beserta keputusan pilot yang sudah ada."""
    lembar = gerai_df.assign(
        keputusan_pilot=gerai_df["place_id"].map(keputusan_pilot).fillna(""),
        coffee_shop="",
        alasan_tidak="",
        catatan="",
    )
    return lembar[KOLOM_CEK_COFFEE_SHOP].reset_index(drop=True)


def putuskan_coffee_shop(isian_df: pd.DataFrame, gerai_lolos: list[str]) -> pd.DataFrame:
    """Memvalidasi isian coffee shop per gerai lalu menentukan keputusan coffee_shop atau bukan."""
    diisi = set(isian_df["place_id"])
    seharusnya = set(gerai_lolos)
    masalah = []
    if diisi - seharusnya:
        masalah.append(f"{len(diisi - seharusnya)} gerai bukan gerai lolos saring kasar: {daftar_contoh(sorted(diisi - seharusnya))}")
    if seharusnya - diisi:
        masalah.append(f"{len(seharusnya - diisi)} gerai lolos belum ada: {daftar_contoh(sorted(seharusnya - diisi))}")
    daftar_alasan = LABEL["alasan_tidak_coffee_shop"]
    salah_ya_tidak, tanpa_alasan, alasan_asing, ya_beralasan = [], [], [], []
    for baris in isian_df.to_dict("records"):
        kode = pecah_daftar(baris["alasan_tidak"])
        if baris["coffee_shop"] not in LABEL["ya_tidak"]:
            salah_ya_tidak.append(baris["nama"])
        if baris["coffee_shop"] == "tidak" and not kode:
            tanpa_alasan.append(baris["nama"])
        if any(kode_alasan not in daftar_alasan for kode_alasan in kode):
            alasan_asing.append(baris["nama"])
        if baris["coffee_shop"] == "ya" and kode:
            ya_beralasan.append(baris["nama"])
    if salah_ya_tidak:
        masalah.append(f"{len(salah_ya_tidak)} gerai coffee_shop harus ya/tidak: {daftar_contoh(salah_ya_tidak)}")
    if tanpa_alasan:
        masalah.append(
            f"{len(tanpa_alasan)} gerai coffee_shop=tidak wajib alasan_tidak ({', '.join(daftar_alasan)}): {daftar_contoh(tanpa_alasan)}"
        )
    if alasan_asing:
        masalah.append(f"{len(alasan_asing)} gerai alasan_tidak tidak valid (pilihan: {', '.join(daftar_alasan)}): {daftar_contoh(alasan_asing)}")
    if ya_beralasan:
        masalah.append(f"{len(ya_beralasan)} gerai alasan_tidak hanya diisi bila coffee_shop=tidak: {daftar_contoh(ya_beralasan)}")
    if masalah:
        raise GalatPipeline("cek_coffee_shop.csv belum valid:\n- " + "\n- ".join(masalah[:10]))
    hasil = isian_df.copy()
    hasil["keputusan"] = ["coffee_shop" if baris["coffee_shop"] == "ya" else "bukan" for baris in isian_df.to_dict("records")]
    return hasil[KOLOM_COFFEE_SHOP_GERAI].reset_index(drop=True)


def merek_calon(merek_df: pd.DataFrame, calon_gerai: set[str]) -> list[str]:
    """Mengembalikan daftar merek unik yang memiliki gerai calon objek."""
    return sorted(set(merek_df.loc[merek_df["place_id"].isin(calon_gerai), "merek"]))


def jalankan_tipe(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca merek_toko.csv dan isian tipe_isian.xlsx, lalu menulis tipe_merek.csv."""
    path_merek = jalur(cfg, "merek_toko")
    path_tipe = jalur(cfg, "tipe_merek")
    calon_gerai = muat_calon_gerai(cfg)
    wajib_ada((path_merek, "merek_final"))
    if path_tipe.exists():
        raise GalatPipeline(f"{path_tipe} sudah ada dan tidak ditimpa. Pindahkan ke arsip_<keterangan>_<tanggal>/ lalu jalankan lagi.")
    merek_df = baca_csv(path_merek)
    calon = merek_calon(merek_df, calon_gerai)
    n_gerai = merek_df["merek"].value_counts().to_dict()
    tipe_pilot_per_gerai = pilot.tipe_pilot_per_place(pilot.baca_pilot(cfg, "pilot_merek_toko"), pilot.baca_pilot(cfg, "pilot_tipe_merek"))
    tipe_pilot = {
        merek: pilot.ringkas_per_merek(list(grup["place_id"]), tipe_pilot_per_gerai)
        for merek, grup in merek_df[merek_df["merek"].isin(calon)].groupby("merek")
    }
    isian = pastikan_isian(
        jalur(cfg, "tipe_isian"),
        template_tipe(calon, n_gerai, tipe_pilot),
        "Isi tipe (chain/independen), bukti_url (wajib untuk chain yang di Kota Malang hanya 1 gerai), "
        "tanggal_cek (YYYY-MM-DD), jangkauan (malang_raya/jawa_timur/nasional); "
        "usulan_tipe dari jumlah gerai di Kota Malang hanya petunjuk.",
        pilihan={"tipe": LABEL["tipe"], "jangkauan": LABEL["jangkauan"]},
    )
    hasil = putuskan_tipe(isian, calon)
    tulis_csv(hasil, path_tipe)
    n_chain = int((hasil["tipe"] == "chain").sum())
    n_independen = int((hasil["tipe"] == "independen").sum())
    n_chain_lokal = int(((hasil["tipe"] == "chain") & (hasil["jangkauan"] == "malang_raya")).sum())
    print(f"Chain {n_chain}, independen {n_independen}; chain lokal (hanya Malang Raya) {n_chain_lokal}.")
    catat(
        cfg,
        "tipe",
        f"chain {n_chain}, independen {n_independen}, chain lokal {n_chain_lokal}",
        len(calon),
        len(hasil),
        BERKAS["tipe_merek"],
    )


def jalankan_cek_coffee_shop(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca gerai_kasar.csv dan isian cek_coffee_shop.csv, lalu menulis coffee_shop_gerai.csv."""
    path_gerai = jalur(cfg, "gerai_kasar")
    wajib_ada((path_gerai, "saring_kasar"))
    path_hasil = jalur(cfg, "coffee_shop_gerai")
    if path_hasil.exists():
        raise GalatPipeline(f"{path_hasil} sudah ada dan tidak ditimpa. Pindahkan ke arsip_<keterangan>_<tanggal>/ lalu jalankan lagi.")
    gerai = baca_csv(path_gerai)
    keputusan_pilot = pilot.keputusan_pilot_per_place(
        pilot.baca_pilot(cfg, "pilot_kandidat_bersih"), pilot.baca_pilot(cfg, "pilot_kandidat_tambahan")
    )
    isian = pastikan_isian(
        jalur(cfg, "cek_coffee_shop"),
        template_cek_coffee_shop(gerai, keputusan_pilot),
        "Isi coffee_shop (ya/tidak); bila tidak, isi alasan_tidak: bukan_kafe_kopi, tidak_permanen, tanpa_tempat_duduk "
        "(pisah dengan |).",
    )
    hasil = putuskan_coffee_shop(isian, list(gerai["place_id"]))
    tulis_csv(hasil, path_hasil)
    hitung = hasil["keputusan"].value_counts()
    n_coffee_shop = int(hitung.get("coffee_shop", 0))
    n_bukan = int(hitung.get("bukan", 0))
    print(f"coffee shop: {n_coffee_shop}, bukan: {n_bukan}")
    for kode in LABEL["alasan_tidak_coffee_shop"]:
        print(f"alasan {kode}: {sum(kode in pecah_daftar(teks) for teks in hasil['alasan_tidak'])}")
    catat(
        cfg,
        "cek_coffee_shop",
        f"coffee_shop {n_coffee_shop}, bukan {n_bukan}",
        len(hasil),
        n_coffee_shop,
        BERKAS["coffee_shop_gerai"],
    )


def _tanggal_valid(teks: str) -> bool:
    try:
        datetime.strptime(teks, "%Y-%m-%d")
    except ValueError:
        return False
    return True
