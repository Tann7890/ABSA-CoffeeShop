"""Tahap merek: menyaring wilayah dan jenis kopi, menyusun draf merek dan kelompoknya, lalu menerapkan keputusan merek final."""

import argparse
import difflib
import unicodedata
from itertools import combinations
from pathlib import Path

import pandas as pd

from src.config import BERKAS, JUMLAH_KELURAHAN, LABEL, jalur
from src.galat import GalatPipeline, daftar_contoh
from src.logbook import catat
from src.parsing import bilangan_bulat, normalisasi_nama_merek, pecah_daftar
from src.pipeline.analisis_isi import muat_calon_gerai
from src.storage import baca_csv, baca_isian, tulis_csv, tulis_xlsx, wajib_ada

KOLOM_DRAF = [
    "place_id",
    "nama",
    "alamat",
    "link",
    "review_count",
    "merek_draf",
    "n_gerai_draf",
    "mirip_dengan",
    "usulan_merek",
    "kelompok",
    "perlu_cek",
    "merek",
    "metode",
    "catatan",
]

KOLOM_LEMBAR_KELOMPOK = [
    "kelompok",
    "n_merek",
    "n_gerai",
    "total_ulasan",
    "n_calon",
    "anggota",
    "contoh_nama",
    "link_teratas",
    "mirip_kelompok_lain",
    "keputusan",
    "keluarkan",
    "gabung_hanya",
    "gabung_ke",
    "nama_merek",
    "catatan",
]

KOLOM_GERAI_KASAR = ["place_id", "nama", "alamat", "link", "review_count", "kategori_gmaps"]

KOLOM_MEREK_FINAL = ["place_id", "nama", "merek", "metode", "catatan", "kelompok", "merek_draf"]


KOLOM_JENIS_TAMBAHAN = ["jenis_otomatis", "alasan_jenis", "jenis_manual"]

KATA_KOTA = ["Kota Malang", "Malang", "Jawa Timur", "Jatim", "Indonesia"]
KATA_GENERIK = {
    "kopi",
    "coffee",
    "coffe",
    "cafe",
    "kafe",
    "kedai",
    "warung",
    "warkop",
    "toko",
    "shop",
    "pasar",
    "kantin",
    "resto",
    "restoran",
    "rumah",
    "makan",
    "angkringan",
    "the",
    "dan",
    "n",
    "malang",
    "kota",
}


def nama_generik(merek: str) -> bool:
    """Mengecek apakah nama merek hanya berisi kata generik sehingga tidak boleh digabung otomatis."""
    return set(merek.split()) <= KATA_GENERIK


def inti_kata(merek: str) -> tuple[str, ...]:
    """Mengembalikan kata inti sebuah nama merek tanpa kata generik."""
    return tuple(kata for kata in merek.split() if kata not in KATA_GENERIK)


def usulan_merek_dari(
    merek_inti: dict[str, tuple[str, ...]], n_gerai: dict[str, int], total_ulasan: dict[str, int]
) -> dict[str, str]:
    """Mengusulkan merek induk untuk setiap merek berdasarkan kesamaan awalan kata inti, jumlah gerai, dan jumlah ulasan."""
    kunci = {merek: (len(inti), -n_gerai[merek], -total_ulasan[merek], merek) for merek, inti in merek_inti.items()}
    per_inti: dict[tuple[str, ...], list[str]] = {}
    for merek, inti in merek_inti.items():
        per_inti.setdefault(inti, []).append(merek)
    usulan = {}
    for merek, inti in merek_inti.items():
        kandidat = [
            a
            for k in range(1, len(inti) + 1)
            for a in per_inti.get(inti[:k], [])
            if kunci[a] < kunci[merek]
        ]
        usulan[merek] = min(kandidat, key=kunci.__getitem__, default="")
    return usulan


def kelompok_dari(draf_df: pd.DataFrame) -> pd.Series:
    """Menentukan kelompok akhir setiap merek draf dengan menelusuri rantai usulan_merek sampai akarnya."""
    induk = dict(zip(draf_df["merek_draf"], draf_df["usulan_merek"]))

    def akar(merek: str) -> str:
        while induk.get(merek, ""):
            merek = induk[merek]
        return merek

    return draf_df["merek_draf"].map(akar)


def kata_wilayah_dari(cfg: dict) -> list[str]:
    """Mengembalikan daftar kata wilayah yang dibuang saat menormalkan nama merek."""
    return [kelurahan["nama"] for kelurahan in cfg["kelurahan"]] + list(JUMLAH_KELURAHAN) + KATA_KOTA


def kandidat_masuk(wilayah_df: pd.DataFrame) -> pd.DataFrame:
    """Mengembalikan gerai dengan status wilayah masuk, serta cek_wilayah yang diisi masuk secara manual."""
    masuk = wilayah_df["wilayah_status"] == "masuk"
    cek_dimasukkan = (wilayah_df["wilayah_status"] == "cek_wilayah") & (wilayah_df["wilayah_manual"] == "masuk")
    return wilayah_df[masuk | cek_dimasukkan].reset_index(drop=True)


def cek_wilayah_manual(wilayah_df: pd.DataFrame) -> list[str]:
    """Mengembalikan pesan masalah bila ada baris cek_wilayah yang belum diisi wilayah_manual."""
    belum = wilayah_df[
        (wilayah_df["wilayah_status"] == "cek_wilayah")
        & ~wilayah_df["wilayah_manual"].isin(LABEL["wilayah_manual"])
    ]
    if belum.empty:
        return []
    contoh = ", ".join(f"{baris.place_id} ({baris.nama})" for baris in belum.head(10).itertuples())
    return [f"{len(belum)} baris cek_wilayah belum diisi wilayah_manual (masuk/keluar): {contoh}"]


def _polos(teks: str) -> str:
    teks = unicodedata.normalize("NFKD", teks.lower())
    return "".join(huruf for huruf in teks if not unicodedata.combining(huruf))


def _alasan_jenis(cocok_kategori: bool, cocok_nama: bool) -> str:
    if cocok_kategori and cocok_nama:
        return "kategori dan nama"
    if cocok_kategori:
        return "kategori"
    if cocok_nama:
        return "nama"
    return "kategori dan nama bukan kopi"


def tentukan_jenis(masuk_df: pd.DataFrame, kata_kategori: list[str], kata_nama: list[str]) -> pd.DataFrame:
    """Menentukan jenis otomatis kopi atau bukan beserta alasannya dari kategori dan nama gerai."""
    kata_kategori = [_polos(kata) for kata in kata_kategori]
    kata_nama = [_polos(kata) for kata in kata_nama]
    cocok_kategori = [any(kata in _polos(kategori) for kata in kata_kategori) for kategori in masuk_df["kategori_gmaps"]]
    cocok_nama = [any(kata in _polos(nama) for kata in kata_nama) for nama in masuk_df["nama"]]
    jenis = masuk_df.copy()
    jenis["jenis_otomatis"] = ["kopi" if kategori or nama else "bukan" for kategori, nama in zip(cocok_kategori, cocok_nama)]
    jenis["alasan_jenis"] = [_alasan_jenis(kategori, nama) for kategori, nama in zip(cocok_kategori, cocok_nama)]
    jenis["jenis_manual"] = ""
    return jenis.reset_index(drop=True)


def jenis_akhir(jenis_df: pd.DataFrame) -> pd.Series:
    """Mengembalikan jenis final, yaitu jenis_manual bila diisi dan jenis_otomatis bila tidak."""
    return jenis_df["jenis_manual"].where(jenis_df["jenis_manual"] != "", jenis_df["jenis_otomatis"])


def cek_jenis_manual(jenis_df: pd.DataFrame) -> list[str]:
    """Mengembalikan pesan masalah bila ada jenis_manual di luar pilihan kopi atau bukan."""
    salah = jenis_df[(jenis_df["jenis_manual"] != "") & ~jenis_df["jenis_manual"].isin(LABEL["jenis"])]
    if salah.empty:
        return []
    return [f"{len(salah)} baris jenis_manual tidak valid (kopi/bukan): {daftar_contoh(salah['place_id'])}"]


def kandidat_kopi(jenis_df: pd.DataFrame) -> pd.DataFrame:
    """Mengembalikan gerai yang jenis finalnya kopi."""
    return jenis_df[jenis_akhir(jenis_df) == "kopi"].reset_index(drop=True)


def susun_draf_merek(masuk_df: pd.DataFrame, kata_wilayah: list[str], ambang_mirip: float, min_ulasan: int) -> pd.DataFrame:
    """Menyusun draf merek dari nama gerai kopi beserta kemiripan, usulan merek, kelompok, dan penanda perlu cek."""
    draf = masuk_df.copy()
    merek_awal = [normalisasi_nama_merek(nama, kata_wilayah) for nama in draf["nama"]]
    draf["generik"] = pd.Series([nama_generik(merek) for merek in merek_awal], index=draf.index, dtype=bool)
    draf["merek_draf"] = [
        f"{nama.lower().strip()} [{place_id}]" if generik else merek
        for nama, place_id, merek, generik in zip(draf["nama"], draf["place_id"], merek_awal, draf["generik"])
    ]
    jumlah = draf["merek_draf"].value_counts()
    total_ulasan = draf["review_count"].map(int).groupby(draf["merek_draf"]).sum().to_dict()
    bukan_generik = list(draf.loc[~draf["generik"], "merek_draf"].unique())
    inti = {merek: " ".join(inti_kata(merek)) for merek in bukan_generik}
    mirip: dict[str, set[str]] = {merek: set() for merek in jumlah.index}
    for a, b in combinations(bukan_generik, 2):
        pencocok = difflib.SequenceMatcher(None, inti[a], inti[b])
        if pencocok.real_quick_ratio() >= ambang_mirip and pencocok.quick_ratio() >= ambang_mirip and pencocok.ratio() >= ambang_mirip:
            mirip[a].add(b)
            mirip[b].add(a)
    usulan = usulan_merek_dari({merek: inti_kata(merek) for merek in bukan_generik}, jumlah.to_dict(), total_ulasan)
    draf["n_gerai_draf"] = draf["merek_draf"].map(jumlah)
    draf["mirip_dengan"] = draf["merek_draf"].map(lambda merek: ";".join(sorted(mirip[merek])))
    draf["usulan_merek"] = draf["merek_draf"].map(usulan).fillna("")
    draf["kelompok"] = kelompok_dari(draf)
    total_merek = draf["merek_draf"].map(total_ulasan)
    total_usulan = draf["usulan_merek"].map(total_ulasan).fillna(0)
    draf["perlu_cek"] = (
        (draf["n_gerai_draf"] >= 2)
        | (draf["mirip_dengan"] != "")
        | draf["generik"]
        | ((draf["usulan_merek"] != "") & (total_merek + total_usulan >= min_ulasan))
    )
    draf["merek"] = draf["merek_draf"]
    draf["metode"] = "otomatis"
    draf["catatan"] = ["nama generik: tidak digabung otomatis" if generik else "" for generik in draf["generik"]]
    return draf.sort_values(["merek_draf", "nama"]).reset_index(drop=True)[KOLOM_DRAF]


def _anggota_kelompok(jumlah_merek: pd.Series) -> str:
    urutan = sorted(jumlah_merek.items(), key=lambda item: (-item[1], item[0]))
    return " | ".join(f"{merek} ({n})" for merek, n in urutan)


def _kata_pertama_inti(kelompok: str) -> str:
    inti = inti_kata(kelompok)
    return inti[0] if inti and len(inti[0]) >= 3 else ""


def susun_lembar_kelompok(draf_df: pd.DataFrame, calon: set[str]) -> pd.DataFrame:
    """Menyusun lembar keputusan kelompok merek yang memuat kelompok dengan calon gerai dan lebih dari satu merek atau gerai."""
    kelompok_merek = dict(zip(draf_df["merek_draf"], draf_df["kelompok"]))
    peta_kata: dict[str, set[str]] = {}
    for kelompok in draf_df["kelompok"].unique():
        kunci = _kata_pertama_inti(kelompok)
        if kunci:
            peta_kata.setdefault(kunci, set()).add(kelompok)
    baris_lembar = []
    for kelompok, grup in draf_df.groupby("kelompok"):
        jumlah_merek = grup["merek_draf"].value_counts()
        n_merek = len(jumlah_merek)
        n_gerai = len(grup)
        total_ulasan = int(grup["review_count"].map(int).sum())
        n_calon = int(grup["place_id"].isin(calon).sum())
        mirip_kemiripan = {kelompok_merek[merek] for daftar in grup["mirip_dengan"] for merek in daftar.split(";") if merek}
        mirip_kata = peta_kata.get(_kata_pertama_inti(kelompok), set())
        mirip = sorted((mirip_kemiripan | mirip_kata) - {kelompok})
        if not n_calon or not (n_merek >= 2 or n_gerai >= 2 or mirip):
            continue
        urut = sorted(grup.itertuples(), key=lambda baris: (-int(baris.review_count), baris.nama))
        teratas = urut[0]
        baris_lembar.append(
            {
                "kelompok": kelompok,
                "n_merek": n_merek,
                "n_gerai": n_gerai,
                "total_ulasan": total_ulasan,
                "n_calon": n_calon,
                "anggota": _anggota_kelompok(jumlah_merek),
                "contoh_nama": " | ".join(f"{baris.nama} ({int(baris.review_count)})" for baris in urut),
                "link_teratas": teratas.link,
                "mirip_kelompok_lain": " | ".join(mirip),
                "keputusan": "",
                "keluarkan": "",
                "gabung_hanya": "",
                "gabung_ke": "",
                "nama_merek": "",
                "catatan": "",
            }
        )
    return (
        pd.DataFrame(baris_lembar, columns=KOLOM_LEMBAR_KELOMPOK)
        .sort_values(["total_ulasan", "kelompok"], ascending=[False, True])
        .reset_index(drop=True)
    )


def cek_lembar_sesuai(lembar_baru: pd.DataFrame, lembar_isian: pd.DataFrame) -> list[str]:
    """Mengembalikan pesan masalah bila kelompok di lembar keputusan tidak sama dengan hasil hitung ulang."""
    kelompok_baru = set(lembar_baru["kelompok"])
    kelompok_isian = set(lembar_isian["kelompok"])
    if kelompok_baru == kelompok_isian:
        return []
    selisih = sorted(kelompok_baru ^ kelompok_isian)
    return [
        f"Kelompok di {BERKAS['merek_kelompok']} tidak sama dengan hasil hitung ulang dari kandidat_jenis.csv "
        "(kandidat_jenis, rekap_gerai, atau config berubah sejak merek_draf). "
        f"Selisih: {daftar_contoh(selisih)}. "
        f"Pindahkan {Path(BERKAS['merek_kelompok']).name} ke arsip, jalankan merek_draf lagi, dan isi ulang."
    ]


def _masalah_kelompok(draf_df: pd.DataFrame, lembar_df: pd.DataFrame) -> list[str]:
    masalah = []
    kelompok_draf = set(draf_df["kelompok"])
    anggota = {kelompok: set(grup["merek_draf"]) for kelompok, grup in draf_df.groupby("kelompok")}
    keputusan = dict(zip(lembar_df["kelompok"], lembar_df["keputusan"]))
    tidak_ada = lembar_df.loc[~lembar_df["kelompok"].isin(kelompok_draf), "kelompok"]
    if len(tidak_ada):
        masalah.append(f"{len(tidak_ada)} kelompok tidak ada di merek_draf: {daftar_contoh(tidak_ada)}")
    belum = lembar_df.loc[~lembar_df["keputusan"].isin(LABEL["keputusan_kelompok"]), "kelompok"]
    if len(belum):
        masalah.append(f"{len(belum)} kelompok belum diisi keputusan (gabung/pisah/pisah_semua): {daftar_contoh(belum)}")
    for baris in lembar_df.itertuples():
        dikeluarkan = pecah_daftar(baris.keluarkan)
        dihanya = pecah_daftar(baris.gabung_hanya)
        target = baris.gabung_ke.strip()
        if baris.keputusan != "gabung" and (dikeluarkan or dihanya or target):
            masalah.append(f"kelompok {baris.kelompok}: keluarkan, gabung_hanya, dan gabung_ke hanya boleh diisi bila keputusan=gabung")
        if dikeluarkan and dihanya:
            masalah.append(f"kelompok {baris.kelompok}: keluarkan dan gabung_hanya tidak boleh diisi bersamaan")
        salah = [merek for merek in dikeluarkan + dihanya if merek not in anggota.get(baris.kelompok, set())]
        if salah:
            masalah.append(f"kelompok {baris.kelompok}: keluarkan/gabung_hanya berisi merek yang bukan anggota kelompok: {'; '.join(salah)}")
        if target and (target == baris.kelompok or keputusan.get(target) != "gabung"):
            masalah.append(f"kelompok {baris.kelompok}: gabung_ke harus kelompok lain dengan keputusan gabung: {target}")
    return masalah


def _merek_dari_keputusan(baris, info, nama_final: dict[str, str]) -> str:
    if info.keputusan == "pisah":
        return baris.merek_draf
    if info.keputusan == "pisah_semua":
        return f"{baris.merek_draf} [{baris.place_id}]"
    hanya = pecah_daftar(info.gabung_hanya)
    if baris.merek_draf in pecah_daftar(info.keluarkan) or (hanya and baris.merek_draf not in hanya):
        return baris.merek_draf
    return nama_final[info.gabung_ke.strip() or info.kelompok]


def terapkan_kelompok(draf_df: pd.DataFrame, lembar_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Menerapkan keputusan kelompok dari lembar isian ke setiap gerai dan mengembalikan tabel merek final beserta daftar masalahnya."""
    masalah = _masalah_kelompok(draf_df, lembar_df)
    if masalah:
        return pd.DataFrame(columns=KOLOM_MEREK_FINAL), masalah
    info = {baris.kelompok: baris for baris in lembar_df.itertuples()}
    nama_final = {kelompok: baris.nama_merek or kelompok for kelompok, baris in info.items()}
    hasil = []
    for baris in draf_df.itertuples():
        if baris.kelompok in info:
            merek = _merek_dari_keputusan(baris, info[baris.kelompok], nama_final)
            catatan = info[baris.kelompok].catatan
            metode = "manual"
        else:
            merek, catatan, metode = baris.merek_draf, baris.catatan, "otomatis"
        hasil.append([baris.place_id, baris.nama, merek, metode, catatan, baris.kelompok, baris.merek_draf])
    return pd.DataFrame(hasil, columns=KOLOM_MEREK_FINAL), []


def gerai_lolos_kasar(kopi_df: pd.DataFrame, min_ulasan: int) -> pd.DataFrame:
    """Menyaring gerai kopi dengan review_count minimal lalu mengurutkannya menurut nama dan place_id."""
    lolos = kopi_df.loc[kopi_df["review_count"].astype(int) >= min_ulasan, KOLOM_GERAI_KASAR]
    return lolos.sort_values(["nama", "place_id"], key=lambda kolom: kolom.str.lower()).reset_index(drop=True)


def _muat_kandidat_kopi(path_jenis) -> pd.DataFrame:
    jenis = baca_csv(path_jenis)
    masalah = cek_jenis_manual(jenis)
    if masalah:
        raise GalatPipeline(f"Perbaiki kolom jenis_manual di {path_jenis}:\n- " + "\n- ".join(masalah))
    return kandidat_kopi(jenis)


def jalankan_saring_jenis(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kandidat_wilayah.csv dan menulis kandidat_jenis.csv berisi jenis kopi atau bukan per gerai."""
    path_wilayah = jalur(cfg, "kandidat_wilayah")
    wajib_ada((path_wilayah, "saring_wilayah"))
    wilayah = baca_csv(path_wilayah)
    masalah = cek_wilayah_manual(wilayah)
    if masalah:
        raise GalatPipeline(f"Isi kolom wilayah_manual di {path_wilayah}:\n- " + "\n- ".join(masalah))
    masuk = kandidat_masuk(wilayah)
    kata = cfg["kata_jenis_kopi"]
    jenis = tentukan_jenis(masuk, kata["kategori"], kata["nama"])
    path_jenis = jalur(cfg, "kandidat_jenis")
    tulis_csv(jenis, path_jenis)
    hitung = jenis["jenis_otomatis"].value_counts()
    n_kopi = int(hitung.get("kopi", 0))
    n_bukan = int(hitung.get("bukan", 0))
    print(f"kopi: {n_kopi}, bukan: {n_bukan}")
    for alasan, jumlah in jenis["alasan_jenis"].value_counts().items():
        print(f"alasan {alasan}: {jumlah}")
    bukan_ulasan_banyak = int(
        ((jenis["jenis_otomatis"] == "bukan") & (pd.to_numeric(jenis["review_count"], errors="coerce") >= cfg["min_ulasan_id"])).sum()
    )
    print(f"{bukan_ulasan_banyak} baris bukan dengan review_count >= {cfg['min_ulasan_id']}.")
    print(
        "Koreksi bila perlu lewat jenis_manual (kopi/bukan); kosongkan bila setuju."
    )
    catat(cfg, "saring_jenis", f"kopi {n_kopi}, bukan {n_bukan}", len(masuk), n_kopi, BERKAS["kandidat_jenis"])


def _hitung_draf(cfg: dict) -> pd.DataFrame:
    path_jenis = jalur(cfg, "kandidat_jenis")
    wajib_ada((path_jenis, "saring_jenis"))
    return susun_draf_merek(_muat_kandidat_kopi(path_jenis), kata_wilayah_dari(cfg), cfg["ambang_kemiripan_nama"], cfg["min_ulasan_id"])


def jalankan_merek_draf(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kandidat_jenis.csv dan calon gerai, lalu menulis merek_kelompok.xlsx sebagai lembar keputusan kelompok."""
    calon = muat_calon_gerai(cfg)
    draf = _hitung_draf(cfg)
    lembar = susun_lembar_kelompok(draf, calon)
    path_kelompok = jalur(cfg, "merek_kelompok")
    if path_kelompok.exists() and (baca_isian(path_kelompok)["keputusan"] != "").any():
        raise GalatPipeline(f"{path_kelompok.name} sudah berisi keputusan; pindahkan ke arsip dulu bila ingin membuat draf ulang.")
    boleh_timpa = not jalur(cfg, "merek_toko").exists()
    tulis_xlsx(lembar, path_kelompok, pilihan={"keputusan": LABEL["keputusan_kelompok"]}, boleh_timpa=boleh_timpa)
    n_merek = draf["merek_draf"].nunique()
    print(f"{n_merek} merek draf.")
    print(f"{len(calon)} calon gerai; {len(lembar)} kelompok berisi calon gerai perlu diputuskan di {path_kelompok}")
    print(f"Isi kolom keputusan di {path_kelompok.name} (gabung/pisah/pisah_semua; opsional keluarkan atau gabung_hanya), lalu jalankan merek_final.")
    catat(cfg, "merek_draf", f"{n_merek} merek draf, {len(lembar)} kelompok perlu cek", len(draf), n_merek, BERKAS["merek_kelompok"])


def jalankan_merek_final(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca merek_kelompok.xlsx yang sudah diisi, lalu menulis merek_toko.csv sebagai daftar merek final."""
    path_kelompok = jalur(cfg, "merek_kelompok")
    wajib_ada((path_kelompok, "merek_draf"))
    calon = muat_calon_gerai(cfg)
    draf = _hitung_draf(cfg)
    lembar = baca_isian(path_kelompok)
    hilang = [kolom for kolom in KOLOM_LEMBAR_KELOMPOK if kolom not in lembar.columns]
    if hilang:
        raise GalatPipeline(
            f"{path_kelompok.name} tidak punya kolom: {', '.join(hilang)}. "
            "Jalankan merek_draf lagi untuk membuat lembar format terbaru, lalu isi ulang."
        )
    merek, masalah_kelompok = terapkan_kelompok(draf, lembar)
    masalah = cek_lembar_sesuai(susun_lembar_kelompok(draf, calon), lembar) + masalah_kelompok
    if masalah:
        raise GalatPipeline(f"{path_kelompok.name} belum valid:\n- " + "\n- ".join(masalah))
    tulis_csv(merek, jalur(cfg, "merek_toko"), boleh_timpa=True)
    n_merek = merek["merek"].nunique()
    n_manual = int((merek["metode"] == "manual").sum())
    print(f"{n_merek} merek final, {n_manual} baris metode manual.")
    catat(cfg, "merek_final", f"{n_merek} merek final", len(draf), n_merek, BERKAS["merek_toko"])


def jalankan_saring_kasar(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kandidat_jenis.csv dan menulis gerai_kasar.csv berisi gerai kopi yang lolos ambang ulasan."""
    path_jenis = jalur(cfg, "kandidat_jenis")
    wajib_ada((path_jenis, "saring_jenis"))
    kopi = _muat_kandidat_kopi(path_jenis)
    tidak_bulat = kopi.loc[kopi["review_count"].map(bilangan_bulat).isna(), "place_id"]
    if len(tidak_bulat):
        raise GalatPipeline(
            f"{len(tidak_bulat)} review_count bukan bilangan bulat >= 0, isi manual di {path_jenis}: {daftar_contoh(tidak_bulat)}"
        )
    min_ulasan = cfg["min_ulasan_id"]
    lolos = gerai_lolos_kasar(kopi, min_ulasan)
    tulis_csv(lolos, jalur(cfg, "gerai_kasar"))
    print(f"{len(lolos)} dari {len(kopi)} gerai kopi lolos saring kasar (review_count >= {min_ulasan}).")
    catat(cfg, "saring_kasar", f"review_count gerai >= {min_ulasan}", len(kopi), len(lolos), BERKAS["gerai_kasar"])
