"""Tahap anotasi: lembar anotasi acuan, kappa antar-anotator, label akhir, kecocokan dengan peneliti, sampel dan data latih.
Perintah: lembar_anotasi, kappa_acuan, setujui_kappa, lembar_peneliti, label_akhir, kecocokan_peneliti, sampel_latih, sampel_latih_terarah, sampel_latih_tambahan, bagi_latih, bagi_latih_sentimen."""

import argparse
import itertools
import math
from collections import Counter
from pathlib import Path

import pandas as pd

from src.config import BERKAS, LABEL, jalur, jalur_putaran
from src.galat import GalatPipeline, daftar_contoh
from src.logbook import catat, tercatat
from src.parsing import cocokkan_kata_kunci
from src.pipeline.persiapan import periksa_kunci
from src.statistik import alokasi_hamilton, cohen_kappa, fleiss_kappa, persen_sepakat, sebaran
from src.storage import baca_csv, baca_isian, pastikan_isian, tulis_csv, tulis_xlsx, wajib_ada

DIMENSI = ["aspek", "sentimen"]
KOLOM_KAPPA_ACUAN = ["putaran", "dimensi", "ukuran", "pasangan", "nilai", "n"]
KOLOM_FINAL_ACUAN = ["id_kalimat", "kalimat", "teks_model", "tipe", "aspek", "sumber_aspek", "sentimen", "sumber_sentimen"]
KOLOM_KECOCOKAN = ["dimensi", "kelas", "n", "n_sama", "persen"]


def daftar_anotator(cfg: dict) -> list[str]:
    """Mengembalikan nama anotator (anotator_1 dan seterusnya) sesuai jumlah_anotator pada konfigurasi."""
    return [f"anotator_{i}" for i in range(1, cfg["jumlah_anotator"] + 1)]


def ringkas_kesepakatan(label: dict[str, list[str]], kategori) -> list[dict]:
    """Menghitung kappa Fleiss, kappa Cohen, dan persen sepakat per pasangan anotator untuk satu dimensi."""
    anotator = list(label)
    semua = [label[nama] for nama in anotator]
    n = len(semua[0]) if semua else 0
    baris = [{"ukuran": "fleiss", "pasangan": "semua", "nilai": fleiss_kappa(semua, kategori), "n": n}]
    for i, j in itertools.combinations(range(len(anotator)), 2):
        pasangan = f"{i + 1}-{j + 1}"
        baris.append({"ukuran": "cohen", "pasangan": pasangan, "nilai": cohen_kappa(semua[i], semua[j], kategori), "n": n})
        baris.append({"ukuran": "persen_sepakat", "pasangan": pasangan, "nilai": persen_sepakat(semua[i], semua[j]), "n": n})
    sepakat = sum(1 for nilai in zip(*semua) if len(set(nilai)) == 1)
    baris.append({"ukuran": "sepakat_semua", "pasangan": "semua", "nilai": 100 * sepakat / n if n else math.nan, "n": n})
    return baris


def label_mayoritas(label_per_item: list[str]) -> str | None:
    """Mengembalikan label yang dipilih minimal dua anotator, atau None bila tidak ada mayoritas."""
    for label, jumlah in Counter(label_per_item).most_common(1):
        if jumlah >= 2:
            return label
    return None


def ambil_proporsional(df: pd.DataFrame, kolom: str, n: int, seed: int) -> pd.DataFrame:
    """Mengambil sampel acak yang sebanding dengan proporsi tiap nilai kolom memakai alokasi Hamilton."""
    alokasi = alokasi_hamilton(df[kolom].value_counts().to_dict(), n)
    bagian = [df.loc[df[kolom] == nilai].sample(n=jumlah, random_state=seed) for nilai, jumlah in alokasi.items()]
    return pd.concat(bagian) if bagian else df.iloc[:0]


def baca_lembar(path: Path, kolom_label: list[str], hanya: set[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Membaca lembar isian dan mengembalikan datanya beserta daftar masalah label kosong atau tidak valid."""
    df = baca_isian(path)
    if hanya is not None:
        df = df.loc[df["id_kalimat"].isin(hanya)]
    masalah = []
    for kolom in kolom_label:
        if kolom not in df.columns:
            masalah.append(f"{Path(path).name}: kolom {kolom} hilang")
            continue
        tidak_valid = df.loc[~df[kolom].isin(LABEL[kolom]), "id_kalimat"]
        if not tidak_valid.empty:
            masalah.append(
                f"{Path(path).name}: {len(tidak_valid)} baris {kolom} kosong atau tidak valid {LABEL[kolom]}, "
                f"contoh id {daftar_contoh(tidak_valid)}"
            )
    return df, masalah


def _lembar(cfg: dict, awalan: str, anotator: str) -> Path:
    return jalur(cfg, "lembar_anotasi") / f"{awalan}_{anotator}.xlsx"


def _id_berkas(cfg: dict, kunci: str, perintah: str) -> list[str]:
    path = jalur(cfg, kunci)
    wajib_ada((path, perintah))
    return baca_csv(path)["id_kalimat"].tolist()


def _muat_kalimat(cfg: dict) -> pd.DataFrame:
    path = jalur(cfg, "kalimat_bersih")
    wajib_ada((path, "preprocessing"))
    return baca_csv(path)


def _pastikan_belum_ada(*paths: Path) -> None:
    ada = [str(path) for path in paths if path.exists()]
    if ada:
        raise GalatPipeline(f"{', '.join(ada)} sudah ada dan tidak ditimpa. Pindahkan ke arsip_<keterangan>_<tanggal>/ lalu jalankan lagi.")


def _pastikan_tanpa_masalah(masalah: list[str], judul: str) -> None:
    if masalah:
        raise GalatPipeline(f"{judul}:\n- " + "\n- ".join(masalah[:10]))


def _pilihan(kolom_label: list[str]) -> dict[str, list[str]]:
    return {kolom: LABEL[kolom] for kolom in kolom_label}


def _susun_lembar(items: pd.DataFrame, kolom_label: list[str], seed: int) -> pd.DataFrame:
    lembar = items[["id_kalimat", "kalimat"]].sample(frac=1, random_state=seed).reset_index(drop=True)
    lembar.insert(0, "no", range(1, len(lembar) + 1))
    for kolom in [*kolom_label, "catatan"]:
        lembar[kolom] = ""
    return lembar[["no", "id_kalimat", "kalimat", *kolom_label, "catatan"]]


def _tulis_lembar(lembar: pd.DataFrame, path: Path, kolom_label: list[str]) -> None:
    tulis_xlsx(lembar, path, pilihan=_pilihan(kolom_label), terbuka=[*kolom_label, "catatan"])


def label_anotator(cfg: dict, putaran: int) -> pd.DataFrame:
    """Menggabungkan label tiap anotator per kalimat acuan, memakai revisi putaran ulang bila tersedia."""
    acuan_ids = set(_id_berkas(cfg, "data_acuan_ids", "kunci_acuan"))
    masalah = []
    gabung = None
    for anotator in daftar_anotator(cfg):
        path = _lembar(cfg, "acuan", anotator)
        wajib_ada((path, "lembar_anotasi"))
        df, m = baca_lembar(path, DIMENSI, hanya=acuan_ids)
        masalah += m
        hilang = sorted(acuan_ids - set(df["id_kalimat"]))
        if hilang:
            masalah.append(f"{path.name}: {len(hilang)} id data acuan tidak ada, contoh id {daftar_contoh(hilang)}")
        label = df.set_index("id_kalimat")[DIMENSI]
        ulang = _lembar(cfg, "ulang_p2", anotator)
        if putaran >= 2 and ulang.exists():
            ulang_df, m = baca_lembar(ulang, DIMENSI)
            masalah += m
            label.update(ulang_df.set_index("id_kalimat")[DIMENSI])
        label.columns = [f"{kolom}_{anotator}" for kolom in DIMENSI]
        gabung = label if gabung is None else gabung.join(label)
    _pastikan_tanpa_masalah(masalah, "Lembar anotasi belum valid")
    return gabung.reset_index()


def _tidak_sepakat(label: pd.DataFrame, anotator: list[str]) -> pd.Series:
    tidak = pd.Series(False, index=label.index)
    for dimensi in DIMENSI:
        tidak |= label[[f"{dimensi}_{nama}" for nama in anotator]].nunique(axis=1) > 1
    return tidak


def _siapkan_putaran_ulang(cfg: dict, label: pd.DataFrame, anotator: list[str]) -> pd.DataFrame:
    kolom_label = [f"{dimensi}_{nama}" for dimensi in DIMENSI for nama in anotator]
    kalimat = _muat_kalimat(cfg)
    tidak = label.loc[_tidak_sepakat(label, anotator)]
    tidak = tidak.merge(kalimat[["id_kalimat", "kalimat"]], on="id_kalimat")[["id_kalimat", "kalimat", *kolom_label]]
    lembar_ulang = [_lembar(cfg, "ulang_p2", nama) for nama in anotator]
    if all(path.exists() for path in lembar_ulang):
        return tidak
    _pastikan_belum_ada(*lembar_ulang)
    for nomor, nama in enumerate(anotator, start=1):
        _tulis_lembar(_susun_lembar(tidak, DIMENSI, cfg["seed"] + nomor), _lembar(cfg, "ulang_p2", nama), DIMENSI)
    return tidak


def _pastikan_ulang_lengkap(cfg: dict, path_tidak: Path, anotator: list[str]) -> None:
    wajib_ada((path_tidak, "kappa_acuan"))
    tidak_ids = set(baca_csv(path_tidak)["id_kalimat"])
    masalah = []
    for nama in anotator:
        path = _lembar(cfg, "ulang_p2", nama)
        wajib_ada((path, "kappa_acuan"))
        df, m = baca_lembar(path, DIMENSI)
        masalah += m
        if set(df["id_kalimat"]) != tidak_ids:
            masalah.append(f"{path.name}: id tidak sama dengan tidak_sepakat_acuan.csv")
    _pastikan_tanpa_masalah(masalah, "Lembar ulang_p2 belum lengkap")


def _putaran_terakhir(cfg: dict) -> int:
    path = jalur(cfg, "kappa_acuan")
    if not path.exists():
        return 1
    return int(pd.to_numeric(baca_csv(path)["putaran"]).max())


def _fleiss_lolos(cfg: dict) -> bool:
    path = jalur(cfg, "kappa_acuan")
    if not path.exists():
        return False
    kappa = baca_csv(path)
    if kappa.empty:
        return False
    putaran = pd.to_numeric(kappa["putaran"])
    terpilih = kappa.loc[(putaran == putaran.max()) & (kappa["ukuran"] == "fleiss")]
    return all(float(terpilih.loc[terpilih["dimensi"] == dimensi, "nilai"].iloc[0]) >= cfg["ambang_kappa"] for dimensi in DIMENSI)


def gerbang_lolos(cfg: dict) -> bool:
    """Mengembalikan True bila kappa Fleiss memenuhi ambang atau keputusan pembimbing sudah dicatat."""
    return _fleiss_lolos(cfg) or (_putaran_terakhir(cfg) == 2 and tercatat(cfg, "setujui_kappa"))


def jalankan_lembar_anotasi(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah lembar_anotasi: membaca data acuan dan contoh panduan, lalu menulis lembar anotasi acuan xlsx per anotator."""
    periksa_kunci(cfg)
    acuan = _id_berkas(cfg, "data_acuan_ids", "kunci_acuan")
    contoh = pastikan_isian(
        jalur(cfg, "contoh_panduan_ids"),
        pd.DataFrame(columns=["id_kalimat", "kelas", "catatan"]),
        "Isi id_kalimat contoh di panduan anotasi (boleh kosong bila tidak memakai contoh dari data).",
    )
    bentrok = sorted(set(contoh["id_kalimat"]) & set(acuan))
    if bentrok:
        raise GalatPipeline(f"Contoh panduan memakai id yang juga ada di data acuan: {daftar_contoh(bentrok)}")
    kalimat = _muat_kalimat(cfg)
    items = kalimat.loc[kalimat["id_kalimat"].isin(set(acuan))]
    anotator = daftar_anotator(cfg)
    paths = [_lembar(cfg, "acuan", nama) for nama in anotator]
    _pastikan_belum_ada(*paths)
    for nomor, (nama, path) in enumerate(zip(anotator, paths), start=1):
        _tulis_lembar(_susun_lembar(items, DIMENSI, cfg["seed"] + nomor), path, DIMENSI)
        print(f"{nama}: {path}")
    catat(cfg, "lembar_anotasi", f"{len(anotator)} lembar anotasi", len(items), len(items), BERKAS["lembar_anotasi"])


def jalankan_kappa_acuan(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah kappa_acuan: menghitung kappa per putaran dan menulis kappa_acuan.csv; bila gerbang belum lolos, menulis tidak_sepakat_acuan.csv."""
    putaran = args.putaran
    if putaran not in (1, 2):
        raise GalatPipeline("Putaran kappa_acuan harus 1 atau 2.")
    periksa_kunci(cfg)
    acuan = set(_id_berkas(cfg, "data_acuan_ids", "kunci_acuan"))
    anotator = daftar_anotator(cfg)
    path_tidak = jalur(cfg, "tidak_sepakat_acuan")
    if putaran == 2:
        _pastikan_ulang_lengkap(cfg, path_tidak, anotator)
    label = label_anotator(cfg, putaran)
    label = label.loc[label["id_kalimat"].isin(acuan)]
    baris = []
    for dimensi in DIMENSI:
        per_label = {nama: label[f"{dimensi}_{nama}"].tolist() for nama in anotator}
        baris += [{"putaran": putaran, "dimensi": dimensi, **hasil} for hasil in ringkas_kesepakatan(per_label, LABEL[dimensi])]
    path_kappa = jalur(cfg, "kappa_acuan")
    tabel = pd.DataFrame(baris, columns=KOLOM_KAPPA_ACUAN)
    if path_kappa.exists():
        lama = baca_csv(path_kappa)
        lama = lama.loc[lama["putaran"] != str(putaran)]
        tabel = pd.concat([lama, tabel], ignore_index=True)
    tulis_csv(tabel, path_kappa, boleh_timpa=True)
    fleiss = {hasil["dimensi"]: hasil["nilai"] for hasil in baris if hasil["ukuran"] == "fleiss"}
    print(f"Kappa Fleiss putaran {putaran}: " + ", ".join(f"{dimensi} {fleiss[dimensi]:.3f}" for dimensi in DIMENSI))
    print(f"Ambang kappa: {cfg['ambang_kappa']}")
    tidak = _tidak_sepakat(label, anotator)
    gagal = [dimensi for dimensi in DIMENSI if not fleiss[dimensi] >= cfg["ambang_kappa"]]
    if not gagal:
        print("GERBANG LOLOS")
    elif putaran == 2:
        print("GERBANG GAGAL; laporkan kedua putaran")
        print('Bila pembimbing memutuskan lanjut: python main.py setujui_kappa --catatan "..."')
    else:
        tidak_df = _siapkan_putaran_ulang(cfg, label, anotator)
        tulis_csv(tidak_df, path_tidak, boleh_timpa=True)
        print(f"GERBANG BELUM LOLOS. {len(tidak_df)} kalimat tidak disepakati: {path_tidak}")
        print(
            "Kirim klarifikasi tertulis yang sama ke semua anotator, lalu jalankan: "
            "python main.py kappa_acuan --putaran 2"
        )
    catat(cfg, "kappa_acuan", f"putaran {putaran}, gagal {len(gagal)} dimensi", len(label), int((~tidak).sum()), BERKAS["kappa_acuan"])


def jalankan_setujui_kappa(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah setujui_kappa: mencatat keputusan pembimbing ke logbook untuk gerbang kappa yang gagal di putaran 2."""
    catatan = (args.catatan or "").strip()
    if not catatan:
        raise GalatPipeline("--catatan wajib diisi (siapa yang memutuskan, tanggal, dan isi keputusan).")
    if not jalur(cfg, "kappa_acuan").exists() or _putaran_terakhir(cfg) < 2:
        raise GalatPipeline("Keputusan pembimbing hanya untuk gerbang yang gagal di putaran 2. Jalankan dulu: python main.py kappa_acuan --putaran 2")
    if _fleiss_lolos(cfg):
        raise GalatPipeline("Gerbang kappa sudah lolos; keputusan pembimbing tidak diperlukan.")
    if tercatat(cfg, "setujui_kappa"):
        raise GalatPipeline("Keputusan pembimbing untuk gerbang kappa sudah dicatat.")
    catat(cfg, "setujui_kappa", catatan, "", "", BERKAS["kappa_acuan"])
    print(f"Keputusan pembimbing dicatat: {catatan}")


def jalankan_lembar_peneliti(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah lembar_peneliti: menulis lembar peneliti xlsx berisi kalimat data acuan dengan urutan acak."""
    acuan = _id_berkas(cfg, "data_acuan_ids", "kunci_acuan")
    kalimat = _muat_kalimat(cfg)
    items = kalimat.loc[kalimat["id_kalimat"].isin(acuan)]
    path = jalur(cfg, "lembar_peneliti")
    _pastikan_belum_ada(path)
    _tulis_lembar(_susun_lembar(items, DIMENSI, cfg["seed"] + 100), path, DIMENSI)
    print(f"Lembar peneliti: {path}")
    catat(cfg, "lembar_peneliti", f"{len(items)} kalimat data acuan", len(items), len(items), BERKAS["lembar_peneliti"])


def _validasi_penengah(isi: pd.DataFrame, perlu: list[tuple[str, str]]) -> list[str]:
    masalah = []
    ada = set(zip(isi["id_kalimat"], isi["dimensi"]))
    kurang = [f"{id_kalimat}/{dimensi}" for id_kalimat, dimensi in perlu if (id_kalimat, dimensi) not in ada]
    if kurang:
        masalah.append(f"{len(kurang)} baris belum ada di penengah_acuan.xlsx: {daftar_contoh(kurang)}")
    sah = [label in LABEL.get(dimensi, []) for label, dimensi in zip(isi["label_akhir"], isi["dimensi"])]
    tidak_sah = isi.loc[[not valid for valid in sah], "id_kalimat"]
    if not tidak_sah.empty:
        masalah.append(f"{len(tidak_sah)} baris label_akhir tidak valid untuk dimensinya: {daftar_contoh(tidak_sah)}")
    sumber_salah = isi.loc[~isi["sumber"].isin(LABEL["penengah"]), "id_kalimat"]
    if not sumber_salah.empty:
        masalah.append(f"{len(sumber_salah)} baris sumber harus salah satu dari {LABEL['penengah']}: {daftar_contoh(sumber_salah)}")
    alasan_kosong = isi.loc[(isi["sumber"] == "penengah") & (isi["alasan"].str.strip() == ""), "id_kalimat"]
    if not alasan_kosong.empty:
        masalah.append(f"{len(alasan_kosong)} baris dengan sumber penengah wajib diisi alasan: {daftar_contoh(alasan_kosong)}")
    return masalah


def _ambil_penengah(cfg: dict, perlu: list[tuple[str, str, list[str]]], kalimat: pd.DataFrame, anotator: list[str]) -> dict:
    teks = kalimat.set_index("id_kalimat")["kalimat"]
    template = pd.DataFrame(
        [
            {
                "id_kalimat": id_kalimat,
                "kalimat": teks[id_kalimat],
                "dimensi": dimensi,
                **{f"label_{nama}": labels[indeks] for indeks, nama in enumerate(anotator)},
                "label_akhir": "",
                "sumber": "",
                "alasan": "",
            }
            for id_kalimat, dimensi, labels in perlu
        ]
    )
    isi = pastikan_isian(
        jalur(cfg, "penengah_acuan"),
        template,
        "Isi label_akhir dan sumber (diskusi/penengah) per baris; isi alasan bila sumber = penengah.",
        pilihan={"sumber": LABEL["penengah"]},
    )
    _pastikan_tanpa_masalah(
        _validasi_penengah(isi, [(id_kalimat, dimensi) for id_kalimat, dimensi, _ in perlu]), "penengah_acuan.xlsx belum valid"
    )
    penengah = {(baris.id_kalimat, baris.dimensi): (baris.label_akhir, baris.sumber) for baris in isi.itertuples(index=False)}
    return {(id_kalimat, dimensi): penengah[(id_kalimat, dimensi)] for id_kalimat, dimensi, _ in perlu}


def jalankan_label_akhir(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah label_akhir: menentukan label akhir tiap kalimat acuan dari mayoritas dan penengah, lalu menulis data_acuan_final.csv."""
    if not gerbang_lolos(cfg):
        raise GalatPipeline("Gerbang kappa belum lolos; label akhir belum bisa dibuat.")
    path_final = jalur(cfg, "data_acuan_final")
    _pastikan_belum_ada(path_final)
    acuan = _id_berkas(cfg, "data_acuan_ids", "kunci_acuan")
    path_peneliti = jalur(cfg, "lembar_peneliti")
    if not path_peneliti.exists():
        raise GalatPipeline(f"Isi lembar peneliti dulu sebelum label akhir: {path_peneliti}")
    peneliti, masalah = baca_lembar(path_peneliti, DIMENSI)
    if set(peneliti["id_kalimat"]) != set(acuan):
        masalah.append(f"{path_peneliti.name}: id tidak sama dengan data acuan")
    _pastikan_tanpa_masalah(masalah, "Isi lembar peneliti dulu sebelum label akhir")
    anotator = daftar_anotator(cfg)
    label = label_anotator(cfg, _putaran_terakhir(cfg))
    kalimat = _muat_kalimat(cfg)
    keputusan: dict[tuple[str, str], tuple[str, str]] = {}
    perlu: list[tuple[str, str, list[str]]] = []
    for dimensi in DIMENSI:
        kolom = [f"{dimensi}_{nama}" for nama in anotator]
        for id_kalimat, *labels in label[["id_kalimat", *kolom]].itertuples(index=False):
            mayoritas = label_mayoritas(labels)
            if mayoritas is None:
                perlu.append((id_kalimat, dimensi, labels))
            else:
                keputusan[(id_kalimat, dimensi)] = (mayoritas, "mayoritas")
    if perlu:
        keputusan.update(_ambil_penengah(cfg, perlu, kalimat, anotator))
    hasil = label[["id_kalimat"]].copy()
    for dimensi in DIMENSI:
        hasil[dimensi] = [keputusan[(id_kalimat, dimensi)][0] for id_kalimat in hasil["id_kalimat"]]
        hasil[f"sumber_{dimensi}"] = [keputusan[(id_kalimat, dimensi)][1] for id_kalimat in hasil["id_kalimat"]]
    final = hasil.merge(kalimat[["id_kalimat", "kalimat", "teks_model", "tipe"]], on="id_kalimat")
    data_final = final.loc[final["id_kalimat"].isin(acuan), KOLOM_FINAL_ACUAN]
    tulis_csv(data_final, path_final)
    for dimensi in DIMENSI:
        print(f"{dimensi}: {sebaran(hasil[dimensi].tolist(), LABEL[dimensi])}")
        print(f"sumber {dimensi}: {sebaran(hasil[f'sumber_{dimensi}'].tolist(), LABEL['sumber_label'])}")
    catat(
        cfg,
        "label_akhir",
        f"data acuan {len(data_final)}, penengah {len(perlu)}",
        len(label),
        len(hasil),
        BERKAS["data_acuan_final"],
    )


def _persen(n_sama: int, n: int):
    return round(100 * n_sama / n, 2) if n else ""


def _kecocokan_dimensi(final: pd.DataFrame, peneliti: pd.DataFrame, dimensi: str) -> tuple[list[dict], pd.DataFrame, int, int]:
    kolom_peneliti = f"{dimensi}_peneliti"
    gabung = final.merge(peneliti[["id_kalimat", dimensi]].rename(columns={dimensi: kolom_peneliti}), on="id_kalimat")
    mayoritas = gabung.loc[gabung[f"sumber_{dimensi}"] == "mayoritas"]
    baris = []
    for kelas in LABEL[dimensi]:
        subset = mayoritas.loc[mayoritas[dimensi] == kelas]
        n_sama = int((subset[kolom_peneliti] == kelas).sum())
        baris.append({"dimensi": dimensi, "kelas": kelas, "n": len(subset), "n_sama": n_sama, "persen": _persen(n_sama, len(subset))})
    sama = int((mayoritas[dimensi] == mayoritas[kolom_peneliti]).sum())
    baris.append({"dimensi": dimensi, "kelas": "total", "n": len(mayoritas), "n_sama": sama, "persen": _persen(sama, len(mayoritas))})
    kappa = cohen_kappa(mayoritas[dimensi].tolist(), mayoritas[kolom_peneliti].tolist(), LABEL[dimensi])
    baris.append({"dimensi": dimensi, "kelas": "cohen_kappa", "n": "", "n_sama": "", "persen": round(kappa, 4)})
    beda = (
        mayoritas.loc[mayoritas[dimensi] != mayoritas[kolom_peneliti]]
        .assign(dimensi=dimensi)
        .rename(columns={dimensi: "label_mayoritas", kolom_peneliti: "label_peneliti"})
    )
    return baris, beda[["id_kalimat", "kalimat", "dimensi", "label_mayoritas", "label_peneliti"]], sama, len(mayoritas)


def jalankan_kecocokan_peneliti(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah kecocokan_peneliti: membandingkan data acuan final dengan lembar peneliti, lalu menulis kecocokan dan beda peneliti CSV."""
    path_final = jalur(cfg, "data_acuan_final")
    path_peneliti = jalur(cfg, "lembar_peneliti")
    wajib_ada((path_final, "label_akhir"), (path_peneliti, "lembar_peneliti"))
    final = baca_csv(path_final)
    peneliti, masalah = baca_lembar(path_peneliti, DIMENSI)
    _pastikan_tanpa_masalah(masalah, "Lembar peneliti belum valid")
    hasil = {dimensi: _kecocokan_dimensi(final, peneliti, dimensi) for dimensi in DIMENSI}
    tabel = pd.DataFrame([baris for rows, _, _, _ in hasil.values() for baris in rows], columns=KOLOM_KECOCOKAN)
    beda = pd.concat([frame for _, frame, _, _ in hasil.values()], ignore_index=True)
    tulis_csv(tabel, jalur(cfg, "kecocokan_peneliti"), boleh_timpa=True)
    tulis_csv(beda, jalur(cfg, "beda_peneliti"), boleh_timpa=True)
    print(tabel.to_string(index=False))
    persen = {dimensi: _persen(sama, n) for dimensi, (_, _, sama, n) in hasil.items()}
    _, _, sama_aspek, n_aspek = hasil["aspek"]
    catat(
        cfg,
        "kecocokan_peneliti",
        f"aspek {persen['aspek']}%, sentimen {persen['sentimen']}%",
        n_aspek,
        sama_aspek,
        BERKAS["kecocokan_peneliti"],
    )


def _id_contoh_dan_terkunci(cfg: dict) -> set[str]:
    return set(_id_berkas(cfg, "data_acuan_ids", "kunci_acuan")) | set(_id_berkas(cfg, "contoh_panduan_ids", "lembar_anotasi"))


def _pool_latih(cfg: dict) -> pd.DataFrame:
    kalimat = _muat_kalimat(cfg)
    return kalimat.loc[(kalimat["objek_utama"] == "True") & ~kalimat["id_kalimat"].isin(_id_contoh_dan_terkunci(cfg))]


def jalankan_sampel_latih(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah sampel_latih: memilih sampel latih acak proporsional per tipe dari kalimat objek, lalu menulis sampel_latih_ids.csv dan lembar latih acak xlsx."""
    if not gerbang_lolos(cfg):
        raise GalatPipeline("Gerbang kappa belum lolos; sampel latih belum bisa dibuat.")
    periksa_kunci(cfg)
    wajib_ada((jalur(cfg, "contoh_panduan_ids"), "lembar_anotasi"))
    path_ids = jalur(cfg, "sampel_latih_ids")
    path_lembar = jalur(cfg, "latih_acak")
    _pastikan_belum_ada(path_ids, path_lembar)
    pool = _pool_latih(cfg)
    terpilih = ambil_proporsional(pool, "tipe", min(cfg["target_data_latih_acak"], len(pool)), cfg["seed"])
    _tulis_lembar(_susun_lembar(terpilih, ["aspek"], cfg["seed"]), path_lembar, ["aspek"])
    tulis_csv(terpilih[["id_kalimat", "tipe"]].assign(asal_sampel="acak", batch=0), path_ids)
    print(f"Sampel latih acak: {len(terpilih)} kalimat; {sebaran(terpilih['tipe'].tolist(), sorted(set(terpilih['tipe'])))}")
    catat(cfg, "sampel_latih", f"sampel acak {len(terpilih)}", len(pool), len(terpilih), BERKAS["sampel_latih_ids"])


def _pool_belum_dipakai(cfg: dict, ids: pd.DataFrame) -> pd.DataFrame:
    kalimat = _muat_kalimat(cfg)
    teks_terkunci = set(kalimat.loc[kalimat["id_kalimat"].isin(_id_contoh_dan_terkunci(cfg)), "teks_model"])
    pool = _pool_latih(cfg)
    return pool.loc[~pool["id_kalimat"].isin(ids["id_kalimat"]) & ~pool["teks_model"].isin(teks_terkunci)]


def _ambil_kata_penanda(pool: pd.DataFrame, kebutuhan: dict[str, int], kata_penanda: dict[str, list[str]], seed: int) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    terpilih_per_aspek = []
    laporan = []
    for aspek, n in kebutuhan.items():
        kata = kata_penanda.get(aspek, [])
        kandidat = pool.loc[[bool(cocokkan_kata_kunci(teks, kata)) for teks in pool["teks_model"]]] if kata else pool.iloc[:0]
        ambil = kandidat.sample(n=min(n, len(kandidat)), random_state=seed) if n else kandidat.iloc[:0]
        pool = pool.loc[~pool["id_kalimat"].isin(ambil["id_kalimat"])]
        terpilih_per_aspek.append(ambil)
        laporan.append({"aspek": aspek, "kebutuhan": n, "n_kandidat": len(kandidat), "n_diambil": len(ambil)})
    terpilih = pd.concat(terpilih_per_aspek) if terpilih_per_aspek else pool.iloc[:0]
    return terpilih, laporan, pool


def jalankan_sampel_latih_terarah(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah sampel_latih_terarah: memilih kalimat berkata penanda untuk aspek yang kurang, lalu menulis laporan, lembar latih terarah xlsx, dan memperbarui sampel_latih_ids.csv."""
    path_ids = jalur(cfg, "sampel_latih_ids")
    path_acak = jalur(cfg, "latih_acak")
    path_lembar = jalur(cfg, "latih_terarah")
    path_laporan = jalur(cfg, "laporan_terarah")
    wajib_ada((path_ids, "sampel_latih"), (path_acak, "sampel_latih"))
    ids = baca_csv(path_ids)
    if ids["asal_sampel"].isin(["terarah", "tambahan"]).any():
        raise GalatPipeline("Sampel latih terarah hanya sekali dan sebelum sampel tambahan.")
    if any(jalur(cfg, "evaluasi").glob("metrik_aspek*.csv")):
        raise GalatPipeline("Evaluasi aspek sudah ada; sampel terarah harus dibuat sebelum pelatihan.")
    _pastikan_belum_ada(path_lembar, jalur(cfg, "data_latih_aspek"))
    label, masalah = baca_lembar(path_acak, ["aspek"])
    _pastikan_tanpa_masalah(masalah, "Lembar latih belum lengkap")
    hitung = label["aspek"].value_counts()
    n_label = {aspek: int(hitung.get(aspek, 0)) for aspek in cfg["kata_penanda_latih"]}
    kebutuhan = {aspek: max(0, cfg["kelipatan_kandidat_terarah"] * (cfg["min_per_kelas_latih"] - n_label[aspek])) for aspek in cfg["kata_penanda_latih"]}
    pool = _pool_belum_dipakai(cfg, ids)
    pool_awal = len(pool)
    terpilih, laporan, _ = _ambil_kata_penanda(pool, kebutuhan, cfg["kata_penanda_latih"], cfg["seed"])
    for baris in laporan:
        baris["n_label_acak"] = n_label[baris["aspek"]]
    laporan_df = pd.DataFrame(laporan, columns=["aspek", "n_label_acak", "kebutuhan", "n_kandidat", "n_diambil"])
    tulis_csv(laporan_df, path_laporan, boleh_timpa=True)
    print(laporan_df.to_string(index=False))
    if terpilih.empty:
        print("Tidak ada kelas aspek di bawah min_per_kelas_latih; sampel terarah tidak dibuat.")
    else:
        _tulis_lembar(_susun_lembar(terpilih, ["aspek"], cfg["seed"] + 50), path_lembar, ["aspek"])
        terarah = terpilih[["id_kalimat", "tipe"]].assign(asal_sampel="terarah", batch=0)
        tulis_csv(pd.concat([ids, terarah], ignore_index=True), path_ids, boleh_timpa=True)
        print(f"Sampel terarah: {len(terpilih)} kalimat di {path_lembar}")
    catat(cfg, "sampel_latih_terarah", f"terarah {len(terpilih)} kalimat", pool_awal, len(terpilih), BERKAS["sampel_latih_ids"])


def label_latih(cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    """Menggabungkan label aspek dari seluruh lembar latih dan mengembalikan datanya beserta daftar masalah."""
    path_acak = jalur(cfg, "latih_acak")
    path_terarah = jalur(cfg, "latih_terarah")
    path_ids = jalur(cfg, "sampel_latih_ids")
    wajib_ada((path_acak, "sampel_latih"), (path_ids, "sampel_latih"))
    paths = [path_acak, *([path_terarah] if path_terarah.exists() else []), *sorted(jalur(cfg, "anotasi").glob("latih_tambahan_*.xlsx"))]
    masalah = []
    bagian = []
    for path in paths:
        df, m = baca_lembar(path, ["aspek"])
        masalah += m
        bagian.append(df[["id_kalimat", "aspek"]])
    label = pd.concat(bagian, ignore_index=True)
    duplikat = label.loc[label["id_kalimat"].duplicated(), "id_kalimat"]
    if not duplikat.empty:
        masalah.append(f"{len(duplikat)} id_kalimat ganda di lembar latih: {daftar_contoh(duplikat)}")
    sampel = set(baca_csv(path_ids)["id_kalimat"])
    lembar = set(label["id_kalimat"])
    hilang = sorted(sampel - lembar)
    asing = sorted(lembar - sampel)
    if hilang:
        masalah.append(f"{len(hilang)} id dari sampel_latih_ids tidak ada di lembar latih: {daftar_contoh(hilang)}")
    if asing:
        masalah.append(f"{len(asing)} id di lembar latih tidak ada di sampel_latih_ids: {daftar_contoh(asing)}")
    return label, masalah


def jalankan_sampel_latih_tambahan(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah sampel_latih_tambahan: membuat batch tambahan untuk aspek indikatif lemah dan acak, lalu menulis laporan, lembar batch, dan memperbarui sampel_latih_ids.csv."""
    path_ids = jalur(cfg, "sampel_latih_ids")
    path_kelayakan = jalur(cfg, "kelayakan_aspek")
    wajib_ada((path_ids, "sampel_latih"))
    ids = baca_csv(path_ids)
    if (ids["asal_sampel"] == "tambahan").any():
        raise GalatPipeline("Sampel latih tambahan sudah pernah dibuat; cadangan aspek hanya sekali.")
    if not path_kelayakan.exists():
        raise GalatPipeline(f"{path_kelayakan} belum ada. Jalankan: python main.py kelayakan")
    tabel = baca_csv(path_kelayakan).set_index("aspek")
    f1 = pd.to_numeric(tabel["f1"])
    indikatif = tabel["indikatif"].astype(str) == "True"
    lemah = [aspek for aspek in LABEL["aspek"] if aspek in tabel.index and indikatif[aspek]]
    pool = _pool_belum_dipakai(cfg, ids)
    if pool.empty:
        raise GalatPipeline("Kalimat untuk sampel latih tambahan sudah habis.")
    pool_awal = len(pool)
    batch = int(pd.to_numeric(ids["batch"]).max()) + 1
    path_lembar = jalur(cfg, "anotasi") / f"latih_tambahan_{batch}.xlsx"
    _pastikan_belum_ada(path_lembar)
    n = cfg["ukuran_batch_tambahan"]
    kuota = n // len(lemah) if lemah else 0
    seed = cfg["seed"] + batch
    terarah, laporan, pool = _ambil_kata_penanda(pool, {aspek: kuota for aspek in lemah}, cfg["kata_penanda_latih"], seed)
    sisa = n - len(terarah)
    acak = ambil_proporsional(pool, "tipe", min(sisa, len(pool)), seed) if sisa > 0 and not pool.empty else pool.iloc[:0]
    for baris in laporan:
        baris["f1_acuan"] = float(f1[baris["aspek"]])
    laporan.append({"aspek": "acak", "f1_acuan": None, "kebutuhan": sisa, "n_kandidat": len(pool), "n_diambil": len(acak)})
    laporan_df = pd.DataFrame(laporan, columns=["aspek", "f1_acuan", "kebutuhan", "n_kandidat", "n_diambil"])
    tulis_csv(laporan_df, jalur(cfg, "laporan_tambahan"), boleh_timpa=True)
    print(laporan_df.to_string(index=False))
    terpilih = pd.concat([terarah, acak])
    _tulis_lembar(_susun_lembar(terpilih, ["aspek"], seed), path_lembar, ["aspek"])
    tambahan = terpilih[["id_kalimat", "tipe"]].assign(asal_sampel="tambahan", batch=batch)
    tulis_csv(pd.concat([ids, tambahan], ignore_index=True), path_ids, boleh_timpa=True)
    print(f"Batch {batch}: {len(terpilih)} kalimat ({len(terarah)} kata penanda kelas lemah, {len(acak)} acak) di {path_lembar}")
    catat(
        cfg,
        "sampel_latih_tambahan",
        f"batch {batch}, {len(terpilih)} kalimat, kelas indikatif {', '.join(lemah) or '-'}",
        pool_awal,
        len(terpilih),
        BERKAS["sampel_latih_ids"],
    )


def _bagi_80_20(data: pd.DataFrame, kolom: str, seed: int) -> pd.DataFrame:
    bagian = []
    for _, grup in data.groupby(kolom, sort=True):
        acak = grup.sample(frac=1, random_state=seed)
        batas = round(0.8 * len(acak))
        bagian.append(acak.assign(porsi=["latih" if nomor < batas else "validasi" for nomor in range(len(acak))]))
    return pd.concat(bagian)


def jalankan_bagi_latih(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah bagi_latih: membagi data latih aspek menjadi latih dan validasi per aspek, lalu menulis data latih dan laporannya per putaran."""
    path_ids = jalur(cfg, "sampel_latih_ids")
    wajib_ada((path_ids, "sampel_latih"))
    asal = baca_csv(path_ids)[["id_kalimat", "asal_sampel"]]
    putaran = 2 if (asal["asal_sampel"] == "tambahan").any() else 1
    path_data = jalur_putaran(cfg, "data_latih_aspek", putaran)
    path_laporan = jalur_putaran(cfg, "laporan_data_latih", putaran)
    _pastikan_belum_ada(path_data)
    label, masalah = label_latih(cfg)
    _pastikan_tanpa_masalah(masalah, "Lembar latih belum lengkap")
    teks = _muat_kalimat(cfg)[["id_kalimat", "teks_model"]]
    data = label.merge(asal, on="id_kalimat").merge(teks, on="id_kalimat")
    if len(data) != len(asal):
        raise GalatPipeline(f"Jumlah data latih {len(data)} tidak sama dengan sampel_latih_ids {len(asal)}")
    hasil = _bagi_80_20(data, "aspek", cfg["seed"])[["id_kalimat", "teks_model", "aspek", "asal_sampel", "porsi"]]
    tulis_csv(hasil, path_data)
    laporan = hasil.groupby(["aspek", "asal_sampel", "porsi"]).size().reset_index(name="n")
    tulis_csv(laporan, path_laporan, boleh_timpa=True)
    print(laporan.to_string(index=False))
    rincian = f"data latih {len(hasil)}" if putaran == 1 else f"data latih putaran 2 {len(hasil)}"
    catat(cfg, "bagi_latih", rincian, len(data), len(hasil), path_data.relative_to(cfg["_root"]).as_posix())


def jalankan_bagi_latih_sentimen(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah bagi_latih_sentimen: membagi data latih sentimen menjadi latih dan validasi per sentimen, lalu menulis data dan laporannya."""
    path_acak = jalur(cfg, "latih_acak")
    path_ids = jalur(cfg, "sampel_latih_ids")
    path_data = jalur(cfg, "data_latih_sentimen")
    path_laporan = jalur(cfg, "laporan_data_latih_sentimen")
    wajib_ada((path_ids, "sampel_latih"), (path_acak, "sampel_latih"))
    _pastikan_belum_ada(path_data)
    label, masalah = baca_lembar(path_acak, ["sentimen"])
    _pastikan_tanpa_masalah(masalah, "Lembar latih belum lengkap")
    label = label[["id_kalimat", "sentimen"]]
    duplikat = label.loc[label["id_kalimat"].duplicated(), "id_kalimat"]
    if not duplikat.empty:
        raise GalatPipeline(f"id_kalimat ganda di lembar latih, contoh id {daftar_contoh(duplikat)}")
    ids = baca_csv(path_ids)
    acak = set(ids.loc[ids["asal_sampel"] == "acak", "id_kalimat"])
    selisih = sorted(set(label["id_kalimat"]) ^ acak)
    if selisih:
        raise GalatPipeline(f"id_kalimat lembar latih tidak sama dengan sampel_latih_ids, contoh id {daftar_contoh(selisih)}")
    data = label.merge(_muat_kalimat(cfg)[["id_kalimat", "teks_model"]], on="id_kalimat")
    hasil = _bagi_80_20(data, "sentimen", cfg["seed"])[["id_kalimat", "teks_model", "sentimen", "porsi"]]
    tulis_csv(hasil, path_data)
    laporan = hasil.groupby(["sentimen", "porsi"]).size().reset_index(name="n")
    tulis_csv(laporan, path_laporan, boleh_timpa=True)
    print(laporan.to_string(index=False))
    catat(cfg, "bagi_latih_sentimen", f"data latih sentimen {len(hasil)}", len(label), len(hasil), BERKAS["data_latih_sentimen"])
