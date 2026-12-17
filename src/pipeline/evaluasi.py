"""Tahap evaluasi: penilaian kelayakan model aspek dan sentimen dari metrik F1 serta pencatatan persetujuan aturan cadangan.
Perintah: setujui_cadangan, kelayakan."""

import argparse
from pathlib import Path

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.config import BERKAS, LABEL, jalur, jalur_putaran
from src.galat import GalatPipeline
from src.logbook import catat
from src.storage import baca_csv, tulis_csv, wajib_ada

ASPEK_DINESERV = [aspek for aspek in LABEL["aspek"] if aspek != "lainnya"]
KOLOM_KELAYAKAN = ["aspek", "precision", "recall", "recall_ci_bawah", "recall_ci_atas", "f1", "support", "indikatif", "n_latih", "f1_macro_aspek", "f1_macro_sentimen", "kedua_model_layak"]


def berkas_metrik_terbaru(folder: Path, nama: str) -> Path:
    """Mengembalikan berkas metrik putaran 2 bila ada, jika tidak berkas putaran 1; melempar GalatPipeline bila keduanya tidak ada."""
    kandidat = [folder / f"metrik_{nama}_p2.csv", folder / f"metrik_{nama}.csv"]
    for path in kandidat:
        if path.exists():
            return path
    raise GalatPipeline(f"{kandidat[-1]} belum ada. Jalankan evaluasi di notebook Colab.")


def _nilai(metrik: pd.DataFrame, kelas: str, kolom: str) -> float:
    baris = metrik.loc[metrik["kelas"] == kelas, kolom]
    return float(baris.iloc[0]) if len(baris) else float("nan")


def _f1_support(metrik: pd.DataFrame, aspek: str) -> tuple[float, int]:
    support = _nilai(metrik, aspek, "support")
    return _nilai(metrik, aspek, "f1"), int(support) if pd.notna(support) else 0


def _selang_recall(recall: float, support: int) -> tuple[float, float]:
    if support <= 0 or pd.isna(recall):
        return float("nan"), float("nan")
    return proportion_confint(round(recall * support), support, alpha=0.05, method="wilson")


def _putaran(path: Path) -> int:
    return 2 if path.name.endswith("_p2.csv") else 1


def tentukan_kelayakan(
    metrik_aspek: pd.DataFrame,
    metrik_sentimen: pd.DataFrame,
    ambang_f1: float,
    n_latih: dict[str, int],
) -> pd.DataFrame:
    """Menyusun tabel kelayakan per aspek berisi precision, recall beserta selang Wilson, F1, dan status indikatif."""
    makro_aspek = _nilai(metrik_aspek, "macro", "f1")
    makro_sentimen = _nilai(metrik_sentimen, "macro", "f1")
    kedua_layak = bool(makro_aspek >= ambang_f1 and makro_sentimen >= ambang_f1)
    baris = []
    for aspek in ASPEK_DINESERV:
        f1, support = _f1_support(metrik_aspek, aspek)
        precision = _nilai(metrik_aspek, aspek, "precision")
        recall = _nilai(metrik_aspek, aspek, "recall")
        bawah, atas = _selang_recall(recall, support)
        jumlah_latih = int(n_latih.get(aspek, 0))
        indikatif = not bool(f1 >= ambang_f1)
        baris.append(
            [
                aspek,
                round(precision, 4),
                round(recall, 4),
                round(bawah, 4),
                round(atas, 4),
                round(f1, 4),
                support,
                indikatif,
                jumlah_latih,
                round(makro_aspek, 4),
                round(makro_sentimen, 4),
                kedua_layak,
            ]
        )
    return pd.DataFrame(baris, columns=KOLOM_KELAYAKAN)


def jalankan_setujui_cadangan(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah setujui_cadangan: mencatat persetujuan aturan cadangan ke logbook sebelum evaluasi pertama."""
    folder = jalur(cfg, "evaluasi")
    if folder.exists() and any(folder.glob("metrik_*.csv")):
        raise GalatPipeline("Evaluasi sudah pernah dijalankan; persetujuan harus dicatat sebelum evaluasi pertama.")
    catatan = (args.catatan or "").strip()
    if not catatan:
        raise GalatPipeline("--catatan wajib diisi (siapa yang menyetujui dan tanggalnya).")
    catat(cfg, "setujui_cadangan", catatan, "", "", BERKAS["evaluasi"])
    print(f"Persetujuan aturan cadangan dicatat: {catatan}")


def jalankan_kelayakan(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah kelayakan: membaca metrik aspek dan sentimen terbaru serta data latih, lalu menulis kelayakan_aspek.csv."""
    folder = jalur(cfg, "evaluasi")
    path_aspek = berkas_metrik_terbaru(folder, "aspek")
    path_sentimen = berkas_metrik_terbaru(folder, "sentimen")
    path_latih = jalur_putaran(cfg, "data_latih_aspek", _putaran(path_aspek))
    wajib_ada((path_latih, "bagi_latih"))
    n_latih = baca_csv(path_latih)["aspek"].value_counts().to_dict()
    metrik_aspek = baca_csv(path_aspek)
    metrik_sentimen = baca_csv(path_sentimen)
    ambang = cfg["ambang_f1"]
    hasil = tentukan_kelayakan(metrik_aspek, metrik_sentimen, ambang, n_latih)
    tulis_csv(hasil, jalur(cfg, "kelayakan_aspek"), boleh_timpa=True)
    makro_aspek = _nilai(metrik_aspek, "macro", "f1")
    makro_sentimen = _nilai(metrik_sentimen, "macro", "f1")
    layak_aspek = makro_aspek >= ambang
    layak_sentimen = makro_sentimen >= ambang
    kedua = bool(hasil["kedua_model_layak"].iloc[0])
    indikatif = hasil.loc[hasil["indikatif"], "aspek"].tolist()
    print(f"Sumber: {path_aspek.name}, {path_sentimen.name}")
    print(hasil.to_string(index=False))
    print(
        f"Model aspek: F1 macro {makro_aspek:.4f} {'LOLOS' if layak_aspek else 'GAGAL'}; "
        f"model sentimen: F1 macro {makro_sentimen:.4f} {'LOLOS' if layak_sentimen else 'GAGAL'} (ambang {ambang})"
    )
    if indikatif:
        print(f"Aspek indikatif (F1 < {ambang}): {', '.join(indikatif)}")
    if not layak_aspek:
        if _putaran(path_aspek) == 1:
            print(
                f"Cadangan aspek (sekali): sampel_latih_tambahan ({cfg['ukuran_batch_tambahan']} kalimat dibagi rata ke aspek indikatif lewat kata penanda, sisanya acak), "
                "latih ulang putaran 2, evaluasi ulang PUTARAN = 2."
            )
        else:
            print("Model aspek tetap gagal: hasil aspek hanya deskriptif; uji inferensial dan IPA tidak dilakukan.")
    if not layak_sentimen:
        if _putaran(path_sentimen) == 1:
            print(
                "Cadangan sentimen (sekali): tinjau konfigurasi tahap coffee shop dengan porsi validasi, "
                "latih ulang putaran 2 dari model SmSA, evaluasi ulang PUTARAN = 2."
            )
        else:
            print("Model sentimen tetap gagal: uji inferensial dan IPA tidak dilakukan.")
    n_indikatif = len(indikatif)
    catat(
        cfg,
        "kelayakan",
        f"kedua model {'layak' if kedua else 'tidak layak'}, {n_indikatif} aspek indikatif",
        len(hasil),
        len(hasil) - n_indikatif,
        BERKAS["kelayakan_aspek"],
    )
