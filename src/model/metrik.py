"""Lapisan murni metrik model: precision, recall, F1, matriks kebingungan, bobot kelas, grid hyperparameter, dan pemilihan run."""

from collections.abc import Sequence
from itertools import product

import pandas as pd

KOLOM_METRIK = ["kelas", "precision", "recall", "f1", "support"]
KOLOM_RUNS = ["model", "fase", "learning_rate", "batch", "epoch", "seed", "f1_macro_val", "waktu"]


def hitung_metrik(asli: Sequence[str], prediksi: Sequence[str], kelas: Sequence[str]) -> pd.DataFrame:
    """Menghitung precision, recall, dan F1 per kelas beserta baris macro dan accuracy."""
    if len(asli) != len(prediksi):
        raise ValueError("panjang asli dan prediksi harus sama")
    baris = []
    for k in kelas:
        tp = sum(1 for a, p in zip(asli, prediksi) if a == k and p == k)
        n_prediksi = sum(1 for p in prediksi if p == k)
        support = sum(1 for a in asli if a == k)
        precision = tp / n_prediksi if n_prediksi else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        baris.append([k, precision, recall, f1, support])
    df = pd.DataFrame(baris, columns=KOLOM_METRIK)
    akurasi = sum(1 for a, p in zip(asli, prediksi) if a == p) / len(asli) if len(asli) else 0.0
    makro = ["macro", df["precision"].mean(), df["recall"].mean(), df["f1"].mean(), int(df["support"].sum())]
    df.loc[len(df)] = makro
    df.loc[len(df)] = ["accuracy", akurasi, akurasi, akurasi, int(len(asli))]
    return df.round({"precision": 4, "recall": 4, "f1": 4})


def f1_makro(asli: Sequence[str], prediksi: Sequence[str], kelas: Sequence[str]) -> float:
    """Mengembalikan F1 macro dari hitung_metrik."""
    metrik = hitung_metrik(asli, prediksi, kelas)
    return float(metrik.loc[metrik["kelas"] == "macro", "f1"].iloc[0])


def matriks_kebingungan(asli: Sequence[str], prediksi: Sequence[str], kelas: Sequence[str]) -> pd.DataFrame:
    """Mengembalikan matriks kebingungan dengan label asli sebagai baris dan prediksi sebagai kolom."""
    tabel = pd.DataFrame(0, index=list(kelas), columns=list(kelas))
    for a, p in zip(asli, prediksi):
        tabel.loc[a, p] += 1
    tabel.index.name = "asli"
    return tabel.reset_index()


def bobot_kelas(label: Sequence[str], kelas: Sequence[str]) -> list[float]:
    """Menghitung bobot invers frekuensi tiap kelas untuk fungsi rugi; 0 untuk kelas tanpa data."""
    n = len(label)
    hitung = {k: sum(1 for x in label if x == k) for k in kelas}
    return [n / (len(kelas) * hitung[k]) if hitung[k] else 0.0 for k in kelas]


def daftar_grid(cfg_model: dict) -> list[dict]:
    """Mengembalikan semua kombinasi learning_rate, batch, dan epoch sebagai list dict."""
    return [
        {"learning_rate": lr, "batch": batch, "epoch": epoch}
        for lr, batch, epoch in product(cfg_model["learning_rate"], cfg_model["batch"], cfg_model["epoch"])
    ]


def kunci_run(model: str, fase: int, konfigurasi: dict, seed: int) -> tuple:
    """Mengembalikan tuple identitas run (model, fase, learning rate, batch, epoch, seed) untuk pencocokan."""
    return (model, int(fase), float(konfigurasi["learning_rate"]), int(konfigurasi["batch"]), int(konfigurasi["epoch"]), int(seed))


def run_selesai(runs_df: pd.DataFrame) -> set[tuple]:
    """Mengembalikan himpunan kunci run yang sudah tercatat di DataFrame runs."""
    return {
        (b.model, int(b.fase), float(b.learning_rate), int(b.batch), int(b.epoch), int(b.seed))
        for b in runs_df.itertuples()
    }


def tiga_terbaik(runs_df: pd.DataFrame, model: str, n: int = 3) -> list[dict]:
    """Mengembalikan n konfigurasi fase 1 terbaik untuk model berdasarkan F1 macro validasi."""
    fase1 = runs_df.loc[(runs_df["model"] == model) & (runs_df["fase"].astype(int) == 1)].copy()
    fase1["f1_macro_val"] = fase1["f1_macro_val"].astype(float)
    terbaik = fase1.sort_values(["f1_macro_val", "learning_rate", "batch", "epoch"], ascending=[False, True, True, True]).head(n)
    return [
        {"learning_rate": float(b.learning_rate), "batch": int(b.batch), "epoch": int(b.epoch)}
        for b in terbaik.itertuples()
    ]


def konfigurasi_final(runs_df: pd.DataFrame, model: str) -> dict:
    """Mengembalikan konfigurasi dengan rerata F1 fase 2 tertinggi beserta sd dan jumlah seed; ValueError bila belum ada run fase 2."""
    fase2 = runs_df.loc[(runs_df["model"] == model) & (runs_df["fase"].astype(int) == 2)].copy()
    if fase2.empty:
        raise ValueError(f"belum ada run fase 2 untuk {model}")
    fase2[["learning_rate", "f1_macro_val"]] = fase2[["learning_rate", "f1_macro_val"]].astype(float)
    fase2[["batch", "epoch"]] = fase2[["batch", "epoch"]].astype(int)
    rerata = fase2.groupby(["learning_rate", "batch", "epoch"])["f1_macro_val"].agg(["mean", "std", "count"]).reset_index()
    pilihan = rerata.sort_values(["mean", "learning_rate", "batch", "epoch"], ascending=[False, True, True, True]).iloc[0]
    return {
        "learning_rate": float(pilihan["learning_rate"]),
        "batch": int(pilihan["batch"]),
        "epoch": int(pilihan["epoch"]),
        "f1_macro_val_rerata": round(float(pilihan["mean"]), 4),
        "f1_macro_val_sd": round(float(pilihan["std"]), 4) if pd.notna(pilihan["std"]) else 0.0,
        "n_seed": int(pilihan["count"]),
    }


def sebaran_token(panjang: Sequence[int], batas: int) -> dict:
    """Merangkum panjang token: jumlah, jumlah terpotong, median, p95, p99, dan maksimum terhadap batas."""
    s = pd.Series(list(panjang), dtype="int64")
    if s.empty:
        return {"n": 0, "n_terpotong": 0, "persen_terpotong": 0.0, "median": 0, "p95": 0, "p99": 0, "maks": 0}
    terpotong = int((s > batas).sum())
    return {
        "n": int(len(s)),
        "n_terpotong": terpotong,
        "persen_terpotong": round(terpotong / len(s) * 100, 2),
        "median": int(s.median()),
        "p95": int(s.quantile(0.95)),
        "p99": int(s.quantile(0.99)),
        "maks": int(s.max()),
    }


def ambil_bertingkat(label: Sequence[str], fraksi: float, seed: int) -> list[int]:
    """Mengambil indeks sampel per label sebesar fraksi tiap kelas dengan seed tetap, terurut."""
    df = pd.DataFrame({"label": list(label)})
    terpilih = []
    for _, grup in df.groupby("label", sort=True):
        n = max(1, round(len(grup) * fraksi)) if fraksi > 0 else 0
        terpilih.extend(grup.sample(n=min(n, len(grup)), random_state=seed).index.tolist())
    return sorted(terpilih)
