"""Tahap hasil: agregasi, uji Mann-Whitney, uji ketahanan, dan IPA dari kalimat berlabel; menulis berkas ke folder hasil."""

import argparse
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import BERKAS, LABEL, jalur
from src.galat import GalatPipeline
from src.logbook import catat
from src.storage import baca_csv, tulis_csv, wajib_ada

ASPEK_DINESERV = [aspek for aspek in LABEL["aspek"] if aspek != "lainnya"]
KUADRAN = {
    (True, False): "concentrate_here",
    (True, True): "keep_up_the_good_work",
    (False, False): "low_priority",
    (False, True): "possible_overkill",
}


def _benar(seri: pd.Series) -> pd.Series:
    return seri.astype(str) == "True"


def gabung_kalimat(berlabel: pd.DataFrame, bersih: pd.DataFrame) -> pd.DataFrame:
    """Menggabungkan label aspek dan sentimen dengan metadata kalimat dan memastikan jumlah barisnya sama dengan kalimat berlabel."""
    kolom = ["id_kalimat", "review_id", "place_id", "merek", "tipe", "rating", "objek_utama"]
    df = berlabel[["id_kalimat", "aspek", "sentimen"]].merge(bersih[kolom], on="id_kalimat", how="inner")
    if len(df) != len(berlabel):
        raise GalatPipeline("kalimat_berlabel.csv tidak cocok dengan kalimat_bersih.csv (id_kalimat berbeda).")
    return df


def agregasi_kalimat(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung jumlah sentimen per tipe dan aspek untuk aspek dineserv beserta persentasenya dalam tipe."""
    dineserv = df.loc[df["aspek"].isin(ASPEK_DINESERV)]
    tabel = pd.crosstab([dineserv["tipe"], dineserv["aspek"]], dineserv["sentimen"]).reindex(columns=LABEL["sentimen"], fill_value=0)
    tabel = tabel.rename(columns={k: f"n_{k}" for k in LABEL["sentimen"]}).reset_index()
    tabel["n_total"] = tabel[[f"n_{k}" for k in LABEL["sentimen"]]].sum(axis=1)
    total_tipe = tabel.groupby("tipe")["n_total"].transform("sum")
    tabel["persen_dalam_tipe"] = (tabel["n_total"] / total_tipe * 100).round(2)
    return tabel


def agregasi_merek(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung jumlah sentimen positif dan negatif per merek, tipe, dan aspek beserta proporsi positif P."""
    polar = df.loc[df["aspek"].isin(ASPEK_DINESERV) & df["sentimen"].isin(["positif", "negatif"])]
    tabel = pd.crosstab([polar["merek"], polar["tipe"], polar["aspek"]], polar["sentimen"]).reindex(columns=["positif", "negatif"], fill_value=0)
    tabel = tabel.rename(columns={"positif": "n_positif", "negatif": "n_negatif"}).reset_index()
    n = tabel["n_positif"] + tabel["n_negatif"]
    tabel["P"] = (tabel["n_positif"] / n).round(4)
    tabel["n_polar"] = n
    return tabel


def deskriptif(per_merek: pd.DataFrame, per_kalimat: pd.DataFrame) -> pd.DataFrame:
    """Menggabungkan statistik kalimat dengan median dan kuartil P per merek untuk setiap tipe dan aspek."""
    ringkas = per_merek.groupby(["tipe", "aspek"])["P"].agg(n_merek="count", median_P="median", q1_P=lambda seri: seri.quantile(0.25), q3_P=lambda seri: seri.quantile(0.75)).reset_index()
    hasil = per_kalimat[["tipe", "aspek", "n_total", "persen_dalam_tipe"]].merge(ringkas, on=["tipe", "aspek"], how="left")
    hasil["n_merek"] = hasil["n_merek"].fillna(0).astype(int)
    return hasil.round(4)


def data_polar(df: pd.DataFrame, aspek: str, kolom_kelompok: str, nilai_satu: str) -> pd.DataFrame:
    """Mengambil kalimat berpolaritas positif atau negatif untuk satu aspek dan menandai kelompok perbandingannya."""
    polar = df.loc[(df["aspek"] == aspek) & df["sentimen"].isin(["positif", "negatif"])].copy()
    polar["kelompok"] = (polar[kolom_kelompok] == nilai_satu).astype(int)
    polar["positif"] = (polar["sentimen"] == "positif").astype(int)
    return polar.sort_values("merek").reset_index(drop=True)


def uji_mann_whitney(data: pd.DataFrame) -> dict:
    """Menguji beda proporsi positif antara dua kelompok merek dengan Mann-Whitney U dan mengembalikan ringkasan statistiknya."""
    per_merek = data.groupby(["merek", "kelompok"])["positif"].mean().reset_index()
    x = per_merek.loc[per_merek["kelompok"] == 1, "positif"].to_numpy()
    y = per_merek.loc[per_merek["kelompok"] == 0, "positif"].to_numpy()
    hasil = {"n_kalimat": len(data), "n_merek_1": len(x), "n_merek_0": len(y), "median_P_1": math.nan, "median_P_0": math.nan, "q1_P_1": math.nan, "q3_P_1": math.nan, "q1_P_0": math.nan, "q3_P_0": math.nan, "U": math.nan, "p": math.nan, "rank_biserial": math.nan, "catatan": ""}
    if not len(x) or not len(y):
        hasil["catatan"] = "data tidak cukup"
        return hasil
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided", method="auto")
    hasil.update(
        {
            "median_P_1": round(float(np.median(x)), 4),
            "median_P_0": round(float(np.median(y)), 4),
            "q1_P_1": round(float(np.percentile(x, 25)), 4),
            "q3_P_1": round(float(np.percentile(x, 75)), 4),
            "q1_P_0": round(float(np.percentile(y, 25)), 4),
            "q3_P_0": round(float(np.percentile(y, 75)), 4),
            "U": float(u),
            "p": float(p),
            "rank_biserial": round(float(2 * u / (len(x) * len(y)) - 1), 4),
        }
    )
    return hasil


def holm(p: list[float]) -> list[float]:
    """Mengoreksi nilai p dengan metode Holm, dengan nilai yang tidak tersedia tetap NaN."""
    from statsmodels.stats.multitest import multipletests

    indeks = [i for i, nilai in enumerate(p) if pd.notna(nilai)]
    hasil = [math.nan] * len(p)
    if indeks:
        koreksi = multipletests([p[i] for i in indeks], method="holm")[1]
        for i, nilai in zip(indeks, koreksi):
            hasil[i] = float(nilai)
    return hasil


def _proporsi(data: pd.DataFrame, kelompok: int) -> float:
    bagian = data.loc[data["kelompok"] == kelompok, "positif"]
    return round(float(bagian.mean()), 4) if len(bagian) else math.nan


def uji_utama(df: pd.DataFrame, model_layak: bool, indikatif: dict[str, bool], min_merek: int) -> pd.DataFrame:
    """Menjalankan uji Mann-Whitney per aspek untuk perbandingan chain dan independen beserta koreksi Holm dan status ujinya."""
    baris = []
    for aspek in ASPEK_DINESERV:
        data = data_polar(df, aspek, "tipe", "chain")
        hasil = uji_mann_whitney(data)
        diuji = model_layak and hasil["n_merek_1"] >= min_merek and hasil["n_merek_0"] >= min_merek and pd.notna(hasil["p"])
        if not model_layak:
            status = "deskriptif: model tidak layak"
        elif not diuji:
            status = f"deskriptif: merek per tipe < {min_merek}" if pd.notna(hasil["p"]) else f"deskriptif: {hasil['catatan']}"
        else:
            status = "inferensial"
        baris.append(
            {
                "aspek": aspek,
                "indikatif": bool(indikatif.get(aspek, True)),
                "n_kalimat": hasil["n_kalimat"],
                "n_merek_chain": hasil["n_merek_1"],
                "n_merek_independen": hasil["n_merek_0"],
                "median_P_chain": hasil["median_P_1"],
                "median_P_independen": hasil["median_P_0"],
                "q1_P_chain": hasil["q1_P_1"],
                "q3_P_chain": hasil["q3_P_1"],
                "q1_P_independen": hasil["q1_P_0"],
                "q3_P_independen": hasil["q3_P_0"],
                "proporsi_positif_chain": _proporsi(data, 1),
                "proporsi_positif_independen": _proporsi(data, 0),
                "U": hasil["U"],
                "p": hasil["p"],
                "rank_biserial": hasil["rank_biserial"],
                "status": status,
                "diuji": diuji,
            }
        )
    tabel = pd.DataFrame(baris)
    tabel["p_holm"] = holm([p if d else math.nan for p, d in zip(tabel["p"], tabel["diuji"])])
    tabel["signifikan"] = tabel["p_holm"] < 0.05
    return tabel


def _baris_skenario(skenario: str, aspek: str, hasil: dict, acuan: float | None) -> dict:
    arah = math.nan if acuan is None or pd.isna(hasil["rank_biserial"]) or pd.isna(acuan) else (hasil["rank_biserial"] > 0) == (acuan > 0)
    return {
        "skenario": skenario,
        "aspek": aspek,
        "n_kalimat": hasil["n_kalimat"],
        "n_merek_1": hasil["n_merek_1"],
        "n_merek_0": hasil["n_merek_0"],
        "median_P_1": hasil["median_P_1"],
        "median_P_0": hasil["median_P_0"],
        "U": hasil["U"],
        "p": hasil["p"],
        "rank_biserial": hasil["rank_biserial"],
        "signifikan_mentah": bool(pd.notna(hasil["p"]) and hasil["p"] < 0.05),
        "arah_sama_utama": arah,
        "catatan": hasil["catatan"],
    }


def uji_ketahanan(df_semua: pd.DataFrame, aspek_layak: list[str], ambang: list[float]) -> pd.DataFrame:
    """Menjalankan uji Mann-Whitney pada skenario sensitivitas dan leave-one-out merek untuk setiap aspek yang layak."""
    utama = df_semua.loc[_benar(df_semua["objek_utama"])]
    skenario = [
        ("utama", utama, "tipe", "chain"),
        ("chain_luar_malang_raya", utama, "tipe_lokal", "chain"),
    ]
    for nilai in ambang:
        kolom = f"objek_{nilai}"
        if kolom in df_semua.columns:
            skenario.append((f"ambang_{nilai}", df_semua.loc[_benar(df_semua[kolom])], "tipe", "chain"))
    baris = []
    acuan = {}
    for nama, data_skenario, kolom_kelompok, nilai_satu in skenario:
        for aspek in aspek_layak:
            hasil = uji_mann_whitney(data_polar(data_skenario, aspek, kolom_kelompok, nilai_satu))
            if nama == "utama":
                acuan[aspek] = hasil["rank_biserial"]
            baris.append(_baris_skenario(nama, aspek, hasil, acuan.get(aspek)))
    for aspek in aspek_layak:
        data = data_polar(utama, aspek, "tipe", "chain")
        for merek in sorted(data["merek"].unique()):
            hasil = uji_mann_whitney(data.loc[data["merek"] != merek])
            baris.append(_baris_skenario(f"tanpa_merek:{merek}", aspek, hasil, acuan.get(aspek)))
    return pd.DataFrame(baris)


def kuadran(kepentingan: float, kinerja: float, garis_kepentingan: float, garis_kinerja: float) -> str:
    """Menentukan kuadran IPA dari kepentingan dan kinerja terhadap garis acuannya."""
    if pd.isna(kepentingan) or pd.isna(kinerja):
        return ""
    return KUADRAN[(kepentingan >= garis_kepentingan, kinerja >= garis_kinerja)]


def _frekuensi_merek(data: pd.DataFrame) -> pd.DataFrame:
    hitung = pd.crosstab(data["merek"], data["aspek"]).reindex(columns=ASPEK_DINESERV, fill_value=0)
    return hitung.div(data.groupby("merek").size(), axis=0)


def _proporsi_merek(data: pd.DataFrame) -> pd.DataFrame:
    polar = data.loc[data["sentimen"].isin(["positif", "negatif"])]
    positif = (polar["sentimen"] == "positif").groupby([polar["merek"], polar["aspek"]]).mean()
    return positif.unstack().reindex(columns=ASPEK_DINESERV)


def ipa(df: pd.DataFrame, indikatif: dict[str, bool]) -> pd.DataFrame:
    """Menghitung kinerja, kepentingan, dan kuadran IPA per tipe dan aspek, dari rerata merek maupun dari tingkat kalimat."""
    dineserv = df.loc[df["aspek"].isin(ASPEK_DINESERV)]
    baris = []
    for kelompok in LABEL["tipe"]:
        data = dineserv.loc[dineserv["tipe"] == kelompok]
        proporsi = _proporsi_merek(data)
        kepentingan = _frekuensi_merek(data).mean()
        kinerja = proporsi.mean()
        n_merek = proporsi.notna().sum()
        kepentingan_kalimat = data["aspek"].value_counts().reindex(ASPEK_DINESERV, fill_value=0) / len(data)
        polar = data.loc[data["sentimen"].isin(["positif", "negatif"])]
        kinerja_kalimat = (polar["sentimen"] == "positif").groupby(polar["aspek"]).mean().reindex(ASPEK_DINESERV)
        garis_kepentingan = kepentingan.mean()
        garis_kinerja = kinerja.mean()
        garis_kepentingan_kalimat = kepentingan_kalimat.mean()
        garis_kinerja_kalimat = kinerja_kalimat.mean()
        for aspek in ASPEK_DINESERV:
            baris.append(
                {
                    "kelompok": kelompok,
                    "aspek": aspek,
                    "indikatif": bool(indikatif.get(aspek, True)),
                    "kinerja": kinerja[aspek],
                    "kepentingan": kepentingan[aspek],
                    "garis_kinerja": garis_kinerja,
                    "garis_kepentingan": garis_kepentingan,
                    "kuadran": kuadran(kepentingan[aspek], kinerja[aspek], garis_kepentingan, garis_kinerja),
                    "n_merek": int(n_merek[aspek]),
                    "kinerja_kalimat": kinerja_kalimat[aspek],
                    "kepentingan_kalimat": kepentingan_kalimat[aspek],
                    "kuadran_kalimat": kuadran(kepentingan_kalimat[aspek], kinerja_kalimat[aspek], garis_kepentingan_kalimat, garis_kinerja_kalimat),
                }
            )
    return pd.DataFrame(baris).round(4)


def gambar_ipa(tabel: pd.DataFrame, folder) -> list:
    """Menyimpan grafik IPA per tipe sebagai PNG di folder hasil dan mengembalikan daftar berkasnya."""
    berkas = []
    for kelompok, data in tabel.groupby("kelompok"):
        data = data.dropna(subset=["kinerja", "kepentingan"])
        if data.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        layak = data.loc[~data["indikatif"]]
        indikatif = data.loc[data["indikatif"]]
        ax.scatter(layak["kinerja"], layak["kepentingan"], color="C0")
        ax.scatter(indikatif["kinerja"], indikatif["kepentingan"], facecolors="none", edgecolors="C0")
        for b in data.itertuples():
            label = f"{b.aspek} (indikatif)" if b.indikatif else b.aspek
            ax.annotate(label, (b.kinerja, b.kepentingan), textcoords="offset points", xytext=(4, 4))
        ax.axvline(data["garis_kinerja"].iloc[0], linestyle="--", color="grey")
        ax.axhline(data["garis_kepentingan"].iloc[0], linestyle="--", color="grey")
        ax.set_xlabel("Kinerja (rerata P per merek)")
        ax.set_ylabel("Kepentingan (frekuensi penyebutan)")
        ax.set_title(f"IPA {kelompok}")
        path = folder / f"ipa_{kelompok}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        berkas.append(path)
    return berkas


def _muat(cfg: dict) -> pd.DataFrame:
    path_berlabel = jalur(cfg, "kalimat_berlabel")
    path_bersih = jalur(cfg, "kalimat_bersih")
    wajib_ada((path_berlabel, "inferensi (notebook Colab)"), (path_bersih, "preprocessing"))
    return gabung_kalimat(baca_csv(path_berlabel), baca_csv(path_bersih))


def _kelayakan(cfg: dict) -> tuple[bool, dict[str, bool]]:
    """Mengembalikan status kelayakan kedua model dan penanda indikatif per aspek dari kelayakan_aspek.csv."""
    path = jalur(cfg, "kelayakan_aspek")
    wajib_ada((path, "kelayakan"))
    tabel = baca_csv(path)
    if "kedua_model_layak" not in tabel.columns:
        raise GalatPipeline("kelayakan_aspek.csv format lama; jalankan ulang: python main.py kelayakan")
    return bool(_benar(tabel["kedua_model_layak"]).all()), dict(zip(tabel["aspek"], _benar(tabel["indikatif"])))


def jalankan_agregasi(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kalimat_berlabel.csv dan kalimat_bersih.csv, lalu menulis agregasi_kalimat.csv, agregasi_merek.csv, dan deskriptif.csv di folder hasil."""
    df = _muat(cfg)
    utama = df.loc[_benar(df["objek_utama"])]
    folder = jalur(cfg, "hasil")
    per_kalimat = agregasi_kalimat(utama)
    per_merek = agregasi_merek(utama)
    ringkas = deskriptif(per_merek, per_kalimat)
    tulis_csv(per_kalimat, folder / "agregasi_kalimat.csv", boleh_timpa=True)
    tulis_csv(per_merek, folder / "agregasi_merek.csv", boleh_timpa=True)
    tulis_csv(ringkas, folder / "deskriptif.csv", boleh_timpa=True)
    print(f"Kalimat objek utama: {len(utama)}; lainnya dikeluarkan: {int((utama['aspek'] == 'lainnya').sum())}")
    print(ringkas.to_string(index=False))
    catat(cfg, "agregasi", f"{len(per_merek)} pasangan merek-aspek", len(utama), len(per_merek), f"{BERKAS['hasil']}/agregasi_merek.csv")


def jalankan_uji_beda(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kelayakan_aspek.csv, kalimat_berlabel.csv, dan kalimat_bersih.csv, lalu menulis uji_utama.csv di folder hasil."""
    model_layak, indikatif = _kelayakan(cfg)
    df = _muat(cfg)
    utama = df.loc[_benar(df["objek_utama"])]
    folder = jalur(cfg, "hasil")
    tabel_utama = uji_utama(utama, model_layak, indikatif, cfg["min_merek_per_kelompok"])
    tulis_csv(tabel_utama, folder / "uji_utama.csv", boleh_timpa=True)
    print(tabel_utama[["aspek", "indikatif", "status", "median_P_chain", "median_P_independen", "rank_biserial", "p", "p_holm", "signifikan"]].to_string(index=False))
    n_uji = int(tabel_utama["diuji"].sum())
    catat(cfg, "uji_beda", f"{n_uji} aspek diuji inferensial", len(tabel_utama), n_uji, f"{BERKAS['hasil']}/uji_utama.csv")


def jalankan_ketahanan(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kelayakan_aspek.csv, sensitivitas_objek.csv, tipe_merek.csv, dan data kalimat, lalu menulis uji_ketahanan.csv di folder hasil."""
    model_layak, indikatif = _kelayakan(cfg)
    if not model_layak:
        raise GalatPipeline("Model aspek atau sentimen tidak layak; uji ketahanan tidak dijalankan.")
    df = _muat(cfg)
    path_sensitivitas = jalur(cfg, "sensitivitas_objek")
    path_tipe = jalur(cfg, "tipe_merek")
    wajib_ada((path_sensitivitas, "sensitivitas"), (path_tipe, "tipe"))
    sensitivitas = baca_csv(path_sensitivitas)
    kolom_objek = [k for k in sensitivitas.columns if k.startswith("objek_") and k != "objek_utama"]
    tipe = baca_csv(path_tipe)[["merek", "tipe_lokal"]].drop_duplicates("merek")
    df = df.merge(sensitivitas[["place_id"] + kolom_objek], on="place_id", how="left").merge(tipe, on="merek", how="left")
    tabel = uji_ketahanan(df, ASPEK_DINESERV, cfg["ambang_sensitivitas"])
    tabel["indikatif"] = [bool(indikatif.get(aspek, True)) for aspek in tabel["aspek"]]
    tulis_csv(tabel, jalur(cfg, "hasil") / "uji_ketahanan.csv", boleh_timpa=True)
    loo = tabel.loc[tabel["skenario"].str.startswith("tanpa_merek:")]
    ringkas = loo.groupby("aspek").agg(r_min=("rank_biserial", "min"), r_maks=("rank_biserial", "max"), arah_berubah=("arah_sama_utama", lambda s: int((s == False).sum())))
    print(tabel.loc[~tabel["skenario"].str.startswith("tanpa_merek:"), ["skenario", "aspek", "rank_biserial", "p", "arah_sama_utama"]].to_string(index=False))
    print("Leave-one-out merek:")
    print(ringkas.to_string())
    catat(cfg, "ketahanan", f"{tabel['skenario'].nunique()} skenario", len(df), len(tabel), f"{BERKAS['hasil']}/uji_ketahanan.csv")


def jalankan_ipa(cfg: dict, args: argparse.Namespace) -> None:
    """Membaca kelayakan_aspek.csv dan data kalimat, lalu menulis ipa.csv dan grafik IPA di folder hasil."""
    model_layak, indikatif = _kelayakan(cfg)
    if not model_layak:
        raise GalatPipeline("Model aspek atau sentimen tidak layak; IPA tidak dijalankan.")
    df = _muat(cfg)
    utama = df.loc[_benar(df["objek_utama"])]
    tabel = ipa(utama, indikatif)
    folder = jalur(cfg, "hasil")
    tulis_csv(tabel, folder / "ipa.csv", boleh_timpa=True)
    gambar = gambar_ipa(tabel, folder)
    n_indikatif = sum(bool(indikatif.get(a, True)) for a in ASPEK_DINESERV)
    print(tabel[["kelompok", "aspek", "indikatif", "kinerja", "kepentingan", "kuadran"]].to_string(index=False))
    print(f"Gambar: {', '.join(p.name for p in gambar)}")
    catat(cfg, "ipa", f"{len(ASPEK_DINESERV)} aspek dipetakan, {n_indikatif} indikatif", len(utama), len(tabel), f"{BERKAS['hasil']}/ipa.csv")
