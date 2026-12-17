"""Tahap analisis isi: deteksi bahasa, terjemahan, penandaan kata kunci, validasi kata kunci, objek penelitian, dan sensitivitas.
Perintah: cek_bahasa, ekspor_terjemahan, impor_terjemahan, analisis, validasi_kata_kunci, objek, sensitivitas."""

import argparse
import math

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

from src.config import BERKAS, LABEL, jalur
from src.galat import GalatPipeline, daftar_contoh
from src.logbook import catat
from src.parsing import cocokkan_kata_kunci
from src.storage import baca_csv, baca_xlsx, pastikan_isian, tulis_csv, tulis_xlsx, wajib_ada

BAHASA_CEK_MANUAL = ["en", "jv"]
KOLOM_CEK_BAHASA = [
    "review_id",
    "place_id",
    "teks",
    "bahasa_mesin",
    "prob_bahasa",
    "perlu_cek_manual",
    "sampel_validasi",
    "bahasa_manual",
]
KOLOM_TERJEMAHAN = ["review_id", "bahasa_akhir", "teks", "teks_mt", "teks_terjemahan", "disunting"]
KOLOM_BAHASA_ULASAN = [
    "review_id",
    "place_id",
    "bahasa_mesin",
    "prob_bahasa",
    "perlu_cek_manual",
    "sampel_validasi",
    "bahasa_akhir",
    "berubah_label",
    "diterjemahkan",
    "disunting",
    "layak",
    "teks_asli",
    "teks_analisis",
]
KOLOM_PENANDA = [
    "review_id",
    "place_id",
    "diterjemahkan",
    "kata_kuat",
    "kata_lemah",
    "kuat",
    "lemah",
    "versi_kata_kunci",
]
KOLOM_REKAP = ["place_id", "nama", "n_ulasan_layak", "n_kuat", "prop_kuat", "n_diterjemahkan"]
KOLOM_SAMPEL = ["review_id", "strata"]
KOLOM_VALIDASI = ["kelompok", "metrik", "nilai", "n_sampel", "ci_bawah", "ci_atas"]
KOLOM_OBJEK = ["place_id", "nama", "merek", "tipe","n_ulasan_layak", "n_kuat", "prop_kuat", "n_diterjemahkan", "objek", "alasan_keluar"]


def label_fasttext(label: str) -> str:
    """Mengembalikan kode bahasa dari label fastText tanpa prefiks __label__."""
    return label.removeprefix("__label__")


def deteksi_bahasa(model, daftar_teks: list[str]) -> list[tuple[str, float]]:
    """Mengembalikan pasangan (kode bahasa, probabilitas) untuk tiap teks menggunakan model fastText."""
    if not daftar_teks:
        return []
    labels, probs = model.predict([teks.replace("\n", " ") for teks in daftar_teks], k=1)
    return [(label_fasttext(label[0]), float(prob[0])) for label, prob in zip(labels, probs)]


def susun_cek_bahasa(ulasan_df: pd.DataFrame, hasil: list[tuple[str, float]], n_sampel: int, seed: int) -> pd.DataFrame:
    """Menyusun tabel cek bahasa berisi hasil deteksi, penanda cek manual, dan sampel validasi acak."""
    df = ulasan_df.reset_index(drop=True).copy()
    df["bahasa_mesin"] = [bahasa for bahasa, _ in hasil]
    df["prob_bahasa"] = [round(prob, 4) for _, prob in hasil]
    tanpa_latin = ~df["teks"].astype(str).str.contains(r"[A-Za-z]")
    df["perlu_cek_manual"] = df["bahasa_mesin"].isin(BAHASA_CEK_MANUAL) | tanpa_latin
    otomatis = df.index[~df["perlu_cek_manual"]]
    terpilih = pd.Series(otomatis).sample(n=min(n_sampel, len(otomatis)), random_state=seed)
    df["sampel_validasi"] = df.index.isin(terpilih)
    df["bahasa_manual"] = ""
    return df[KOLOM_CEK_BAHASA]


def tentukan_bahasa_akhir(cek_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Menentukan bahasa akhir tiap ulasan dari bahasa_manual dan mengembalikan daftar masalah isian."""
    df = cek_df.copy()
    wajib = (df["perlu_cek_manual"].astype(str) == "True") | (df["sampel_validasi"].astype(str) == "True")
    manual = df["bahasa_manual"].fillna("")
    masalah = []
    belum_diisi = df.loc[wajib & (manual == ""), "review_id"]
    if not belum_diisi.empty:
        masalah.append(f"{len(belum_diisi)} baris wajib diisi bahasa_manual: {daftar_contoh(belum_diisi)}")
    tidak_valid = df.loc[(manual != "") & ~manual.isin(LABEL["bahasa_manual"]), "review_id"]
    if not tidak_valid.empty:
        masalah.append(
            f"{len(tidak_valid)} baris bahasa_manual tidak valid {LABEL['bahasa_manual']}: {daftar_contoh(tidak_valid)}"
        )
    label_mesin = df["bahasa_mesin"].replace({"jv": "jw"})
    df["bahasa_akhir"] = manual.where(manual != "", "id")
    df["berubah_label"] = wajib & (manual != "") & (manual != label_mesin)
    return df, masalah


def ringkas_validasi_bahasa(akhir_df: pd.DataFrame) -> dict:
    """Menghitung jumlah dan proporsi bahasa salah pada sampel validasi beserta selang kepercayaan Wilson."""
    sampel = akhir_df.loc[akhir_df["sampel_validasi"].astype(str) == "True"]
    n = len(sampel)
    if n == 0:
        return {"n": 0, "n_salah": 0, "proporsi_salah": 0.0, "ci_bawah": 0.0, "ci_atas": 0.0}
    n_salah = int((sampel["bahasa_akhir"] != "id").sum())
    ci_bawah, ci_atas = proportion_confint(n_salah, n, alpha=0.05, method="wilson")
    return {"n": n, "n_salah": n_salah, "proporsi_salah": n_salah / n, "ci_bawah": ci_bawah, "ci_atas": ci_atas}


def susun_terjemahan(akhir_df: pd.DataFrame) -> pd.DataFrame:
    """Menyusun tabel terjemahan untuk ulasan berbahasa asing beserta kolom isian yang masih kosong."""
    terpilih = akhir_df.loc[akhir_df["bahasa_akhir"].isin(LABEL["bahasa_terjemahan"]), ["review_id", "bahasa_akhir", "teks"]]
    return terpilih.reset_index(drop=True).assign(teks_mt="", teks_terjemahan="", disunting="")[KOLOM_TERJEMAHAN]


def validasi_terjemahan(terj_df: pd.DataFrame, seharusnya_ids) -> list[str]:
    """Memeriksa isi terjemahan terhadap daftar review_id yang seharusnya dan mengembalikan daftar masalah."""
    masalah = []
    seharusnya = set(seharusnya_ids)
    ada = set(terj_df["review_id"])
    kurang = seharusnya - ada
    lebih = ada - seharusnya
    if kurang:
        masalah.append(f"{len(kurang)} review_id belum ada di terjemahan.csv: {daftar_contoh(sorted(kurang))}")
    if lebih:
        masalah.append(f"{len(lebih)} review_id tidak seharusnya ada di terjemahan.csv: {daftar_contoh(sorted(lebih))}")
    kosong = terj_df.loc[terj_df["teks_terjemahan"].str.strip() == "", "review_id"]
    if not kosong.empty:
        masalah.append(f"{len(kosong)} baris teks_terjemahan kosong: {daftar_contoh(kosong)}")
    tidak_valid = terj_df.loc[~terj_df["disunting"].isin(LABEL["disunting"]), "review_id"]
    if not tidak_valid.empty:
        masalah.append(f"{len(tidak_valid)} baris disunting harus salah satu dari {LABEL['disunting']}: {daftar_contoh(tidak_valid)}")
    return masalah


def susun_bahasa_ulasan(akhir_df: pd.DataFrame, terj_df: pd.DataFrame) -> pd.DataFrame:
    """Menggabungkan bahasa akhir dan hasil terjemahan menjadi tabel bahasa ulasan beserta status layak."""
    df = akhir_df.copy()
    terjemahan = terj_df.set_index("review_id")
    df["diterjemahkan"] = df["bahasa_akhir"].isin(LABEL["bahasa_terjemahan"])
    df["teks_terjemahan"] = df["review_id"].map(terjemahan["teks_terjemahan"]).fillna("")
    df["disunting"] = df["review_id"].map(terjemahan["disunting"]).fillna("")
    df["layak"] = df["bahasa_akhir"].isin(LABEL["bahasa_layak"])
    df["teks_asli"] = df["teks"]
    df["teks_analisis"] = df["teks_terjemahan"].where(df["diterjemahkan"], df["teks"])
    return df[KOLOM_BAHASA_ULASAN]


def tandai_kata_kunci(bahasa_df: pd.DataFrame, kuat: list[str], lemah: list[str], versi: str) -> pd.DataFrame:
    """Menandai ulasan layak dengan kata kunci kuat dan lemah yang cocok, disertai versi kata kunci."""
    layak = bahasa_df.loc[bahasa_df["layak"].astype(str) == "True"].copy()
    layak["kata_kuat"] = [";".join(cocokkan_kata_kunci(teks, kuat)) for teks in layak["teks_analisis"]]
    layak["kata_lemah"] = [";".join(cocokkan_kata_kunci(teks, lemah)) for teks in layak["teks_analisis"]]
    layak["kuat"] = layak["kata_kuat"] != ""
    layak["lemah"] = layak["kata_lemah"] != ""
    layak["versi_kata_kunci"] = versi
    return layak[KOLOM_PENANDA].reset_index(drop=True)


def rekap_per_gerai(penanda_df: pd.DataFrame, gerai_df: pd.DataFrame, tanpa_terjemahan: bool = False) -> pd.DataFrame:
    """Merekap jumlah ulasan layak, ulasan kuat, dan ulasan diterjemahkan serta proporsi kuat per gerai."""
    df = penanda_df
    if tanpa_terjemahan:
        df = df.loc[df["diterjemahkan"].astype(str) != "True"]
    agregat = (
        df.assign(
            kuat_bool=df["kuat"].astype(str) == "True",
            diterjemahkan_bool=df["diterjemahkan"].astype(str) == "True",
        )
        .groupby("place_id")
        .agg(
            n_ulasan_layak=("review_id", "size"),
            n_kuat=("kuat_bool", "sum"),
            n_diterjemahkan=("diterjemahkan_bool", "sum"),
        )
        .reset_index()
    )
    rekap = gerai_df[["place_id", "nama"]].drop_duplicates("place_id").merge(agregat, on="place_id", how="left")
    rekap[["n_ulasan_layak", "n_kuat", "n_diterjemahkan"]] = rekap[["n_ulasan_layak", "n_kuat", "n_diterjemahkan"]].fillna(0).astype(int)
    rekap["prop_kuat"] = [round(kuat / n, 4) if n else 0.0 for kuat, n in zip(rekap["n_kuat"], rekap["n_ulasan_layak"])]
    return rekap.sort_values(["nama", "place_id"]).reset_index(drop=True)[KOLOM_REKAP]


def ambil_sampel_validasi(penanda_df: pd.DataFrame, ukuran: int, seed: int, kecualikan: set) -> pd.DataFrame:
    """Mengambil sampel berimbang dari ulasan kuat dan tanpa kata kuat, tanpa review_id yang dikecualikan."""
    tersedia = penanda_df.loc[~penanda_df["review_id"].isin(list(kecualikan))]
    kuat = tersedia.loc[tersedia["kuat"].astype(str) == "True"]
    tanpa = tersedia.loc[tersedia["kuat"].astype(str) != "True"]
    n_kuat = math.ceil(ukuran / 2)
    n_tanpa = ukuran - n_kuat
    sampel = pd.concat(
        [_ambil_strata(kuat, n_kuat, "kuat", seed), _ambil_strata(tanpa, n_tanpa, "tanpa", seed)]
    )
    return sampel.sample(frac=1, random_state=seed).reset_index(drop=True)


def _ambil_strata(pool: pd.DataFrame, n: int, strata: str, seed: int) -> pd.DataFrame:
    return pool.sample(n=min(n, len(pool)), random_state=seed).assign(strata=strata)[KOLOM_SAMPEL]


def susun_daftar_kata_kunci(kuat: list[str], lemah: list[str]) -> pd.DataFrame:
    """Menyusun tabel daftar kata kunci dengan kolom jenis (kuat/lemah) dan kata."""
    baris = [("kuat", kata) for kata in kuat] + [("lemah", kata) for kata in lemah]
    return pd.DataFrame(baris, columns=["jenis", "kata"])


def hitung_validasi(lembar_df: pd.DataFrame, kunci_df: pd.DataFrame, n_pop_kuat: int, n_pop_tanpa: int) -> pd.DataFrame:
    """Menghitung presisi, NPV, recall, dan akurasi beserta selang kepercayaan dari lembar validasi terhadap kunci."""
    masalah = []
    lembar_ids = set(lembar_df["review_id"])
    kunci_ids = set(kunci_df["review_id"])
    if lembar_ids - kunci_ids:
        masalah.append(f"{len(lembar_ids - kunci_ids)} review_id di lembar tidak ada di kunci: {daftar_contoh(sorted(lembar_ids - kunci_ids))}")
    if kunci_ids - lembar_ids:
        masalah.append(f"{len(kunci_ids - lembar_ids)} review_id di kunci belum ada di lembar: {daftar_contoh(sorted(kunci_ids - lembar_ids))}")
    tidak_valid = lembar_df.loc[~lembar_df["benar_ruang_belajar"].isin(LABEL["benar_ruang_belajar"]), "review_id"]
    if not tidak_valid.empty:
        masalah.append(
            f"{len(tidak_valid)} baris benar_ruang_belajar harus salah satu dari {LABEL['benar_ruang_belajar']}: {daftar_contoh(tidak_valid)}"
        )
    if masalah:
        raise GalatPipeline("Lembar validasi belum valid:\n- " + "\n- ".join(masalah[:10]))
    gabung = kunci_df[["review_id", "strata"]].merge(lembar_df[["review_id", "benar_ruang_belajar"]], on="review_id")
    baris = []
    presisi = _tambah_proporsi(baris, "semua", "presisi", gabung.loc[gabung["strata"] == "kuat"], "ya")
    npv = _tambah_proporsi(baris, "semua", "npv", gabung.loc[gabung["strata"] == "tanpa"], "tidak")
    _tambah_agregat(baris, "semua", presisi, npv, n_pop_kuat, n_pop_tanpa, len(gabung))
    return pd.DataFrame(baris, columns=KOLOM_VALIDASI)


def _tambah_proporsi(baris: list[dict], kelompok: str, metrik: str, stratum: pd.DataFrame, jawaban: str) -> float:
    if stratum.empty:
        return math.nan
    sukses = int((stratum["benar_ruang_belajar"] == jawaban).sum())
    n = len(stratum)
    proporsi = sukses / n
    bawah, atas = proportion_confint(sukses, n, method="wilson")
    baris.append(
        {
            "kelompok": kelompok,
            "metrik": metrik,
            "nilai": round(proporsi, 4),
            "n_sampel": n,
            "ci_bawah": round(bawah, 4),
            "ci_atas": round(atas, 4),
        }
    )
    return proporsi


def _tambah_agregat(
    baris: list[dict], kelompok: str, presisi: float, npv: float, n_pop_kuat: int, n_pop_tanpa: int, n_sampel: int
) -> None:
    pembilang_kuat = presisi * n_pop_kuat
    penyebut_recall = pembilang_kuat + (1 - npv) * n_pop_tanpa
    recall = pembilang_kuat / penyebut_recall if penyebut_recall else math.nan
    akurasi = (pembilang_kuat + npv * n_pop_tanpa) / (n_pop_kuat + n_pop_tanpa) if n_pop_kuat + n_pop_tanpa else math.nan
    for metrik, nilai in (("recall", recall), ("akurasi", akurasi)):
        baris.append(
            {
                "kelompok": kelompok,
                "metrik": metrik,
                "nilai": round(nilai, 4),
                "n_sampel": n_sampel,
                "ci_bawah": "",
                "ci_atas": "",
            }
        )


def dengan_merek_tipe(rekap_df: pd.DataFrame, merek_df: pd.DataFrame, tipe_df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan kolom merek dan tipe ke tabel rekap per gerai."""
    hasil = rekap_df.merge(merek_df[["place_id", "merek"]], on="place_id", how="left")
    hasil = hasil.merge(tipe_df[["merek", "tipe"]], on="merek", how="left")
    hasil[["merek", "tipe"]] = hasil[["merek", "tipe"]].fillna("")
    awal = ["place_id", "nama", "merek", "tipe"]
    return hasil[awal + [kolom for kolom in rekap_df.columns if kolom not in awal]]


def calon_objek(rekap_df: pd.DataFrame, min_ulasan: int, ambang_terendah: float) -> list[str]:
    """Mengembalikan daftar place_id yang memenuhi jumlah ulasan minimum dan proporsi kuat minimum."""
    n_layak = pd.to_numeric(rekap_df["n_ulasan_layak"])
    prop = pd.to_numeric(rekap_df["prop_kuat"])
    return sorted(rekap_df.loc[(n_layak >= min_ulasan) & (prop >= ambang_terendah), "place_id"])


def muat_calon_gerai(cfg: dict) -> set[str]:
    """Memuat rekap gerai dan hasil validasi kata kunci, lalu mengembalikan himpunan place_id calon objek."""
    path_rekap = jalur(cfg, "rekap_gerai")
    path_hasil = jalur(cfg, "validasi") / f"hasil_validasi_{cfg['versi_kata_kunci']}.csv"
    wajib_ada((path_rekap, "analisis"), (path_hasil, "validasi_kata_kunci"))
    ambang_terendah = min([cfg["ambang_proporsi"], *cfg["ambang_sensitivitas"]])
    return set(calon_objek(baca_csv(path_rekap), cfg["min_ulasan_id"], ambang_terendah))


def tentukan_objek(rekap_df: pd.DataFrame, min_ulasan: int, ambang: float) -> pd.DataFrame:
    """Menandai setiap gerai sebagai objek atau bukan beserta alasan keluarnya."""
    hasil = rekap_df.copy()
    n_layak = pd.to_numeric(hasil["n_ulasan_layak"])
    prop = pd.to_numeric(hasil["prop_kuat"])
    alasan = []
    for n, p, tipe in zip(n_layak, prop, hasil["tipe"]):
        gagal = [keterangan for keterangan, kena in ((f"n_ulasan_layak < {min_ulasan}", n < min_ulasan), (f"prop_kuat < {ambang}", p < ambang)) if kena]
        if not gagal and tipe not in LABEL["tipe"]:
            gagal.append("tipe kosong")
        alasan.append("; ".join(gagal))
    hasil["n_ulasan_layak"] = n_layak
    hasil["prop_kuat"] = prop
    hasil["objek"] = [keterangan == "" for keterangan in alasan]
    hasil["alasan_keluar"] = alasan
    return hasil


def susun_sensitivitas(
    penanda_df: pd.DataFrame,
    gerai_df: pd.DataFrame,
    merek_df: pd.DataFrame,
    tipe_df: pd.DataFrame,
    min_ulasan: int,
    ambang_utama: float,
    daftar_ambang: list[float],
) -> pd.DataFrame:
    """Menyusun tabel status objek tiap gerai pada setiap ambang dan skenario tanpa terjemahan."""
    rekap = dengan_merek_tipe(rekap_per_gerai(penanda_df, gerai_df), merek_df, tipe_df)
    utama = tentukan_objek(rekap, min_ulasan, ambang_utama)
    hasil = utama[["place_id", "nama", "merek", "tipe"]].copy()
    hasil["objek_utama"] = utama["objek"]
    for ambang in daftar_ambang:
        hasil[f"objek_{ambang}"] = tentukan_objek(rekap, min_ulasan, ambang)["objek"]
    rekap_tanpa = dengan_merek_tipe(rekap_per_gerai(penanda_df, gerai_df, tanpa_terjemahan=True), merek_df, tipe_df)
    hasil["objek_tanpa_terjemahan"] = tentukan_objek(rekap_tanpa, min_ulasan, ambang_utama)["objek"]
    kolom_skenario = [f"objek_{ambang}" for ambang in daftar_ambang] + ["objek_tanpa_terjemahan"]
    hasil["berubah"] = hasil[kolom_skenario].ne(hasil["objek_utama"], axis=0).any(axis=1)
    return hasil


def _pastikan_satu_versi(penanda: pd.DataFrame, versi: str) -> None:
    if set(penanda["versi_kata_kunci"]) != {versi}:
        raise GalatPipeline("penanda_ulasan.csv memakai versi kata kunci lain; jalankan analisis lagi.")


def jalankan_cek_bahasa(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah cek_bahasa: membaca ulasan mentah, mendeteksi bahasa, dan menulis lembar cek bahasa xlsx."""
    path_ulasan = jalur(cfg, "ulasan_mentah")
    wajib_ada((path_ulasan, "gabung"))
    path_model = jalur(cfg, "sumber_bahasa") / cfg["model_deteksi_bahasa"]
    if not path_model.exists():
        raise GalatPipeline(f"Model {path_model} belum ada. Unduh lid.176.bin dari situs resmi fastText (lihat README.md).")
    import fasttext

    model = fasttext.load_model(str(path_model))
    ulasan = baca_csv(path_ulasan)
    kosong = ulasan["teks"] == ""
    print(f"{int(kosong.sum())} ulasan tanpa teks dibuang.")
    ulasan = ulasan.loc[~kosong].reset_index(drop=True)
    hasil = deteksi_bahasa(model, ulasan["teks"].tolist())
    cek = susun_cek_bahasa(ulasan, hasil, cfg["n_sampel_validasi_bahasa"], cfg["seed"])
    wajib = cek["perlu_cek_manual"] | cek["sampel_validasi"]
    cek = cek.loc[wajib.sort_values(ascending=False, kind="stable").index]
    tulis_xlsx(cek, jalur(cfg, "cek_bahasa"), pilihan={"bahasa_manual": LABEL["bahasa_manual"]})
    n_cek = int(cek["perlu_cek_manual"].sum())
    n_sampel = int(cek["sampel_validasi"].sum())
    print(cek["bahasa_mesin"].value_counts().to_string())
    print(f"Cek manual: {n_cek}; sampel validasi: {n_sampel}; dari {len(cek)} ulasan.")
    print(
        "Isi bahasa_manual (id/en/jw/lainnya) pada baris perlu_cek_manual atau sampel_validasi = True. "
        "Campur kode dominan Indonesia = id."
    )
    catat(cfg, "cek_bahasa", f"cek manual {n_cek}, sampel {n_sampel}", len(ulasan), len(cek), BERKAS["cek_bahasa"])


def jalankan_ekspor_terjemahan(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah ekspor_terjemahan: membaca lembar cek bahasa dan menulis terjemahan.csv untuk diisi."""
    path_cek = jalur(cfg, "cek_bahasa")
    wajib_ada((path_cek, "cek_bahasa"))
    akhir, masalah = tentukan_bahasa_akhir(baca_xlsx(path_cek))
    if masalah:
        raise GalatPipeline(f"{BERKAS['cek_bahasa']} belum lengkap:\n- " + "\n- ".join(masalah[:10]))
    terjemahan = susun_terjemahan(akhir)
    tulis_csv(terjemahan, jalur(cfg, "terjemahan"))
    print(terjemahan["bahasa_akhir"].value_counts().to_string())
    print(
        f"Isi teks_terjemahan dan disunting (ya/tidak) di {BERKAS['terjemahan']}, lalu jalankan impor_terjemahan."
    )
    catat(cfg, "ekspor_terjemahan", f"{len(terjemahan)} ulasan diterjemahkan", len(akhir), len(terjemahan), BERKAS["terjemahan"])


def jalankan_impor_terjemahan(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah impor_terjemahan: membaca lembar cek bahasa dan terjemahan.csv, lalu menulis bahasa_ulasan.csv."""
    path_cek = jalur(cfg, "cek_bahasa")
    path_terjemahan = jalur(cfg, "terjemahan")
    wajib_ada((path_cek, "cek_bahasa"), (path_terjemahan, "ekspor_terjemahan"))
    akhir, masalah = tentukan_bahasa_akhir(baca_xlsx(path_cek))
    if masalah:
        raise GalatPipeline(f"{BERKAS['cek_bahasa']} belum lengkap:\n- " + "\n- ".join(masalah[:10]))
    terjemahan = baca_csv(path_terjemahan)
    seharusnya = akhir.loc[akhir["bahasa_akhir"].isin(LABEL["bahasa_terjemahan"]), "review_id"]
    masalah = validasi_terjemahan(terjemahan, seharusnya)
    if masalah:
        raise GalatPipeline("terjemahan.csv belum valid:\n- " + "\n- ".join(masalah[:10]))
    hasil = susun_bahasa_ulasan(akhir, terjemahan)
    tulis_csv(hasil, jalur(cfg, "bahasa_ulasan"))
    n_disunting = int((terjemahan["disunting"] == "ya").sum())
    persen = n_disunting / len(terjemahan) * 100 if len(terjemahan) else 0.0
    v = ringkas_validasi_bahasa(akhir)
    print(akhir["bahasa_mesin"].value_counts().to_string())
    print(f"berubah_label: {int(akhir['berubah_label'].sum())}")
    print(akhir["bahasa_akhir"].value_counts().to_string())
    print(f"disunting ya: {n_disunting} dari {len(terjemahan)} baris terjemahan ({persen:.1f}%)")
    print(f"layak: {int(hasil['layak'].sum())} dari {len(hasil)} ulasan")
    print(
        f"Validasi otomatis: salah {v['n_salah']} dari {v['n']} sampel "
        f"({v['proporsi_salah']:.1%}, CI 95% {v['ci_bawah']:.1%}–{v['ci_atas']:.1%})"
    )
    catat(
        cfg,
        "impor_terjemahan",
        f"layak {int(hasil['layak'].sum())}, salah otomatis {v['n_salah']}/{v['n']}",
        len(akhir),
        len(hasil),
        BERKAS["bahasa_ulasan"],
    )


def jalankan_analisis(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah analisis: membaca bahasa ulasan dan daftar gerai, lalu menulis penanda ulasan dan rekap gerai."""
    path_bahasa = jalur(cfg, "bahasa_ulasan")
    path_gerai = jalur(cfg, "daftar_gerai")
    wajib_ada((path_bahasa, "impor_terjemahan"), (path_gerai, "daftar_gerai"))
    versi = cfg["versi_kata_kunci"]
    penanda = tandai_kata_kunci(baca_csv(path_bahasa), cfg["kata_kunci"]["kuat"], cfg["kata_kunci"]["lemah"], versi)
    rekap = rekap_per_gerai(penanda, baca_csv(path_gerai))
    tulis_csv(penanda, jalur(cfg, "penanda_ulasan"), boleh_timpa=True)
    tulis_csv(rekap, jalur(cfg, "rekap_gerai"), boleh_timpa=True)
    n_kuat = int(penanda["kuat"].sum())
    print(f"Versi kata kunci: {versi}")
    print(f"Ulasan layak: {len(penanda)}; kuat: {n_kuat}")
    print(rekap.to_string(index=False))
    catat(cfg, "analisis", f"versi {versi}, kuat {n_kuat}", len(penanda), n_kuat, BERKAS["penanda_ulasan"])


def jalankan_validasi_kata_kunci(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah validasi_kata_kunci: membuat kunci dan lembar sampel bila belum ada, lalu menulis hasil validasi dan daftar kata kunci."""
    versi = cfg["versi_kata_kunci"]
    folder = jalur(cfg, "validasi")
    lembar = folder / f"sampel_validasi_{versi}.xlsx"
    kunci = folder / f"kunci_validasi_{versi}.csv"
    hasil = folder / f"hasil_validasi_{versi}.csv"
    daftar = folder / f"kata_kunci_{versi}.csv"
    wajib_ada((jalur(cfg, "penanda_ulasan"), "analisis"), (jalur(cfg, "bahasa_ulasan"), "impor_terjemahan"))
    penanda = baca_csv(jalur(cfg, "penanda_ulasan"))
    _pastikan_satu_versi(penanda, versi)
    if hasil.exists():
        raise GalatPipeline(f"{hasil} sudah ada dan tidak ditimpa. Pindahkan ke arsip_<keterangan>_<tanggal>/ lalu jalankan lagi.")
    if not kunci.exists():
        sebelumnya = sorted(folder.glob("kunci_validasi_*.csv"))
        if len(sebelumnya) >= cfg["maks_putaran_validasi"]:
            raise GalatPipeline("Putaran validasi maksimum tercapai.")
        kecualikan = set()
        for berkas in sebelumnya:
            kecualikan.update(baca_csv(berkas)["review_id"])
        sampel = ambil_sampel_validasi(penanda, cfg["ukuran_sampel_validasi"], cfg["seed"], kecualikan)
        tulis_csv(sampel, kunci)
    kunci_df = baca_csv(kunci)
    bahasa = baca_csv(jalur(cfg, "bahasa_ulasan"))
    template = kunci_df[["review_id"]].merge(bahasa[["review_id", "teks_analisis"]], on="review_id", how="left")
    template["benar_ruang_belajar"] = ""
    template["catatan"] = ""
    isi = pastikan_isian(
        lembar,
        template,
        "Isi benar_ruang_belajar (ya/tidak).",
        pilihan={"benar_ruang_belajar": LABEL["benar_ruang_belajar"]},
    )
    n_pop_kuat = int((penanda["kuat"] == "True").sum())
    n_pop_tanpa = len(penanda) - n_pop_kuat
    tabel = hitung_validasi(isi, kunci_df, n_pop_kuat, n_pop_tanpa)
    tulis_csv(susun_daftar_kata_kunci(cfg["kata_kunci"]["kuat"], cfg["kata_kunci"]["lemah"]), daftar, boleh_timpa=True)
    print(f"Daftar kata kunci {versi}: {daftar.name}")
    tulis_csv(tabel, hasil)
    print(tabel.to_string(index=False))
    print(
        "Bila ada kesalahan sistematis: revisi kata_kunci, naikkan versi_kata_kunci di config.yaml, "
        "jalankan analisis lalu validasi_kata_kunci lagi (maks. 2 putaran)."
    )
    n_ya = int((isi["benar_ruang_belajar"] == "ya").sum())
    catat(cfg, "validasi_kata_kunci", f"versi {versi}, sampel {len(kunci_df)}", len(kunci_df), n_ya, BERKAS["validasi"])


def jalankan_objek(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah objek: membaca rekap gerai, penanda ulasan, hasil validasi, merek, dan tipe, lalu menulis objek penelitian CSV."""
    versi = cfg["versi_kata_kunci"]
    path_rekap = jalur(cfg, "rekap_gerai")
    path_penanda = jalur(cfg, "penanda_ulasan")
    path_hasil = jalur(cfg, "validasi") / f"hasil_validasi_{versi}.csv"
    path_merek = jalur(cfg, "merek_toko")
    path_tipe = jalur(cfg, "tipe_merek")
    wajib_ada(
        (path_rekap, "analisis"),
        (path_penanda, "analisis"),
        (path_hasil, "validasi_kata_kunci"),
        (path_merek, "merek_final"),
        (path_tipe, "tipe"),
    )
    _pastikan_satu_versi(baca_csv(path_penanda), versi)
    rekap = dengan_merek_tipe(baca_csv(path_rekap), baca_csv(path_merek), baca_csv(path_tipe))
    objek = tentukan_objek(rekap, cfg["min_ulasan_id"], cfg["ambang_proporsi"])
    tulis_csv(objek, jalur(cfg, "objek_penelitian"))
    for tipe in LABEL["tipe"]:
        terpilih = objek.loc[(objek["tipe"] == tipe) & objek["objek"]]
        n_merek = terpilih["merek"].nunique()
        print(f"{tipe}: {len(terpilih)} gerai objek dari {n_merek} merek")
        if n_merek < cfg["min_merek_per_kelompok"]:
            print(f"PERINGATAN: {tipe} hanya {n_merek} merek (< {cfg['min_merek_per_kelompok']}); uji tingkat merek tidak dijalankan.")
        if terpilih.empty:
            print(f"GERBANG GAGAL: kelompok {tipe} tanpa objek; konsultasikan pembimbing")
    n_objek = int(objek["objek"].sum())
    catat(cfg, "objek", f"objek {n_objek} dari {len(objek)} gerai", len(objek), n_objek, BERKAS["objek_penelitian"])


def jalankan_sensitivitas(cfg: dict, args: argparse.Namespace) -> None:
    """Perintah sensitivitas: membaca objek, penanda ulasan, gerai, merek, dan tipe, lalu menulis sensitivitas_objek.csv."""
    path_objek = jalur(cfg, "objek_penelitian")
    path_penanda = jalur(cfg, "penanda_ulasan")
    path_gerai = jalur(cfg, "daftar_gerai")
    path_merek = jalur(cfg, "merek_toko")
    path_tipe = jalur(cfg, "tipe_merek")
    wajib_ada(
        (path_objek, "objek"),
        (path_penanda, "analisis"),
        (path_gerai, "daftar_gerai"),
        (path_merek, "merek_final"),
        (path_tipe, "tipe"),
    )
    hasil = susun_sensitivitas(
        baca_csv(path_penanda),
        baca_csv(path_gerai),
        baca_csv(path_merek),
        baca_csv(path_tipe),
        cfg["min_ulasan_id"],
        cfg["ambang_proporsi"],
        cfg["ambang_sensitivitas"],
    )
    tulis_csv(hasil, jalur(cfg, "sensitivitas_objek"), boleh_timpa=True)
    for kolom in [k for k in hasil.columns if k.startswith("objek_")]:
        print(f"{kolom}: {hasil.groupby('tipe')[kolom].sum().to_dict()}")
    berubah = hasil.loc[hasil["berubah"], "nama"]
    print(f"Gerai berubah: {len(berubah)} ({daftar_contoh(berubah)})")
    catat(cfg, "sensitivitas", f"berubah {len(berubah)}", len(hasil), len(berubah), BERKAS["sensitivitas_objek"])
