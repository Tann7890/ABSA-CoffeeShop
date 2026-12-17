"""Tahap model: pelatihan grid dan final, penguncian model, evaluasi, dan inferensi; membutuhkan torch dan transformers (Colab)."""

import json
import platform
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import LABEL, jalur, jalur_putaran
from src.galat import GalatPipeline
from src.logbook import tercatat
from src.model.metrik import (
    KOLOM_RUNS,
    ambil_bertingkat,
    bobot_kelas,
    daftar_grid,
    f1_makro,
    hitung_metrik,
    kunci_run,
    konfigurasi_final,
    matriks_kebingungan,
    run_selesai,
    sebaran_token,
    tiga_terbaik,
)
from src.preprocessing import muat_kamus, siapkan_teks_model
from src.storage import baca_csv, sidik_jari, tulis_csv, wajib_ada

LABEL_SMSA = {"positive": "positif", "negative": "negatif", "neutral": "netral"}
BERKAS_SMSA = {"latih": "train_preprocess.tsv", "validasi": "valid_preprocess.tsv", "uji": "test_preprocess.tsv"}
NAMA_LABEL_MODEL = {"sentimen": "sentimen", "sentimen_smsa": "sentimen", "aspek": "aspek"}


def _torch():
    """Mengimpor torch saat dipanggil agar modul ini tetap bisa dimuat tanpa torch."""
    import torch

    return torch


def perangkat():
    """Mengembalikan device torch: cuda bila tersedia, selain itu cpu."""
    torch = _torch()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def atur_seed(seed: int) -> None:
    """Mengatur seed random, numpy, dan torch agar pelatihan dapat direproduksi."""
    torch = _torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def kelas_model(nama_model: str) -> list[str]:
    """Mengembalikan daftar kelas untuk model sentimen, sentimen_smsa, atau aspek."""
    if nama_model not in NAMA_LABEL_MODEL:
        raise ValueError("nama_model harus 'sentimen', 'sentimen_smsa' atau 'aspek'")
    return LABEL[NAMA_LABEL_MODEL[nama_model]]


def _kamus(cfg: dict) -> dict:
    path = jalur(cfg, "sumber_preprocessing") / cfg["kamus_normalisasi"]
    wajib_ada((path, "preprocessing"))
    return muat_kamus(path)


def muat_smsa(cfg: dict) -> dict[str, pd.DataFrame]:
    """Memuat himpunan latih, validasi, dan uji SmSA yang sudah dipreproses, dengan label dipetakan ke bahasa Indonesia."""
    folder = jalur(cfg, "smsa")
    kamus = _kamus(cfg)
    hasil = {}
    for bagian, nama in BERKAS_SMSA.items():
        path = folder / nama
        if not path.exists():
            raise GalatPipeline(f"{path} belum ada. Unduh SmSA dari repositori IndoNLU.")
        df = pd.read_csv(path, sep="\t", header=None, names=["teks", "label"], quoting=3, dtype=str, keep_default_na=False)
        df["label"] = df["label"].str.strip().map(LABEL_SMSA)
        if df["label"].isna().any():
            raise GalatPipeline(f"{path}: label di luar positive/negative/neutral")
        df["teks_model"] = [siapkan_teks_model(teks, kamus) for teks in df["teks"]]
        hasil[bagian] = df[["teks_model", "label"]]
    return hasil


def _muat_porsi(cfg: dict, berkas: str, kolom: str, perintah: str, putaran: int = 1) -> dict[str, pd.DataFrame]:
    path = jalur_putaran(cfg, berkas, putaran)
    wajib_ada((path, perintah))
    df = baca_csv(path)
    return {
        bagian: df.loc[df["porsi"] == bagian, ["teks_model", kolom]].rename(columns={kolom: "label"}).reset_index(drop=True)
        for bagian in ("latih", "validasi")
    }


def muat_latih_aspek(cfg: dict, putaran: int = 1) -> dict[str, pd.DataFrame]:
    """Memuat data latih dan validasi aspek untuk putaran tertentu, dengan kolom teks_model dan label."""
    return _muat_porsi(cfg, "data_latih_aspek", "aspek", "bagi_latih", putaran)


def muat_latih_sentimen(cfg: dict) -> dict[str, pd.DataFrame]:
    """Memuat data latih dan validasi sentimen coffee shop dengan kolom teks_model dan label."""
    return _muat_porsi(cfg, "data_latih_sentimen", "sentimen", "bagi_latih_sentimen")


def _kumpulan(tokenizer, teks: list[str], max_token: int):
    return tokenizer(teks, truncation=True, max_length=max_token, padding=True, return_tensors="pt")


def latih_model(teks: list[str], label: list[str], kelas: list[str], konfigurasi: dict, seed: int, cfg_model: dict):
    """Melatih klasifikasi dengan fine-tuning pada data latih dan mengembalikan (model, tokenizer)."""
    torch = _torch()
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    atur_seed(seed)
    alat = perangkat()
    tokenizer = AutoTokenizer.from_pretrained(cfg_model["nama"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg_model["nama"], num_labels=len(kelas)).to(alat)
    indeks = {k: i for i, k in enumerate(kelas)}
    y = torch.tensor([indeks[x] for x in label])
    bobot = torch.tensor(bobot_kelas(label, kelas), dtype=torch.float).to(alat)
    fungsi_rugi = torch.nn.CrossEntropyLoss(weight=bobot)
    generator = torch.Generator().manual_seed(seed)
    urutan = torch.utils.data.DataLoader(list(range(len(teks))), batch_size=int(konfigurasi["batch"]), shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(konfigurasi["learning_rate"]))
    langkah = len(urutan) * int(konfigurasi["epoch"])
    penjadwal = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=langkah)
    pakai_fp16 = alat.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=pakai_fp16)
    model.train()
    for _ in range(int(konfigurasi["epoch"])):
        for batch_indeks in urutan:
            daftar = batch_indeks.tolist()
            masukan = _kumpulan(tokenizer, [teks[i] for i in daftar], cfg_model["max_token"]).to(alat)
            with torch.autocast(device_type=alat.type, enabled=pakai_fp16):
                logit = model(**masukan).logits
                rugi = fungsi_rugi(logit.float(), y[daftar].to(alat))
            scaler.scale(rugi).backward()
            scaler.step(optimizer)
            scaler.update()
            penjadwal.step()
            optimizer.zero_grad()
    return model, tokenizer


def prediksi(model, tokenizer, teks: list[str], kelas: list[str], max_token: int, batch: int = 64) -> tuple[list[str], np.ndarray]:
    """Mengembalikan label prediksi dan matriks peluang per kelas untuk daftar teks."""
    torch = _torch()
    alat = next(model.parameters()).device
    model.eval()
    peluang = []
    with torch.no_grad():
        for awal in range(0, len(teks), batch):
            masukan = _kumpulan(tokenizer, teks[awal : awal + batch], max_token).to(alat)
            with torch.autocast(device_type=alat.type, enabled=alat.type == "cuda"):
                logit = model(**masukan).logits
            peluang.append(torch.softmax(logit.float(), dim=-1).cpu().numpy())
    matriks = np.concatenate(peluang) if peluang else np.zeros((0, len(kelas)))
    return [kelas[i] for i in matriks.argmax(axis=1)], matriks


def _bebaskan(model) -> None:
    torch = _torch()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _baca_runs(cfg: dict) -> pd.DataFrame:
    path = jalur(cfg, "runs")
    return baca_csv(path) if path.exists() else pd.DataFrame(columns=KOLOM_RUNS)


def _cfg_model(cfg: dict, dasar: Path | None) -> dict:
    return {**cfg["model"], "nama": str(dasar)} if dasar else cfg["model"]


def jalankan_grid(cfg: dict, nama_model: str, data: dict[str, pd.DataFrame], putaran: int = 1, dasar: Path | None = None) -> dict:
    """Menjalankan grid dua fase, mencatat setiap run ke runs.csv, dan mengembalikan konfigurasi final."""
    kelas = kelas_model(nama_model)
    label_run = nama_model if putaran == 1 else f"{nama_model}_p{putaran}"
    cfg_model = _cfg_model(cfg, dasar)
    path_runs = jalur(cfg, "runs")
    latih, validasi = data["latih"], data["validasi"]

    def satu(fase: int, konfigurasi: dict, seed: int) -> None:
        runs = _baca_runs(cfg)
        if kunci_run(label_run, fase, konfigurasi, seed) in run_selesai(runs):
            return
        sama_fase1 = kunci_run(label_run, 1, konfigurasi, seed)
        lama = runs.loc[[kunci_run(b.model, b.fase, {"learning_rate": b.learning_rate, "batch": b.batch, "epoch": b.epoch}, b.seed) == sama_fase1 for b in runs.itertuples()]]
        mulai = time.time()
        if fase == 2 and not lama.empty:
            f1 = float(lama["f1_macro_val"].iloc[0])
        else:
            model, tokenizer = latih_model(list(latih["teks_model"]), list(latih["label"]), kelas, konfigurasi, seed, cfg_model)
            label_prediksi, _ = prediksi(model, tokenizer, list(validasi["teks_model"]), kelas, cfg_model["max_token"])
            f1 = f1_makro(list(validasi["label"]), label_prediksi, kelas)
            _bebaskan(model)
        baris = [label_run, fase, konfigurasi["learning_rate"], konfigurasi["batch"], konfigurasi["epoch"], seed, round(f1, 4), round(time.time() - mulai, 1)]
        runs = pd.concat([runs, pd.DataFrame([baris], columns=KOLOM_RUNS)], ignore_index=True)
        tulis_csv(runs, path_runs, boleh_timpa=True)
        print(f"{label_run} fase {fase} {konfigurasi} seed {seed}: F1 macro val {f1:.4f}")

    for konfigurasi in daftar_grid(cfg_model):
        satu(1, konfigurasi, cfg_model["seed_fase1"])
    for konfigurasi in tiga_terbaik(_baca_runs(cfg), label_run):
        for seed in cfg_model["seed_fase2"]:
            satu(2, konfigurasi, seed)
    final = konfigurasi_final(_baca_runs(cfg), label_run)
    print(f"Konfigurasi final {label_run}: {final}")
    return final


def _folder_kunci(cfg: dict, nama_model: str, putaran: int) -> Path:
    akhiran = "" if putaran == 1 else f"_p{putaran}"
    return jalur(cfg, "model") / f"{nama_model}_terkunci{akhiran}"


def _versi_pustaka() -> dict:
    import transformers

    torch = _torch()
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__}


def latih_final(cfg: dict, nama_model: str, data: dict[str, pd.DataFrame], konfigurasi: dict, putaran: int = 1, dasar: Path | None = None) -> Path:
    """Melatih model dengan seed fase 1, menyimpannya beserta kunci.json di folder terkunci, dan mengembalikan folder tersebut."""
    folder = _folder_kunci(cfg, nama_model, putaran)
    if folder.exists():
        raise GalatPipeline(f"{folder} sudah ada dan tidak ditimpa.")
    kelas = kelas_model(nama_model)
    cfg_model = _cfg_model(cfg, dasar)
    seed = cfg_model["seed_fase1"]
    latih, validasi = data["latih"], data["validasi"]
    model, tokenizer = latih_model(list(latih["teks_model"]), list(latih["label"]), kelas, konfigurasi, seed, cfg_model)
    label_prediksi, _ = prediksi(model, tokenizer, list(validasi["teks_model"]), kelas, cfg_model["max_token"])
    f1 = f1_makro(list(validasi["label"]), label_prediksi, kelas)
    folder.mkdir(parents=True)
    model.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    berkas = {p.name: sidik_jari(p) for p in sorted(folder.iterdir()) if p.is_file()}
    kunci = {
        "model": nama_model,
        "nama_dasar": cfg_model["nama"],
        "kelas": kelas,
        "konfigurasi": konfigurasi,
        "seed": seed,
        "max_token": cfg_model["max_token"],
        "f1_macro_val": round(f1, 4),
        "versi": _versi_pustaka(),
        "tanggal": datetime.now().isoformat(timespec="seconds"),
        "sidik_jari": berkas,
    }
    (folder / "kunci.json").write_text(json.dumps(kunci, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Model {nama_model} dikunci di {folder} (F1 macro val {f1:.4f})")
    _bebaskan(model)
    return folder


def folder_terkunci_terbaru(cfg: dict, nama_model: str) -> Path:
    """Mengembalikan folder model terkunci terbaru; GalatPipeline bila belum ada."""
    kandidat = sorted(jalur(cfg, "model").glob(f"{nama_model}_terkunci*"), key=lambda p: (len(p.name), p.name))
    if not kandidat:
        raise GalatPipeline(f"Model {nama_model} belum dikunci. Jalankan latih_final di notebook.")
    return kandidat[-1]


def muat_terkunci(folder: Path):
    """Memverifikasi sidik jari berkas lalu memuat model, tokenizer, dan kunci.json dari folder terkunci."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    kunci = json.loads((folder / "kunci.json").read_text(encoding="utf-8"))
    beda = [nama for nama, sha in kunci["sidik_jari"].items() if sidik_jari(folder / nama) != sha]
    if beda:
        raise GalatPipeline(f"Sidik jari model {folder.name} tidak cocok: {', '.join(beda)}")
    model = AutoModelForSequenceClassification.from_pretrained(folder).to(perangkat())
    tokenizer = AutoTokenizer.from_pretrained(folder)
    return model, tokenizer, kunci


def laporan_token(cfg: dict, nama_model: str, teks_per_himpunan: dict[str, list[str]]) -> pd.DataFrame:
    """Menghitung sebaran panjang token per himpunan, menulis token_<model>.csv, dan mengembalikannya."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["nama"])
    batas = cfg["model"]["max_token"]
    baris = []
    for himpunan, teks in teks_per_himpunan.items():
        panjang = [len(tokenizer(t, truncation=False)["input_ids"]) for t in teks]
        baris.append({"model": nama_model, "himpunan": himpunan, **sebaran_token(panjang, batas)})
    baru = pd.DataFrame(baris)
    path = jalur(cfg, "evaluasi") / f"token_{nama_model}.csv"
    if path.exists():
        lama = baca_csv(path)
        baru = pd.concat([lama.loc[~lama["himpunan"].isin(baru["himpunan"])], baru.astype(str)], ignore_index=True)
    tulis_csv(baru, path, boleh_timpa=True)
    print(baru.to_string(index=False))
    return baru


def kurva_pembelajaran(cfg: dict, data: dict[str, pd.DataFrame], konfigurasi: dict) -> pd.DataFrame:
    """Melatih dengan 25 sampai 100 persen data latih aspek dan menulis kurva_aspek.csv."""
    kelas = kelas_model("aspek")
    cfg_model = cfg["model"]
    seed = cfg_model["seed_fase1"]
    latih, validasi = data["latih"], data["validasi"]
    baris = []
    for fraksi in (0.25, 0.5, 0.75, 1.0):
        pilih = ambil_bertingkat(list(latih["label"]), fraksi, seed)
        subset = latih.iloc[pilih]
        model, tokenizer = latih_model(list(subset["teks_model"]), list(subset["label"]), kelas, konfigurasi, seed, cfg_model)
        label_prediksi, _ = prediksi(model, tokenizer, list(validasi["teks_model"]), kelas, cfg_model["max_token"])
        f1 = f1_makro(list(validasi["label"]), label_prediksi, kelas)
        baris.append({"fraksi": fraksi, "n_latih": len(subset), "f1_macro_val": round(f1, 4)})
        print(f"Kurva {int(fraksi * 100)}%: n {len(subset)}, F1 macro val {f1:.4f}")
        _bebaskan(model)
    df = pd.DataFrame(baris)
    tulis_csv(df, jalur(cfg, "evaluasi") / "kurva_aspek.csv", boleh_timpa=True)
    naik = df["f1_macro_val"].iloc[-1] - df["f1_macro_val"].iloc[-2]
    print(f"Kenaikan 75% -> 100%: {naik:.4f} (ambang {cfg['ambang_kurva']}); {'tambah data latih acak' if naik >= cfg['ambang_kurva'] else 'kurva datar'}")
    return df


def _persetujuan_ada(cfg: dict) -> bool:
    return tercatat(cfg, "setujui_cadangan")


def _tulis_evaluasi(cfg: dict, nama: str, asli: list[str], prediksi_label: list[str], peluang: np.ndarray, ids: list[str], kelas: list[str]) -> pd.DataFrame:
    folder = jalur(cfg, "evaluasi")
    metrik = hitung_metrik(asli, prediksi_label, kelas)
    tulis_csv(metrik, folder / f"metrik_{nama}.csv")
    tulis_csv(matriks_kebingungan(asli, prediksi_label, kelas), folder / f"confusion_{nama}.csv")
    prediksi_df = pd.DataFrame({"id_kalimat": ids, "label": asli, "prediksi": prediksi_label, "benar": [a == p for a, p in zip(asli, prediksi_label)]})
    for i, k in enumerate(kelas):
        prediksi_df[f"prob_{k}"] = peluang[:, i].round(4)
    tulis_csv(prediksi_df, folder / f"prediksi_{nama}.csv")
    makro = float(metrik.loc[metrik["kelas"] == "macro", "f1"].iloc[0])
    print(f"{nama}: F1 macro {makro:.4f}")
    return metrik


def evaluasi(cfg: dict, nama_model: str, putaran: int = 1) -> None:
    """Mengevaluasi model terkunci pada data acuan final, dan pada SmSA uji untuk sentimen, lalu menulis metrik dan prediksi."""
    if not _persetujuan_ada(cfg):
        raise GalatPipeline("Persetujuan aturan cadangan belum dicatat. Jalankan: python main.py setujui_cadangan --catatan \"...\"")
    kelas = kelas_model(nama_model)
    akhiran = "" if putaran == 1 else f"_p{putaran}"
    path_acuan = jalur(cfg, "data_acuan_final")
    wajib_ada((path_acuan, "label_akhir"))
    folder = folder_terkunci_terbaru(cfg, nama_model)
    model, tokenizer, kunci = muat_terkunci(folder)
    max_token = kunci["max_token"]
    acuan = baca_csv(path_acuan)
    label_prediksi, peluang = prediksi(model, tokenizer, list(acuan["teks_model"]), kelas, max_token)
    metrik = _tulis_evaluasi(cfg, f"{nama_model}{akhiran}", list(acuan[nama_model]), label_prediksi, peluang, list(acuan["id_kalimat"]), kelas)
    makro = float(metrik.loc[metrik["kelas"] == "macro", "f1"].iloc[0])
    print(f"Gerbang {nama_model}: F1 macro {makro:.4f} {'LOLOS' if makro >= cfg['ambang_f1'] else 'GAGAL'} (ambang {cfg['ambang_f1']})")
    if nama_model == "sentimen":
        uji = muat_smsa(cfg)["uji"]
        label_uji, peluang_uji = prediksi(model, tokenizer, list(uji["teks_model"]), kelas, max_token)
        _tulis_evaluasi(cfg, f"sentimen_smsa{akhiran}", list(uji["label"]), label_uji, peluang_uji, [str(i) for i in range(len(uji))], kelas)
    _bebaskan(model)


def evaluasi_validasi_aspek(cfg: dict) -> pd.DataFrame:
    """Mengevaluasi model aspek terkunci pada data validasi dan menulis validasi_aspek.csv."""
    path = jalur(cfg, "validasi_aspek")
    if path.exists():
        raise GalatPipeline(f"{path} sudah ada dan tidak ditimpa.")
    kelas = kelas_model("aspek")
    validasi = muat_latih_aspek(cfg)["validasi"]
    model, tokenizer, kunci = muat_terkunci(folder_terkunci_terbaru(cfg, "aspek"))
    label_prediksi, _ = prediksi(model, tokenizer, list(validasi["teks_model"]), kelas, kunci["max_token"])
    _bebaskan(model)
    metrik = hitung_metrik(list(validasi["label"]), label_prediksi, kelas)
    tulis_csv(metrik, path)
    print(metrik.to_string(index=False))
    return metrik


def inferensi(cfg: dict) -> pd.DataFrame:
    """Memberi label aspek dan sentimen pada kalimat bersih dan menulis kalimat_berlabel.csv."""
    path_keluaran = jalur(cfg, "kalimat_berlabel")
    if path_keluaran.exists():
        raise GalatPipeline(f"{path_keluaran} sudah ada dan tidak ditimpa.")
    path_kalimat = jalur(cfg, "kalimat_bersih")
    wajib_ada((path_kalimat, "preprocessing"))
    kalimat = baca_csv(path_kalimat)
    hasil = kalimat[["id_kalimat"]].copy()
    for nama_model in ("aspek", "sentimen"):
        kelas = kelas_model(nama_model)
        folder = folder_terkunci_terbaru(cfg, nama_model)
        model, tokenizer, kunci = muat_terkunci(folder)
        label, peluang = prediksi(model, tokenizer, list(kalimat["teks_model"]), kelas, kunci["max_token"])
        hasil[nama_model] = label
        for i, k in enumerate(kelas):
            hasil[f"prob_{nama_model}_{k}"] = peluang[:, i].round(4)
        hasil[f"model_{nama_model}"] = folder.name
        print(f"Inferensi {nama_model} ({folder.name}): {pd.Series(label).value_counts().to_dict()}")
        _bebaskan(model)
    tulis_csv(hasil, path_keluaran)
    return hasil
