"""Browser Selenium untuk pengumpulan data Google Maps: driver profil Chrome, jeda acak, deteksi blokir, pencarian tempat, detail tempat, dan ulasan."""

import random
import time
from pathlib import Path

from selenium import webdriver
from selenium.common.exceptions import NoSuchElementException, TimeoutException
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from src.galat import DiblokirGoogle
from src.parsing import deteksi_status, label_diedit, parse_bintang, parse_rating_ulasan, tambah_hl, umur_bulan


def buat_driver(cfg: dict) -> webdriver.Chrome:
    """Membuat driver Chrome dengan profil penelitian, bahasa UI, dan jendela dimaksimalkan."""
    opsi = webdriver.ChromeOptions()
    profil: Path = (cfg["_root"] / cfg["profil_chrome"]).resolve()
    opsi.add_argument(f"--user-data-dir={str(profil)}")
    opsi.add_argument(f"--lang={cfg['bahasa_ui']}")
    opsi.add_argument("--start-maximized")
    return webdriver.Chrome(options=opsi)


def jeda(rentang: list[float]) -> None:
    """Menunda eksekusi selama durasi acak dalam rentang detik yang diberikan."""
    time.sleep(random.uniform(rentang[0], rentang[1]))


def cek_blokir(driver: webdriver.Chrome) -> None:
    """Melempar DiblokirGoogle bila URL halaman memuat /sorry/ atau terdapat iframe reCAPTCHA."""
    url = driver.current_url
    captcha = driver.find_elements(By.CSS_SELECTOR, 'iframe[src*="recaptcha"]')
    if "/sorry/" in url or captcha:
        raise DiblokirGoogle(f"Blokir/CAPTCHA terdeteksi di {url}")


def buka(driver: webdriver.Chrome, url: str, cfg: dict) -> None:
    """Membuka URL, menunggu jeda aksi, lalu memeriksa blokir atau CAPTCHA."""
    driver.get(url)
    jeda(cfg["jeda_aksi"])
    cek_blokir(driver)


def teks_aman(driver: webdriver.Chrome, selector: str, atribut: str | None = None) -> str:
    """Mengembalikan teks atau atribut elemen pertama yang cocok selector, atau string kosong bila tidak ada."""
    try:
        elemen = driver.find_element(By.CSS_SELECTOR, selector)
    except NoSuchElementException:
        return ""
    nilai = elemen.get_attribute(atribut) if atribut else elemen.text
    return (nilai or "").strip()


def cari_tempat(driver: webdriver.Chrome, url: str, cfg: dict) -> list[dict]:
    """Mencari tempat dari URL pencarian dengan menggulir daftar hasil, lalu mengembalikan daftar link dan nama."""
    sel = cfg["selector"]
    buka(driver, url, cfg)
    try:
        feed = WebDriverWait(driver, 15).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, sel["feed"]))
        )
    except TimeoutException:
        if "/maps/place/" in driver.current_url:
            return [{"link": driver.current_url, "nama": teks_aman(driver, sel["nama"])}]
        return []

    tanpa_tambah = 0
    n_sebelumnya = -1
    for iterasi in range(1, cfg["batas_gulir"] + 1):
        driver.execute_script("arguments[0].scrollTop = arguments[0].scrollHeight", feed)
        jeda(cfg["jeda_aksi"])
        n = len(driver.find_elements(By.CSS_SELECTOR, sel["hasil_tautan"]))
        if driver.find_elements(By.CSS_SELECTOR, sel["akhir_daftar"]):
            break
        if n == n_sebelumnya:
            tanpa_tambah += 1
            if tanpa_tambah >= cfg["batas_gulir_tanpa_tambahan"]:
                break
        else:
            tanpa_tambah = 0
        n_sebelumnya = n
        if iterasi % 10 == 0:
            cek_blokir(driver)

    hasil = []
    for tautan in driver.find_elements(By.CSS_SELECTOR, sel["hasil_tautan"]):
        link = tautan.get_attribute("href")
        if link:
            hasil.append({"link": link, "nama": tautan.get_attribute("aria-label") or ""})
    return hasil


def ambil_detail(driver: webdriver.Chrome, link: str, cfg: dict) -> dict:
    """Mengambil nama, alamat, rating, jumlah ulasan, kategori, dan status sebuah tempat; mengisi catatan bila halaman tidak termuat."""
    sel = cfg["selector"]
    buka(driver, tambah_hl(link, cfg["bahasa_ui"]), cfg)
    try:
        WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, sel["nama"])))
    except TimeoutException:
        return {
            "nama": "",
            "alamat": "",
            "rating": "",
            "review_count": "",
            "kategori_gmaps": "",
            "status": "",
            "catatan_detail": "halaman tidak termuat",
        }

    alamat = teks_aman(driver, sel["alamat"], "aria-label").removeprefix("Alamat:").removeprefix("Address:").strip()
    if not alamat:
        alamat = teks_aman(driver, sel["alamat"])
    rating, jumlah = parse_rating_ulasan(teks_aman(driver, sel["rating_blok"]))
    status = deteksi_status(teks_aman(driver, sel["panel_utama"]))
    return {
        "nama": teks_aman(driver, sel["nama"]),
        "alamat": alamat,
        "rating": "" if rating is None else rating,
        "review_count": "" if jumlah is None else jumlah,
        "kategori_gmaps": teks_aman(driver, sel["kategori"]),
        "status": status,
        "catatan_detail": "gagal_parse_ulasan" if jumlah is None else "",
    }


def _klik_tunggu(driver: webdriver.Chrome, selector: str, pesan: str) -> None:
    try:
        elemen = WebDriverWait(driver, 15).until(EC.element_to_be_clickable((By.CSS_SELECTOR, selector)))
    except TimeoutException:
        raise ValueError(pesan)
    elemen.click()


def _pilih_terbaru(driver: webdriver.Chrome, sel: dict, teks_terbaru: str) -> None:
    for menu in driver.find_elements(By.CSS_SELECTOR, sel["menu_urutkan"]):
        if teks_terbaru in menu.text:
            menu.click()
            return
    raise ValueError("menu Terbaru tidak ditemukan")


def _teks_pertama(elemen, selector: str, atribut: str | None = None) -> str:
    cocok = elemen.find_elements(By.CSS_SELECTOR, selector)
    if not cocok:
        return ""
    nilai = cocok[0].get_attribute(atribut) if atribut else cocok[0].text
    return (nilai or "").strip()


def _gulir_ulasan(driver: webdriver.Chrome, panel, cfg: dict) -> str:
    sel = cfg["selector"]
    tanpa_tambah = 0
    n_sebelumnya = -1
    for iterasi in range(1, cfg["batas_gulir_ulasan"] + 1):
        driver.execute_script("arguments[0].scrollTop = arguments[0].scrollHeight", panel)
        jeda(cfg["jeda_gulir"])
        kartu = driver.find_elements(By.CSS_SELECTOR, sel["kartu_ulasan"])
        if kartu:
            umur = umur_bulan(_teks_pertama(kartu[-1], sel["label_waktu"]))
            if umur is not None and umur >= 12:
                return "label_tahunan"
        n = len(kartu)
        if n == n_sebelumnya:
            tanpa_tambah += 1
            if tanpa_tambah >= cfg["batas_gulir_tanpa_tambahan"]:
                return "ulasan_habis"
        else:
            tanpa_tambah = 0
        n_sebelumnya = n
        if iterasi % 10 == 0:
            cek_blokir(driver)
    return "batas_gulir"


def _buka_teks_asli(driver: webdriver.Chrome, sel: dict, cfg: dict) -> set[str]:
    diterjemahkan: set[str] = set()
    for kartu in driver.find_elements(By.CSS_SELECTOR, sel["kartu_ulasan"]):
        for tombol in kartu.find_elements(By.TAG_NAME, "button"):
            if tombol.text.strip().startswith(tuple(cfg["teks_lihat_asli"])):
                driver.execute_script("arguments[0].click();", tombol)
                diterjemahkan.add(kartu.get_attribute("data-review-id"))
                break
    jeda(cfg["jeda_aksi"])
    return diterjemahkan


def _buka_lainnya(driver: webdriver.Chrome, sel: dict, cfg: dict) -> int:
    for tombol in driver.find_elements(By.CSS_SELECTOR, sel["tombol_lainnya"]):
        driver.execute_script("arguments[0].click();", tombol)
    jeda(cfg["jeda_aksi"])
    return len(driver.find_elements(By.CSS_SELECTOR, sel["tombol_lainnya"]))


def _ekstrak_ulasan(driver: webdriver.Chrome, sel: dict, diterjemahkan: set[str]) -> list[dict]:
    hasil: dict[str, dict] = {}
    for kartu in driver.find_elements(By.CSS_SELECTOR, sel["kartu_ulasan"]):
        rid = kartu.get_attribute("data-review-id")
        if not rid or rid in hasil:
            continue
        label = _teks_pertama(kartu, sel["label_waktu"])
        bintang = parse_bintang(_teks_pertama(kartu, sel["bintang_ulasan"], "aria-label"))
        hasil[rid] = {
            "review_id": rid,
            "teks": _teks_pertama(kartu, sel["teks_ulasan"]),
            "rating": "" if bintang is None else bintang,
            "label_waktu": label,
            "diedit": label_diedit(label),
            "terjemahan_google": rid in diterjemahkan,
        }
    return list(hasil.values())


def ambil_ulasan(driver: webdriver.Chrome, link: str, cfg: dict) -> tuple[list[dict], dict]:
    """Membuka tab ulasan, mengurutkan dari yang terbaru, lalu mengembalikan daftar ulasan dan metadata alasan berhenti."""
    sel = cfg["selector"]
    buka(driver, tambah_hl(link, cfg["bahasa_ui"]), cfg)
    _klik_tunggu(driver, sel["tab_ulasan"], "tab ulasan tidak ditemukan")
    jeda(cfg["jeda_aksi"])
    _klik_tunggu(driver, sel["tombol_urutkan"], "tombol urutkan tidak ditemukan")
    jeda(cfg["jeda_aksi"])
    _pilih_terbaru(driver, sel, cfg["teks_terbaru"])
    jeda(cfg["jeda_aksi"])
    try:
        panel = WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, sel["panel_ulasan"])))
    except TimeoutException:
        raise ValueError("panel ulasan tidak ditemukan")
    alasan = _gulir_ulasan(driver, panel, cfg)
    diterjemahkan = _buka_teks_asli(driver, sel, cfg)
    n_terpotong = _buka_lainnya(driver, sel, cfg)
    ulasan = _ekstrak_ulasan(driver, sel, diterjemahkan)
    return ulasan, {"alasan_berhenti": alasan, "n_terpotong": n_terpotong}
