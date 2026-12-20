"""Web demo analisis sentimen ulasan Shopee.

Dibangun dengan FastAPI.
Jalankan dari folder proyek:  python web/app.py
Lalu buka http://127.0.0.1:5000
"""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE = Path(__file__).resolve().parent.parent
BATAS_KARAKTER = 500
NAMA = {0: "Negatif", 1: "Positif"}

# --- Preprocessing: harus sama dengan fungsi `bersihkan` di notebook ---
SLANG_DF = pd.read_csv(BASE / "data" / "slang.csv", encoding="utf-8")
SLANG = dict(zip(SLANG_DF["tidak_baku"], SLANG_DF["baku"]))
NEGASI = {"tidak", "bukan", "belum", "jangan", "kurang", "tanpa"}
STOPWORDS = set(StopWordRemoverFactory().get_stop_words()) - NEGASI
STEMMER = StemmerFactory().create_stemmer()
URL_RE = re.compile(r"https?://\S+|www\.\S+")
_cache_stem = {}


def stem_kata(k):
    if k not in _cache_stem:
        _cache_stem[k] = STEMMER.stem(k)
    return _cache_stem[k]


def bersihkan(teks, stemming=True):
    teks = str(teks).lower()
    teks = URL_RE.sub(" ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)
    kata = [SLANG.get(k, k) for k in teks.split()]
    kata = " ".join(kata).split()
    kata = [k for k in kata if k not in STOPWORDS]
    if stemming:
        kata = [stem_kata(k) for k in kata]
    return " ".join(kata)


# --- Model dan data tampilan ---
MODEL = joblib.load(BASE / "models" / "model_sentimen.joblib")
with open(BASE / "models" / "metrics.json", encoding="utf-8") as f:
    METRIK = json.load(f)
KATA = pd.read_csv(BASE / "reports" / "kata_berpengaruh.csv", encoding="utf-8")
KATA_MAKS = float(KATA["koefisien"].abs().max())
KATA_POS = list(KATA[KATA["kelas"] == "Positif"][["kata", "koefisien"]].itertuples(index=False, name=None))
KATA_NEG = list(KATA[KATA["kelas"] == "Negatif"][["kata", "koefisien"]].itertuples(index=False, name=None))


# Koefisien kata tunggal, dipakai untuk menyorot kata pada ulasan yang dianalisis
_VOCAB = MODEL.named_steps["tfidf"].vocabulary_
_COEF = MODEL.named_steps["clf"].coef_[0]
KOEF_KATA = {k: float(_COEF[i]) for k, i in _VOCAB.items() if " " not in k}


def sorot_kata(teks):
    """Tiap kata asli diberi arah pengaruh (pos/neg/netral) dari koefisien bentuk bakunya."""
    hasil = []
    for kata in teks.split():
        token = bersihkan(kata).split()
        koef = sum(KOEF_KATA.get(t, 0.0) for t in token)
        if abs(koef) < 0.15:
            hasil.append({"kata": kata, "arah": "netral", "alpha": 0.0, "koef": koef})
        else:
            hasil.append({"kata": kata, "arah": "pos" if koef > 0 else "neg",
                          "alpha": min(0.15 + 0.5 * abs(koef) / KATA_MAKS, 0.65), "koef": koef})
    return hasil


def siapkan_cm():
    """Confusion matrix dari reports/confusion_matrix.csv, lengkap dengan persentase per baris dan intensitas warna."""
    nilai = pd.read_csv(BASE / "reports" / "confusion_matrix.csv", index_col=0, encoding="utf-8").values
    kelas = ["Negatif", "Positif"]
    maks = int(nilai.max())
    baris = []
    for i in range(2):
        total_baris = int(nilai[i].sum())
        baris.append([{
            "jumlah": int(nilai[i][j]), "persen": 100 * nilai[i][j] / total_baris if total_baris else 0,
            "intensitas": nilai[i][j] / maks, "salah": i != j, "nama_baris": kelas[i],
        } for j in range(2)])
    return {"kelas": kelas, "baris": baris, "total": int(nilai.sum())}


CM = siapkan_cm()


def prediksi(teks):
    """Mengembalikan (label, probabilitas kelas terpilih), atau (None, None) bila teks kosong setelah dibersihkan."""
    bersih = bersihkan(teks, stemming=True)
    if not bersih:
        return None, None
    p = MODEL.predict_proba([bersih])[0]
    kelas = int(np.argmax(p))
    return NAMA[kelas], float(p[kelas])


def periksa(teks):
    """Hasil lengkap untuk halaman: label, keyakinan, peluang positif, dan kata yang disorot. None bila tidak ada kata bermakna."""
    bersih = bersihkan(teks, stemming=True)
    if not bersih:
        return None
    p = MODEL.predict_proba([bersih])[0]
    kelas = int(np.argmax(p))
    return {"label": NAMA[kelas], "yakin": float(p[kelas]), "p_pos": float(p[1]), "sorot": sorot_kata(teks)}


app = FastAPI(title="Analisis Sentimen Ulasan Shopee")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))


def tampilkan(request: Request, teks: str = "", pesan=None, hasil=None):
    return templates.TemplateResponse(request, "index.html", {
        "teks": teks, "pesan": pesan, "hasil": hasil, "batas": BATAS_KARAKTER,
        "metrik": METRIK, "kata_pos": KATA_POS, "kata_neg": KATA_NEG,
        "kata_maks": KATA_MAKS, "cm": CM})


@app.get("/", response_class=HTMLResponse)
def beranda(request: Request):
    return tampilkan(request)


@app.post("/", response_class=HTMLResponse)
def analisis(request: Request, teks: str = Form("")):
    pesan, hasil = None, None
    if not teks.strip():
        pesan = "Teks tidak boleh kosong."
    elif len(teks) > BATAS_KARAKTER:
        pesan = f"Teks terlalu panjang (maksimal {BATAS_KARAKTER} karakter)."
    else:
        hasil = periksa(teks)
        if hasil is None:
            pesan = "Teks tidak mengandung kata yang bisa dianalisis."
    return tampilkan(request, teks, pesan, hasil)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5000)
