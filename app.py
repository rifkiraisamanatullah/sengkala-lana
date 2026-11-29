"""
Sengkala Lana - Sistem Pendukung Keputusan Operasi Waduk Kaskade WS Brantas
Sengguruh -> Sutami (Karangkates), dengan Lahor paralel
Langkah waktu: SETENGAH BULANAN (24 periode/tahun operasi, Des I s.d. Nov II).
Periode I = tanggal 1-15, periode II = tanggal 16-akhir bulan.

Jalankan :  streamlit run app.py
Library  :  pip install -r requirements.txt   (streamlit, pandas, numpy, plotly)

Struktur folder:
    app.py
    assets/   foto_sengguruh.jpg, foto_sutami.jpg, foto_lahor.jpg, peta_ws_brantas.jpg
    data/     laporan_petani.csv  (dibuat otomatis saat ada laporan masuk)

CATATAN: parameter operasi bawaan (pola, batas toleransi, kebutuhan, inflow normal) diperbarui di bagian WADUK.
Hasil model prakiraan (SARIMAX setengah bulanan -> HEC-HMS -> debit) bisa dimasukkan lewat menu
"Unggah prakiraan inflow" di sidebar. Format CSV: waduk, periode (tanggal awal periode,
YYYY-MM-DD: tanggal 01 = periode I, tanggal 16 = periode II), p10, p50, p90 dalam m3/s.
"""

import base64
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Bila file ini dijalankan biasa (tombol Run di Spyder / `python app.py`),
# luncurkan ulang lewat `streamlit run` supaya dashboard terbuka di browser.
if __name__ == "__main__":
    try:
        from streamlit import runtime
        _di_streamlit = runtime.exists()
    except Exception:
        _di_streamlit = True
    if not _di_streamlit:
        import subprocess
        import sys
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())])
        print("Dashboard dibuka lewat Streamlit di browser (http://localhost:8501).")
        raise SystemExit

# =====================================================================
# 0. IDENTITAS & PENGATURAN UMUM
# =====================================================================
APP_NAME = "Sengkala Lana"
APP_SUB = "Sistem pendukung keputusan operasi waduk Sengguruh · Sutami (Karangkates) · Lahor"
OPERATOR_PIN = "brantas"          # PIN panel operator & PJT

FOLDER = Path(__file__).parent
ASET = FOLDER / "assets"
FILE_LAPORAN = FOLDER / "data" / "laporan_petani.csv"

st.set_page_config(page_title=f"{APP_NAME} · DSS Waduk Brantas", page_icon="💧",
                   layout="wide", initial_sidebar_state="expanded")

BULAN_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
BULAN_PANJANG = ["januari", "februari", "maret", "april", "mei", "juni", "juli", "agustus",
                 "september", "oktober", "november", "desember"]

# Faktor debit andalan terhadap debit rata-rata bulanan (hipotetis)
DEBIT_ANDALAN = {"Q50 (normal)": 0.95, "Q65": 0.85, "Q80": 0.72, "Q90 (sangat kering)": 0.60}
FAKTOR_ROTW = 0.85        # ROTW awal disusun dengan debit andalan setara Q65
RHO = 0.55 ** 0.5         # persistensi anomali inflow antar periode setengah bulan (0,55 per bulan)
N_PERIODE = 24            # periode setengah bulanan dalam satu tahun operasi
N_PRAKIRAAN = 6           # prakiraan 1-3 bulan = 6 periode setengah bulan
DT_RATA = 365.25 / 24 * 86400   # rata-rata lama satu periode (detik)

# =====================================================================
# 1. DATA WADUK
#    Fakta umum dari sumber publik; parameter operasi (pola, pita, kebutuhan,
#    inflow normal) HIPOTETIS -> ganti dengan data PJT I.
#    Koordinat Sutami dari data PLTA; Lahor & Sengguruh dibaca dari Peta WS
#    Brantas (Lampiran V.64) - cek ulang di lapangan/Google Maps.
#    Array SETENGAH BULANAN (24 angka) selalu berurutan Des I, Des II, Jan I, ..., Nov II.
#    pola = elevasi rencana POW di AKHIR tiap periode; inflow_normal & kebutuhan dalam m3/s.
# =====================================================================
WADUK = {
    "Sengguruh": dict(
        judul="Bendungan Sengguruh", lat=-8.1837, lon=112.5480, warna="#0b7a94",
        lokasi="Desa Sengguruh, Kec. Kepanjen, Kab. Malang",
        foto="foto_sengguruh.jpg", kredit="", posisi_foto="center 55%",
        peran="Waduk paling hulu. Menangkap sedimen Kali Brantas dan Kali Lesti sebelum masuk ke Sutami.",
        fakta={"Beroperasi": "1988", "Luas DAS": "1.659 km²", "Tampungan efektif": "±2,5 juta m³", "PLTA": "29 MW"},
        hwl=292.50, lwl=289.00, s_eff=2.5, mw=29.0, tail=271.0, q_turbin=170, q_min=12, hulu=None,
        run_of_river=True, inersia=0.0,   # tampungan kecil: pelepasan mengikuti inflow
        pola=[291.5, 291.4, 291.3, 291.2, 291.1, 291.0, 291.0, 291.0, 291.2, 291.4, 291.6, 291.8,
              291.9, 292.0, 292.1, 292.2, 292.2, 292.2, 292.1, 292.0, 291.9, 291.8, 291.7, 291.6],
        pita_atas=0.40, pita_bawah=0.70,
        inflow_normal=[70, 70, 85, 85, 95, 95, 90, 90, 75, 75, 55, 55,
                       40, 40, 32, 32, 27, 27, 25, 25, 28, 28, 45, 45],
        kebutuhan=[15] * 24,
    ),
    "Sutami": dict(
        judul="Bendungan Sutami (Karangkates)", lat=-8.1615, lon=112.4443, warna="#b86200",
        lokasi="Desa Karangkates, Kec. Sumberpucung, Kab. Malang",
        foto="foto_sutami.jpg", kredit="", posisi_foto="center 45%",
        peran="Waduk utama kaskade: irigasi ±34.000 ha, air baku, PLTA, dan pengendali banjir.",
        fakta={"Beroperasi": "1972", "Tampungan": "±175 juta m³", "PLTA": "3 × 35 MW", "Irigasi": "±34.000 ha"},
        hwl=272.50, lwl=246.00, s_eff=175.0, mw=105.0, tail=190.0, q_turbin=160, q_min=20, hulu="Sengguruh",
        run_of_river=False, inersia=0.6,
        pola=[264.25, 266.0, 266.75, 267.5, 268.25, 269.0, 270.0, 271.0, 271.75, 272.5, 272.4, 272.3,
              271.65, 271.0, 269.75, 268.5, 267.0, 265.5, 264.0, 262.5, 261.75, 261.0, 261.75, 262.5],
        pita_atas=1.50, pita_bawah=2.50,
        inflow_normal=[35, 35, 45, 45, 50, 50, 48, 48, 38, 38, 25, 25,      # aliran lokal di luar Sengguruh
                       16, 16, 12, 12, 9, 9, 8, 8, 10, 10, 20, 20],
        kebutuhan=[31.5, 31.5, 27.3, 27.3, 24.7, 24.7, 27.3, 27.3, 33.2, 33.2, 40.0, 40.0,
                   44.3, 44.3, 46.8, 46.8, 48.5, 48.5, 46.8, 46.8, 41.7, 41.7, 35.8, 35.8],
    ),
    "Lahor": dict(
        judul="Bendungan Lahor", lat=-8.1431, lon=112.4496, warna="#6650b8",
        lokasi="Kali Lahor, Kec. Sumberpucung, Kab. Malang",
        foto="foto_lahor.jpg", kredit="", posisi_foto="center 40%",
        peran="Dioperasikan bersama Sutami untuk menambah pasokan irigasi di musim kemarau.",
        fakta={"Beroperasi": "1977", "Tinggi bendungan": "74 m", "Tampungan aktif": "±29,4 juta m³", "Luas DAS": "170 km²"},
        hwl=272.70, lwl=255.00, s_eff=29.4, mw=0.0, tail=0.0, q_turbin=0, q_min=1.5, hulu=None,
        run_of_river=False, inersia=0.5,
        pola=[265.0, 265.5, 266.25, 267.0, 267.75, 268.5, 269.25, 270.0, 270.75, 271.5, 272.0, 272.5,
              272.4, 272.3, 271.65, 271.0, 270.0, 269.0, 267.75, 266.5, 265.25, 264.0, 264.25, 264.5],
        pita_atas=1.20, pita_bawah=2.00,
        inflow_normal=[9, 9, 12, 12, 13, 13, 12, 12, 9, 9, 6, 6,
                       4, 4, 3, 3, 2.5, 2.5, 2.2, 2.2, 2.5, 2.5, 5, 5],
        kebutuhan=[2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 3.0, 3.0, 3.5, 3.5,
                   3.8, 3.8, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 3.5, 3.5, 3.0, 3.0],
    ),
}
URUTAN = ["Sengguruh", "Sutami", "Lahor"]
HUJAN_NORMAL = [150, 150, 180, 180, 165, 165, 160, 160, 110, 110, 60, 60,   # mm/periode, DAS Brantas hulu
                17.5, 17.5, 10, 10, 6.25, 6.25, 8.75, 8.75, 22.5, 22.5, 55, 55]
AIR_BAKU_SUTAMI = 6.0                                                   # m3/s bagian dari kebutuhan Sutami

# Posisi peta (Lampiran V.64): garis grid 721,6 px per derajat
PETA = dict(file="peta_ws_brantas.jpg", lon_kiri=110.9196, lon_kanan=113.4584, lat_atas=-7.1674, lat_bawah=-8.6074,
            sumber="Peta Wilayah Sungai Brantas (Lampiran V.64, Kode WS 02.19.A3)")

# Status elevasi waduk terhadap batas toleransi POW (batas bawah s.d. batas atas).
# Zona waspada = BATAS_WASPADA x lebar rentang toleransi, diukur dari batas bawah dan dari batas atas.
BATAS_WASPADA = 0.25
STATUS = {
    "Aman": dict(
        warna="#1f8a4c", latar="#e9f7ef", ikon="●",
        arti="Elevasi berada di dalam batas toleransi POW dan masih jauh dari batas atas maupun batas bawah.",
        syarat="Batas bawah + 25% rentang ≤ elevasi ≤ batas atas − 25% rentang",
        tindakan="Operasi dilanjutkan sesuai ROTW."),
    "Waspada": dict(
        warna="#b7791f", latar="#fff6e0", ikon="▲",
        arti="Elevasi masih di dalam batas toleransi POW, tetapi sudah dekat dengan batas atas atau batas bawah.",
        syarat="Elevasi berada dalam 25% rentang toleransi dari batas bawah atau batas atas",
        tindakan="Pantau setiap periode dan siapkan penyesuaian pelepasan."),
    "Bahaya": dict(
        warna="#c0392b", latar="#fdecea", ikon="■",
        arti="Elevasi sudah keluar dari batas toleransi POW, yaitu di bawah batas bawah atau di atas batas atas.",
        syarat="Elevasi < batas bawah atau elevasi > batas atas",
        tindakan="Pelepasan perlu segera disesuaikan dan dikoordinasikan dengan PJT I."),
}


# =====================================================================
# 2. FUNGSI HIDROLOGI DASAR
# =====================================================================
def ix_periode(ts):
    """Indeks periode dalam tahun operasi: Des I=0, Des II=1, Jan I=2, ..., Nov II=23."""
    ts = pd.Timestamp(ts)
    return ((ts.month - 12) % 12) * 2 + (0 if ts.day <= 15 else 1)


def awal_periode(ts):
    """Tanggal awal periode setengah bulanan yang memuat tanggal ts (tgl 1 atau 16)."""
    ts = pd.Timestamp(ts)
    return pd.Timestamp(ts.year, ts.month, 1 if ts.day <= 15 else 16)


def periode_berikut(p):
    p = pd.Timestamp(p)
    return p.replace(day=16) if p.day == 1 else (p + pd.offsets.MonthBegin(1)).replace(day=1)


def deret_periode(awal, n):
    out, p = [], awal_periode(awal)
    for _ in range(n):
        out.append(p)
        p = periode_berikut(p)
    return pd.DatetimeIndex(out)


def label_periode(ts):
    ts = pd.Timestamp(ts)
    return f"{BULAN_ID[ts.month - 1]} {'I' if ts.day <= 15 else 'II'} {ts.year}"


def hari_periode(ts):
    ts = pd.Timestamp(ts)
    return 15 if ts.day <= 15 else ts.days_in_month - 15


def detik_periode(ts):
    return hari_periode(ts) * 86400.0


def vol(cfg, h):
    """Tampungan efektif (juta m3) dari elevasi; 0 di LWL, s_eff di HWL."""
    x = np.clip((np.asarray(h, dtype=float) - cfg["lwl"]) / (cfg["hwl"] - cfg["lwl"]), 0, None)
    return cfg["s_eff"] * x ** 1.5


def elev(cfg, s):
    x = np.clip(np.asarray(s, dtype=float) / cfg["s_eff"], 0, None)
    return cfg["lwl"] + (cfg["hwl"] - cfg["lwl"]) * x ** (2 / 3)


def pita(cfg, ix):
    """Batas bawah & atas toleransi POW pada akhir bulan ke-ix."""
    pola = cfg["pola"][ix]
    atas = min(pola + cfg["pita_atas"], cfg["hwl"])
    bawah = max(pola - cfg["pita_bawah"], cfg["lwl"] + 0.3)
    return bawah, pola, atas


def zona_status(cfg, ix):
    """Batas elevasi tiap zona status pada periode ke-ix."""
    bawah, pola, atas = pita(cfg, ix)
    m = BATAS_WASPADA * (atas - bawah)
    return dict(bawah=bawah, pola=pola, atas=atas, aman_bawah=bawah + m, aman_atas=atas - m, m=m)


def status_elevasi(cfg, h, ix):
    z = zona_status(cfg, ix)
    if h < z["bawah"] or h > z["atas"] + 0.01:
        return "Bahaya"
    if h < z["aman_bawah"] or h > z["aman_atas"]:
        return "Waspada"
    return "Aman"


def posisi_elevasi(cfg, h, ix):
    """Kalimat posisi elevasi terhadap zona, untuk menjelaskan status dan tindakan."""
    z = zona_status(cfg, ix)
    if h < z["bawah"]:
        return "di bawah batas bawah", "Kurangi pelepasan agar elevasi naik kembali ke batas toleransi."
    if h > z["atas"] + 0.01:
        return "di atas batas atas", "Tambah pelepasan agar elevasi turun kembali ke batas toleransi."
    if h < z["aman_bawah"]:
        return "dekat batas bawah", "Hemat pelepasan dan pantau setiap periode."
    if h > z["aman_atas"]:
        return "dekat batas atas", "Siapkan tambahan pelepasan dan pantau setiap periode."
    return "di zona aman", "Operasi dilanjutkan sesuai ROTW."


def daya_mw(cfg, q, h):
    if cfg["mw"] <= 0:
        return 0.0
    p = 9.81 * 0.86 * min(q, cfg["q_turbin"]) * max(h - cfg["tail"], 0) / 1000
    return min(p, cfg["mw"])


def inflow_normal_total(w, ix):
    cfg = WADUK[w]
    q = cfg["inflow_normal"][ix]
    if cfg["hulu"]:
        q += WADUK[cfg["hulu"]]["inflow_normal"][ix]
    return q


@st.cache_data
def rotw_awal(w):
    """ROTW awal (24 periode, Des I..Nov II): pelepasan yang membawa waduk mengikuti pola
    bila inflow sama dengan debit andalan rencana."""
    cfg = WADUK[w]
    r = []
    for ix in range(N_PERIODE):
        s_awal = vol(cfg, cfg["pola"][ix - 1])
        s_akhir = vol(cfg, cfg["pola"][ix])
        q = FAKTOR_ROTW * inflow_normal_total(w, ix) + (s_awal - s_akhir) * 1e6 / DT_RATA
        r.append(float(np.clip(q, cfg["kebutuhan"][ix], max(cfg["q_turbin"], 30))))
    return r


# =====================================================================
# 3. DATA RIWAYAT (HIPOTETIS): 48 periode (24 bulan) terakhir, konsisten neraca air
# =====================================================================
@st.cache_data
def bangun_riwayat():
    rng = np.random.default_rng(2026)
    bulan = deret_periode(pd.Timestamp("2024-12-01"), 2 * N_PERIODE)   # Des I 2024 s.d. Nov II 2026
    n = len(bulan)
    # Anomali iklim bersama (log). Pertengahan 2026 dibuat condong kering.
    condong = np.where(bulan >= pd.Timestamp("2026-05-01"), -0.15, 0.04)
    anomali = np.zeros(n)
    for i in range(n):
        anomali[i] = RHO * (anomali[i - 1] if i else 0) + (1 - RHO) * condong[i] + rng.normal(0, 0.10)

    riwayat = {}
    for w in ["Sengguruh", "Lahor", "Sutami"]:          # hulu dulu
        cfg = WADUK[w]
        r0 = rotw_awal(w)
        a_lokal = anomali + rng.normal(0, 0.05, n)
        rows = []
        s = vol(cfg, cfg["pola"][-1])                     # awal Des I 2024 = pola akhir Nov II
        for i, b in enumerate(bulan):
            ix = ix_periode(b)
            dt = detik_periode(b)
            lokal = cfg["inflow_normal"][ix] * np.exp(a_lokal[i])
            q_in = lokal + (riwayat[cfg["hulu"]].loc[i, "Outflow"] if cfg["hulu"] else 0.0)
            q_rencana = FAKTOR_ROTW * inflow_normal_total(w, ix)
            s_pola = vol(cfg, cfg["pola"][ix])
            # Operator: sebagian mengikuti ROTW (inersia), sebagian mengejar pola; plus gangguan kecil
            ikut_pola = q_in + 0.8 * (s - s_pola) * 1e6 / dt
            ikut_rotw = r0[ix] + 0.6 * (q_in - q_rencana)
            gangguan = rng.normal(0, 0.035 * cfg["s_eff"]) * 1e6 / dt
            q_out = cfg["inersia"] * ikut_rotw + (1 - cfg["inersia"]) * ikut_pola + gangguan
            q_out = max(q_out, cfg["q_min"])
            s_baru = s + (q_in - q_out) * dt / 1e6
            if s_baru > cfg["s_eff"]:                     # limpas lewat spillway
                q_out += (s_baru - cfg["s_eff"]) * 1e6 / dt
                s_baru = cfg["s_eff"]
            if s_baru < 0.02 * cfg["s_eff"]:
                q_out -= (0.02 * cfg["s_eff"] - s_baru) * 1e6 / dt
                s_baru = 0.02 * cfg["s_eff"]
            h = float(elev(cfg, s_baru))
            hujan = HUJAN_NORMAL[ix] * np.exp(1.3 * anomali[i] + rng.normal(0, 0.12))
            rows.append(dict(Bulan=b, Label=label_periode(b), Inflow=q_in, Inflow_Normal=inflow_normal_total(w, ix),
                             Outflow=q_out, Elevasi=h, Tampungan=s_baru, Anomali=a_lokal[i], Hujan=hujan,
                             PLTA_MW=daya_mw(cfg, q_out, h), Status=status_elevasi(cfg, h, ix)))
            s = s_baru
        riwayat[w] = pd.DataFrame(rows)
    return bulan, riwayat


# =====================================================================
# 4. PRAKIRAAN INFLOW 1-3 BULAN (6 PERIODE SETENGAH BULANAN)
#    Contoh: persistensi anomali + sebaran membesar. Ganti dengan output model
#    (SARIMAX hujan -> debit / HEC-HMS) lewat unggahan CSV di sidebar.
# =====================================================================
def prakiraan_inflow(w, k_ref, riwayat, bulan_riwayat, unggahan=None, n=N_PRAKIRAAN):
    cfg = WADUK[w]
    df_r = riwayat[w]
    a_ref = df_r.loc[k_ref, "Anomali"]
    rows = []
    target = deret_periode(periode_berikut(bulan_riwayat[k_ref]), n)
    for h, b in enumerate(target, start=1):
        ix = ix_periode(b)
        sebar = 0.12 + 0.03 * h
        faktor = np.exp(RHO ** h * a_ref)

        def kuantil(z, w_=w):
            c = WADUK[w_]
            return c["inflow_normal"][ix] * faktor * np.exp(z * sebar)

        p10, p50, p90 = kuantil(-1.2816), kuantil(0), kuantil(1.2816)
        if cfg["hulu"]:
            p10 += kuantil(-1.2816, cfg["hulu"])
            p50 += kuantil(0, cfg["hulu"])
            p90 += kuantil(1.2816, cfg["hulu"])
        sumber = "Model SARIMAX"
        if unggahan is not None and not unggahan.empty:
            cocok = unggahan[(unggahan["waduk"].str.lower() == w.lower()) & (unggahan["periode"] == b.strftime("%Y-%m-%d"))]
            if not cocok.empty:
                p10, p50, p90 = (float(cocok.iloc[0][c]) for c in ("p10", "p50", "p90"))
                sumber = "Data unggahan"
        aktual = np.nan
        k_cek = k_ref + h
        if k_cek < len(df_r):
            aktual = df_r.loc[k_cek, "Inflow"]
        rows.append(dict(Bulan=b, Label=label_periode(b), H=h, P10=p10, P50=p50, P90=p90,
                         Normal=inflow_normal_total(w, ix), Aktual=aktual, Sumber=sumber,
                         Hujan_P50=HUJAN_NORMAL[ix] * np.exp(1.3 * RHO ** h * a_ref)))
    return pd.DataFrame(rows)


HARI_ID = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]
FAKTOR_DAS_HUJAN = {"Sengguruh": 1.00, "Sutami": 0.95, "Lahor": 1.10}


@st.cache_data
def hujan_mingguan(w, tanggal):
    """Hujan harian DAS: 7 hari terakhir (aktual, s.d. hari ini) dan 7 hari ke depan (prakiraan)."""
    hari_ini = pd.Timestamp(tanggal)
    rng = np.random.default_rng(sum(map(ord, w)) * 7919 + hari_ini.toordinal())
    _, riwayat = bangun_riwayat()
    a = riwayat[w]["Anomali"].iloc[-1]
    rows = []
    for d in range(-6, 8):
        tgl = hari_ini + pd.Timedelta(days=d)
        per_periode = HUJAN_NORMAL[ix_periode(tgl)] * FAKTOR_DAS_HUJAN[w]
        normal = per_periode / hari_periode(tgl)
        p = float(np.clip(0.2 + 0.55 * HUJAN_NORMAL[ix_periode(tgl)] / 180, 0.15, 0.8))   # peluang hari hujan
        rerata_basah = normal * np.exp(a) / p
        baris = dict(Tanggal=tgl, Label=f"{HARI_ID[tgl.dayofweek]} {tgl.day}/{tgl.month}", Normal=normal)
        if d <= 0:
            hujan = rng.gamma(0.9, rerata_basah / 0.9) if rng.random() < p else 0.0
            baris.update(Jenis="Aktual", Hujan=hujan, P10=np.nan, P90=np.nan, Peluang=np.nan)
        else:
            peluang = float(np.clip(p * np.exp(0.6 * a) + rng.normal(0, 0.15), 0.05, 0.95))
            p50 = peluang * rerata_basah * rng.uniform(0.7, 1.3)
            baris.update(Jenis="Prakiraan", Hujan=p50, P10=p50 * 0.35, P90=p50 * 2.1 + 2, Peluang=peluang * 100)
        rows.append(baris)
    return pd.DataFrame(rows)


# =====================================================================
# 5. PENYESUAIAN ROTW untuk sisa tahun operasi
# =====================================================================
def jalankan_operasi(cfg, s0, bulan, inflow, rilis_awal, sesuaikan, prioritas_pita=True, kuat=0.6):
    """Simulasi setengah bulanan. Bila sesuaikan=True, pelepasan digeser dari ROTW awal
    ke arah pola dan dipaksa tetap di dalam batas toleransi POW."""
    s = s0
    hasil = []
    for b, q_in, r0 in zip(bulan, inflow, rilis_awal):
        ix = ix_periode(b)
        dt = detik_periode(b)
        bawah, pola, atas = pita(cfg, ix)
        butuh = cfg["kebutuhan"][ix]
        catatan = ""
        r = r0
        if sesuaikan:
            r_ke_pola = q_in + (s - float(vol(cfg, pola))) * 1e6 / dt
            r = r0 + kuat * (r_ke_pola - r0)
            r_min_pita = q_in + (s - float(vol(cfg, atas))) * 1e6 / dt     # agar tidak melewati batas atas
            r_maks_pita = q_in + (s - float(vol(cfg, bawah))) * 1e6 / dt   # agar tidak turun di bawah batas bawah
            r = max(r, r_min_pita)
            if prioritas_pita:
                r = min(r, r_maks_pita)
                if r < butuh:
                    catatan = "Pelepasan dikurangi untuk menjaga batas bawah POW"
            else:
                r = max(min(r, r_maks_pita), butuh)
            r = max(r, cfg["q_min"])
        s_baru = s + (q_in - r) * dt / 1e6
        limpas = 0.0
        if s_baru > cfg["s_eff"]:
            limpas = (s_baru - cfg["s_eff"]) * 1e6 / dt
            r += limpas
            s_baru = cfg["s_eff"]
        if s_baru < 0:
            r = max(r + s_baru * 1e6 / dt, 0)
            s_baru = 0.0
            catatan = "Tampungan efektif habis"
        h = float(elev(cfg, s_baru))
        hasil.append(dict(Bulan=b, Label=label_periode(b), Inflow=q_in, Rilis=r, Kebutuhan=butuh, Limpas=limpas,
                          Elevasi=h, Bawah=bawah, Pola=pola, Atas=atas, Status=status_elevasi(cfg, h, ix),
                          Pemenuhan=min(r / butuh, 1.0) * 100 if butuh else 100.0,
                          Energi_GWh=daya_mw(cfg, r, h) * dt / 3600 / 1000, Catatan=catatan))
        s = s_baru
    return pd.DataFrame(hasil)


@st.cache_data
def analisis(k_ref, kuantil, skenario, prioritas_pita, unggahan):
    bulan_r, riwayat = bangun_riwayat()
    b_ref = bulan_r[k_ref]
    # Horizon = sisa periode tahun operasi (s.d. Nov II). Bila periode acuan = Nov II,
    # rencanakan satu tahun operasi penuh berikutnya (24 periode).
    n_sisa = (N_PERIODE - 1) - ix_periode(b_ref) or N_PERIODE
    horizon = list(deret_periode(periode_berikut(b_ref), n_sisa))
    f_skenario = DEBIT_ANDALAN[skenario]

    keluaran = {}
    for w in URUTAN:
        cfg = WADUK[w]
        fc = prakiraan_inflow(w, k_ref, riwayat, bulan_r, unggahan)
        r0_tahunan = rotw_awal(w)
        r0 = [r0_tahunan[ix_periode(b)] for b in horizon]
        s0 = riwayat[w].loc[k_ref, "Tampungan"]

        def deret_inflow(kol):
            return [fc.loc[i, kol] if i < len(fc) else f_skenario * inflow_normal_total(w, ix_periode(b))
                    for i, b in enumerate(horizon)]

        q = deret_inflow(kuantil)
        if cfg["run_of_river"]:                 # waduk kecil: ROTW = meloloskan inflow + perubahan pola
            r0 = [max(qi + float(vol(cfg, cfg["pola"][ix_periode(b) - 1]) - vol(cfg, cfg["pola"][ix_periode(b)])) * 1e6
                      / detik_periode(b), cfg["q_min"]) for qi, b in zip(q, horizon)]
        awal = jalankan_operasi(cfg, s0, horizon, q, r0, sesuaikan=False)
        sesuai = jalankan_operasi(cfg, s0, horizon, q, r0, sesuaikan=True, prioritas_pita=prioritas_pita)
        kipas = {k: jalankan_operasi(cfg, s0, horizon, deret_inflow(k), r0, sesuaikan=True,
                                     prioritas_pita=prioritas_pita) for k in ("P10", "P90")}
        keluaran[w] = dict(fc=fc, awal=awal, sesuai=sesuai, kipas=kipas, s0=s0)
    return keluaran


# =====================================================================
# 6. LAPORAN PETANI (disimpan di CSV agar operator/PJT bisa membaca)
# =====================================================================
KOLOM_LAPORAN = ["tiket", "waktu", "nama", "kelompok", "desa", "hp", "waduk", "kategori", "tujuan",
                 "pesan", "status", "tanggapan", "waktu_tanggapan"]


def muat_laporan():
    if FILE_LAPORAN.exists():
        return pd.read_csv(FILE_LAPORAN, dtype=str).fillna("")
    return pd.DataFrame(columns=KOLOM_LAPORAN)


def simpan_laporan(df):
    FILE_LAPORAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FILE_LAPORAN, index=False)


def tambah_laporan(data):
    df = muat_laporan()
    nomor = f"T-{len(df) + 1:04d}"
    baris = {k: "" for k in KOLOM_LAPORAN}
    baris.update(data, tiket=nomor, waktu=datetime.now().strftime("%d/%m/%Y %H:%M"), status="Baru")
    simpan_laporan(pd.concat([df, pd.DataFrame([baris])], ignore_index=True))
    return nomor


# =====================================================================
# 7. TAMPILAN: CSS & HELPER
# =====================================================================
FONT = "'Plus Jakarta Sans', 'Segoe UI', Roboto, Arial, sans-serif"
TINTA = "#13303b"
TINTA2 = "#5a6f78"
GARIS = "#e3e9ed"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* Font hanya dipasang di akar aplikasi lalu diwariskan.
   JANGAN menimpa font pada span/div: itu merusak ikon bawaan Streamlit
   (muncul tulisan seperti "keyboard_arrow_down"). */
html, body, .stApp {font-family: 'Plus Jakarta Sans', 'Segoe UI', Roboto, Arial, sans-serif;}
.stApp {background: #f3f6f8; color: #13303b; font-size: 16px;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input, .stApp textarea, .stApp select {font-family: inherit;}
[data-testid="stIconMaterial"], .material-symbols-rounded {font-family: 'Material Symbols Rounded' !important;}
[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.2rem; padding-bottom: 4rem; max-width: 1420px;}
[data-testid="stSidebar"] {background: #ffffff; border-right: 1px solid #e3e9ed;}
p, li {line-height: 1.6;}
[data-testid="stMetricValue"] {font-weight: 700; font-size: 1.6rem;}
[data-testid="stPlotlyChart"] {background: #fff; border: 1px solid #e3e9ed; border-radius: 16px; padding: 6px;}
button[data-baseweb="tab"] p {font-size: 1rem; font-weight: 600;}

/* Header */
.kepala {background: linear-gradient(120deg, #0f2f45 0%, #134b63 70%, #1a6474 100%); color: #fff;
         border-radius: 20px; padding: 22px 28px; display: flex; flex-wrap: wrap; gap: 18px;
         justify-content: space-between; align-items: center; margin-bottom: 18px;}
.kepala h1 {color: #fff; font-size: 1.75rem; font-weight: 800; margin: 0; padding: 0; letter-spacing: -.01em;}
.kepala p {color: #cfe2ea; margin: 4px 0 0; font-size: .98rem;}
.chip-wrap {display: flex; gap: 10px; flex-wrap: wrap;}
.chip {background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.22); border-radius: 12px;
       padding: 8px 14px; min-width: 150px;}
.chip small {display: block; color: #b8d3de; font-size: .8rem;}
.chip b {font-size: 1.02rem; color: #fff;}
.titik {display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; vertical-align: 1px;}

/* Judul bagian */
.bagian {margin: 30px 0 12px;}
.bagian h2 {font-size: 1.35rem; font-weight: 800; color: #13303b; margin: 0; padding: 0;}
.bagian p {color: #5a6f78; margin: 4px 0 0; font-size: .98rem; max-width: 80ch;}

/* Kartu */
.kartu {background: #fff; border: 1px solid #e3e9ed; border-radius: 16px; padding: 16px 18px; margin-bottom: 8px;}
.kartu .lbl {color: #5a6f78; font-size: .92rem; font-weight: 600;}
.kartu .val {font-size: 1.85rem; font-weight: 800; color: #13303b; line-height: 1.25; letter-spacing: -.01em;}
.kartu .val small {font-size: 1rem; font-weight: 600; color: #5a6f78; margin-left: 4px;}
.kartu .ket {color: #5a6f78; font-size: .9rem; margin-top: 2px;}

/* Kartu waduk di ringkasan: foto, data, dan tombol dalam satu bingkai */
[data-testid="stVerticalBlockBorderWrapper"]:has(.wkartu) {background: #ffffff; border: 1px solid #e3e9ed !important;
                                                           border-radius: 18px !important; padding: 6px 4px 4px;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.wkartu) .stButton button {background: #134b63; color: #ffffff;
                                                           border: none; border-radius: 12px; min-height: 44px;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.wkartu) .stButton button:hover {background: #0f2f45; color: #ffffff;}
[data-testid="stVerticalBlockBorderWrapper"]:has(.wkartu) .stButton button p {font-weight: 700; color: #ffffff;}
.wkartu img {width: 100%; height: 180px; object-fit: cover; display: block; border-radius: 12px;}
.wkartu .isi {padding: 14px 4px 2px;}
.wkartu .atas {display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px;}
.wkartu h3 {font-size: 1.2rem; font-weight: 800; margin: 0; padding: 0; color: #13303b; white-space: nowrap;}
.wkartu .baris {display: flex; justify-content: space-between; gap: 10px; font-size: .95rem; padding: 6px 0;
                border-bottom: 1px dashed #e3e9ed;}
.wkartu .baris:last-child {border-bottom: none;}
.wkartu .baris span {color: #5a6f78;}
.wkartu .baris b {color: #13303b; text-align: right; white-space: nowrap;}
.kaki {text-align: center; color: #8a9aa3; font-size: .85rem; margin-top: 40px; padding-top: 16px;
       border-top: 1px solid #e3e9ed;}

/* Pita status */
.status {display: inline-flex; align-items: center; gap: 6px; font-weight: 700; font-size: .9rem;
         padding: 4px 12px; border-radius: 999px; color: var(--w); background: var(--l);}

/* Hero waduk: teks kiri, foto kanan (cocok untuk foto potret maupun lanskap) */
.hero {display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); background: #0f2f45;
       border-radius: 22px; overflow: hidden; margin-bottom: 18px; min-height: 340px;}
.hero .isi {padding: 30px 32px; color: #fff; align-self: center;}
.hero h1 {color: #fff; font-size: 2.1rem; font-weight: 800; margin: 10px 0 6px; padding: 0; letter-spacing: -.01em;}
.hero p {color: #d6e6ec; margin: 0 0 16px; font-size: 1.02rem;}
.hero .fakta {display: flex; flex-wrap: wrap; gap: 8px;}
.hero .fakta div {background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.22); border-radius: 10px;
                  padding: 6px 12px; font-size: .9rem; color: #cfe2ea;}
.hero .fakta b {display: block; font-size: 1rem; color: #fff;}
.hero .foto {position: relative; min-height: 340px; background-size: cover; background-color: #134b63;}
.hero .kredit {position: absolute; right: 12px; bottom: 10px; color: #fff; font-size: .78rem;
               background: rgba(0,0,0,.45); padding: 2px 8px; border-radius: 6px;}
@media (max-width: 900px) {.hero {grid-template-columns: 1fr;} .hero .foto {min-height: 240px;}}

/* Banner EWS */
.ews {border-radius: 16px; padding: 14px 20px; border: 1px solid var(--w); background: var(--l);
      display: flex; gap: 14px; align-items: center; margin-bottom: 16px;}
.ews .ikon {width: 40px; height: 40px; border-radius: 50%; background: var(--w); color: #fff; display: grid;
            place-items: center; font-weight: 800; flex: none;}
.ews b {color: var(--w); font-size: 1.1rem;}

/* Keterangan status */
.ket-status {display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 0 0 18px;}
.ket-status .item {background: var(--l); border: 1px solid var(--w); border-radius: 14px; padding: 12px 16px;}
.ket-status .item b {color: var(--w); font-size: 1.05rem;}
.ket-status .item p {margin: 4px 0 0; font-size: .92rem; color: #13303b;}
.ket-status .item small {display: block; margin-top: 6px; color: #5a6f78; font-size: .85rem; line-height: 1.45;}
@media (max-width: 900px) {.ket-status {grid-template-columns: 1fr;}}

/* Bar zona status per waduk */
.zona {background: #fff; border: 1px solid #e3e9ed; border-radius: 16px; padding: 14px 20px 10px; margin: 0 0 18px;}
.zona .judul {font-weight: 700; color: #13303b;}
.zona .sub {color: #5a6f78; font-size: .9rem; margin-top: 2px;}
.zona .bar {position: relative; display: flex; height: 32px; margin-top: 34px;}
.zona .seg {display: grid; place-items: center; font-size: .82rem; font-weight: 700; color: #fff;}
.zona .seg:first-child {border-radius: 10px 0 0 10px;}
.zona .seg:last-child {border-radius: 0 10px 10px 0;}
.zona .penanda {position: absolute; top: -8px; bottom: -8px; width: 4px; margin-left: -2px; background: #13303b;
                border-radius: 2px;}
.zona .penanda span {position: absolute; bottom: calc(100% + 4px); left: 50%; transform: translateX(-50%);
                     white-space: nowrap; font-size: .82rem; font-weight: 800; color: #13303b;}
.zona .skala {position: relative; height: 20px; margin-top: 12px; font-size: .8rem; color: #5a6f78;}
.zona .skala span {position: absolute; transform: translateX(-50%); white-space: nowrap;}

/* Chat */
.saran {background: #eef6f8; border: 1px solid #cfe3e8; border-radius: 14px; padding: 12px 16px; font-size: .95rem;}
</style>
"""


def html(isi):
    # rapatkan baris agar Markdown tidak mengubah HTML berindentasi menjadi blok kode
    st.markdown("\n".join(b.strip() for b in isi.splitlines() if b.strip()), unsafe_allow_html=True)


def angka(x, d=1):
    """Format angka gaya Indonesia: 1.234,5"""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:,.{d}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def gambar_b64(nama):
    p = ASET / nama
    if not p.exists():
        return None
    return "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()


def pita_status(status):
    s = STATUS[status]
    return f'<span class="status" style="--w:{s["warna"]};--l:{s["latar"]}">{s["ikon"]} {status}</span>'


def keterangan_status():
    """Tiga kartu penjelasan arti status Aman, Waspada, Bahaya."""
    isi = "".join(
        f'<div class="item" style="--w:{STATUS[k]["warna"]};--l:{STATUS[k]["latar"]}">'
        f'<b>{STATUS[k]["ikon"]} {k}</b><p>{STATUS[k]["arti"]}</p>'
        f'<small>Syarat: {STATUS[k]["syarat"]}.<br>Tindakan: {STATUS[k]["tindakan"]}</small></div>'
        for k in ("Aman", "Waspada", "Bahaya"))
    html(f'<div class="ket-status">{isi}</div>')


def bar_zona(cfg, h, ix, label_periode_ini):
    """Bar zona Bahaya-Waspada-Aman-Waspada-Bahaya dengan penanda elevasi saat ini."""
    z = zona_status(cfg, ix)
    m = z["m"]
    lo, total = z["bawah"] - m, (z["atas"] - z["bawah"]) + 2 * m
    pos = lambda e: float(np.clip((e - lo) / total * 100, 0, 100))
    seg = [("Bahaya", m), ("Waspada", m), ("Aman", z["aman_atas"] - z["aman_bawah"]), ("Waspada", m), ("Bahaya", m)]
    bar = "".join(f'<div class="seg" style="width:{w / total * 100:.2f}%;background:{STATUS[k]["warna"]}">{k}</div>'
                  for k, w in seg)
    skala = "".join(f'<span style="left:{pos(e):.2f}%">{angka(e, 2)} m</span>'
                    for e in (z["bawah"], z["aman_bawah"], z["aman_atas"], z["atas"]))
    html(f"""<div class="zona"><div class="judul">Posisi elevasi terhadap zona status · {label_periode_ini}</div>
        <div class="sub">Batas toleransi POW {angka(z['bawah'], 2)}–{angka(z['atas'], 2)} m. Zona waspada = 25% rentang
        ({angka(m, 2)} m) dari batas bawah dan dari batas atas.</div>
        <div class="bar">{bar}<div class="penanda" style="left:{pos(h):.2f}%"><span>▼ {angka(h, 2)} m</span></div></div>
        <div class="skala">{skala}</div></div>""")


def judul_bagian(judul, ket=""):
    html(f'<div class="bagian"><h2>{judul}</h2>{f"<p>{ket}</p>" if ket else ""}</div>')


def kartu(lbl, val, unit="", ket=""):
    html(f'<div class="kartu"><div class="lbl">{lbl}</div><div class="val">{val}<small>{unit}</small></div>'
         f'<div class="ket">{ket}</div></div>')


def tampil(fig, key):
    cfg = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg, key=key, theme=None)
    except TypeError:                                   # Streamlit versi lama
        st.plotly_chart(fig, use_container_width=True, config=cfg, key=key, theme=None)


def bingkai():
    """Wadah berbingkai; versi Streamlit lama tanpa parameter border memakai wadah biasa."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def tombol(label, **kw):
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:                                   # Streamlit versi lama
        return st.button(label, use_container_width=True, **kw)


def tabel(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def gaya(fig, judul, tinggi=420, ket=None):
    teks = f"<b>{judul}</b>" + (f"<br><span style='font-size:13px;color:{TINTA2}'>{ket}</span>" if ket else "")
    fig.update_layout(
        template="plotly_white", height=tinggi, separators=",.",
        title=dict(text=teks, x=0.01, y=0.97, yanchor="top", font=dict(size=17, color=TINTA, family=FONT)),
        font=dict(family=FONT, size=13, color=TINTA),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", hovermode="x unified",
        margin=dict(l=16, r=16, t=88 if ket else 64, b=16),
        legend=dict(orientation="h", yanchor="top", y=-0.2, x=0, font=dict(size=13)),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=GARIS, font=dict(family=FONT, size=13, color=TINTA)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GARIS, tickfont=dict(size=12, color=TINTA2))
    fig.update_yaxes(gridcolor="#edf1f4", zeroline=False, tickfont=dict(size=12, color=TINTA2),
                     title_font=dict(size=13, color=TINTA2))
    return fig


def rgba(hex_, a):
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


# =====================================================================
# 8. GRAFIK
# =====================================================================
def grafik_peta_ws(status_now, fokus):
    sumber = gambar_b64(PETA["file"])
    fig = go.Figure()
    if sumber:
        fig.add_layout_image(dict(
            source=sumber, xref="x", yref="y", x=PETA["lon_kiri"], y=PETA["lat_atas"],
            sizex=PETA["lon_kanan"] - PETA["lon_kiri"], sizey=PETA["lat_atas"] - PETA["lat_bawah"],
            sizing="stretch", layer="below"))
    for w in URUTAN:
        cfg = WADUK[w]
        st_ = STATUS[status_now[w]]
        fig.add_trace(go.Scatter(
            x=[cfg["lon"]], y=[cfg["lat"]], mode="markers", name=w,
            marker=dict(size=20, color=cfg["warna"], line=dict(color="#ffffff", width=3)),
            hovertemplate=(f"<b>{cfg['judul']}</b><br>{cfg['lokasi']}<br>"
                           f"Status: {status_now[w]}<br>%{{y:.4f}}°, %{{x:.4f}}°<extra></extra>")))
        geser = {"Sengguruh": (60, 46), "Sutami": (-70, 50), "Lahor": (-40, -56)}[w]
        fig.add_annotation(x=cfg["lon"], y=cfg["lat"], text=f"<b>{w}</b><br>{st_['ikon']} {status_now[w]}",
                           showarrow=True, arrowhead=0, arrowwidth=1.5, arrowcolor=cfg["warna"],
                           ax=geser[0], ay=geser[1], bgcolor="#ffffff", bordercolor=cfg["warna"], borderwidth=2,
                           borderpad=5, font=dict(size=13, color=TINTA, family=FONT), align="left")
    if fokus:
        xr, yr = [112.30, 112.70], [-8.30, -8.03]
    else:
        xr, yr = [PETA["lon_kiri"], PETA["lon_kanan"]], [PETA["lat_bawah"], PETA["lat_atas"]]
    fig.update_xaxes(range=xr, showgrid=False, zeroline=False, visible=False)
    fig.update_yaxes(range=yr, showgrid=False, zeroline=False, visible=False, scaleanchor="x", scaleratio=1)
    fig.update_layout(height=560 if fokus else 600, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
                      paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", dragmode="pan",
                      hoverlabel=dict(bgcolor="#ffffff", font=dict(family=FONT, size=13)))
    return fig


def grafik_peta_interaktif(status_now):
    lat = [WADUK[w]["lat"] for w in URUTAN]
    lon = [WADUK[w]["lon"] for w in URUTAN]
    teks = [f"<b>{WADUK[w]['judul']}</b><br>{WADUK[w]['lokasi']}<br>Status: {status_now[w]}" for w in URUTAN]
    warna = [WADUK[w]["warna"] for w in URUTAN]
    pusat = dict(lat=-8.16, lon=112.49)
    if hasattr(go, "Scattermap"):                      # plotly >= 5.24 (tanpa token)
        fig = go.Figure(go.Scattermap(lat=lat, lon=lon, mode="markers+text", text=URUTAN, textposition="top right",
                                      marker=dict(size=18, color=warna), customdata=teks,
                                      textfont=dict(size=14, color=TINTA),
                                      hovertemplate="%{customdata}<extra></extra>"))
        fig.update_layout(map=dict(style="open-street-map", center=pusat, zoom=11.2))
    else:
        fig = go.Figure(go.Scattermapbox(lat=lat, lon=lon, mode="markers+text", text=URUTAN,
                                         textposition="top right", marker=dict(size=18, color=warna),
                                         customdata=teks, hovertemplate="%{customdata}<extra></extra>"))
        fig.update_layout(mapbox=dict(style="open-street-map", center=pusat, zoom=11.2))
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def grafik_prakiraan(w, hasil, riwayat, k_ref):
    cfg = WADUK[w]
    hist = riwayat[w].iloc[max(0, k_ref - (N_PERIODE - 1)): k_ref + 1]
    fc = hasil[w]["fc"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=hist["Label"], y=hist["Inflow"], name="Inflow aktual",
                         marker=dict(color=rgba(cfg["warna"], .75), cornerradius=4),
                         hovertemplate="%{y:.1f} m³/s"))
    semua_label = list(hist["Label"]) + list(fc["Label"])
    normal = list(hist["Inflow_Normal"]) + list(fc["Normal"])
    fig.add_trace(go.Scatter(x=semua_label, y=normal, name="Rata-rata normal", mode="lines",
                             line=dict(color="#8a9aa3", width=2, dash="dot", shape="hvh"),
                             hovertemplate="%{y:.1f} m³/s"))
    x_fc = [hist["Label"].iloc[-1]] + list(fc["Label"])
    y0 = hist["Inflow"].iloc[-1]
    fig.add_trace(go.Scatter(x=x_fc, y=[y0] + list(fc["P90"]), mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x_fc, y=[y0] + list(fc["P10"]), mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=rgba(cfg["warna"], .16), name="Rentang P10–P90",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x_fc, y=[y0] + list(fc["P50"]), name="Prakiraan (P50)", mode="lines+markers",
                             line=dict(color=cfg["warna"], width=3),
                             marker=dict(size=10, color="#ffffff", line=dict(color=cfg["warna"], width=3)),
                             hovertemplate="%{y:.1f} m³/s"))
    if fc["Aktual"].notna().any():
        cek = fc[fc["Aktual"].notna()]
        fig.add_trace(go.Scatter(x=cek["Label"], y=cek["Aktual"], name="Kenyataan (uji balik)", mode="markers",
                                 marker=dict(size=13, symbol="diamond", color=TINTA),
                                 hovertemplate="%{y:.1f} m³/s"))
    gaya(fig, f"Prakiraan inflow 1–3 bulan (6 periode setengah bulan) · Waduk {w}", tinggi=430,
         ket="Batang = 24 periode (setahun) terakhir. Garis tebal = prakiraan tengah, area = kemungkinan rentang.")
    fig.update_yaxes(title="Inflow (m³/s)", rangemode="tozero")
    return fig


def grafik_elevasi(w, hasil, riwayat, k_ref, tinggi=470, ringkas=False):
    cfg = WADUK[w]
    hist = riwayat[w].iloc[max(0, k_ref - (N_PERIODE - 1)): k_ref + 1]
    aw, ss = hasil[w]["awal"], hasil[w]["sesuai"]
    kip = hasil[w]["kipas"]
    x_h = list(hist["Label"])
    x_p = list(ss["Label"])
    batas = [pita(cfg, ix_periode(b)) for b in list(hist["Bulan"]) + list(ss["Bulan"])]
    x_all = x_h + x_p
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_all, y=[b[2] for b in batas], mode="lines", line=dict(width=0, shape="spline"),
                             showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x_all, y=[b[0] for b in batas], mode="lines", line=dict(width=0, shape="spline"),
                             fill="tonexty", fillcolor="rgba(31,138,76,.10)", name="Batas toleransi POW",
                             hovertemplate="batas bawah %{y:.2f} m"))
    fig.add_trace(go.Scatter(x=x_all, y=[b[1] for b in batas], name="Kurva POW", mode="lines",
                             line=dict(color="#1f8a4c", width=1.6, dash="dash", shape="spline"),
                             hovertemplate="POW %{y:.2f} m"))
    fig.add_trace(go.Scatter(x=x_h, y=hist["Elevasi"], name="Elevasi aktual", mode="lines+markers",
                             line=dict(color=TINTA, width=3), marker=dict(size=7),
                             hovertemplate="aktual %{y:.2f} m"))
    sambung_x = [x_h[-1]] + x_p
    h0 = hist["Elevasi"].iloc[-1]
    n_kip = min(N_PRAKIRAAN, len(ss))
    fig.add_trace(go.Scatter(x=sambung_x[:n_kip + 1], y=[h0] + list(kip["P90"]["Elevasi"][:n_kip]),
                             mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=sambung_x[:n_kip + 1], y=[h0] + list(kip["P10"]["Elevasi"][:n_kip]),
                             mode="lines", line=dict(width=0), fill="tonexty", fillcolor=rgba(cfg["warna"], .18),
                             name="Rentang proyeksi (P10–P90)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=sambung_x, y=[h0] + list(aw["Elevasi"]), name="Proyeksi bila ROTW awal",
                             mode="lines", line=dict(color="#97a6ae", width=2.2, dash="dot"),
                             hovertemplate="ROTW awal %{y:.2f} m"))
    fig.add_trace(go.Scatter(x=sambung_x, y=[h0] + list(ss["Elevasi"]), name="Proyeksi ROTW disesuaikan",
                             mode="lines+markers", line=dict(color=cfg["warna"], width=3.2),
                             marker=dict(size=8, color=[STATUS[s]["warna"] for s in ["Aman"] + list(ss["Status"])],
                                         line=dict(color="#ffffff", width=1.5)),
                             hovertemplate="disesuaikan %{y:.2f} m"))
    fig.add_vline(x=len(x_h) - 1, line_width=1.5, line_dash="dash", line_color="#8a9aa3")
    fig.add_annotation(x=len(x_h) - 1, y=1, yref="paper", text=" prakiraan →", xanchor="left", yanchor="top",
                       showarrow=False, font=dict(size=12, color=TINTA2))
    if ringkas:
        gaya(fig, f"Waduk {w}", tinggi=tinggi)
        fig.update_layout(showlegend=False, margin=dict(l=10, r=10, t=50, b=10))
    else:
        gaya(fig, f"Elevasi aktual vs proyeksi · Waduk {w}", tinggi=tinggi,
             ket="Area hijau = batas toleransi POW. Garis putus abu = bila ROTW awal dipertahankan.")
    fig.update_xaxes(tickangle=-45 if len(x_all) > 14 else 0)
    fig.update_yaxes(title=None if ringkas else "Elevasi (m)")
    return fig


def grafik_rotw(w, hasil):
    cfg = WADUK[w]
    aw, ss = hasil[w]["awal"], hasil[w]["sesuai"]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=aw["Label"], y=aw["Rilis"], name="ROTW awal", marker=dict(color="#c6d1d7", cornerradius=4),
                         hovertemplate="%{y:.1f} m³/s"))
    fig.add_trace(go.Bar(x=ss["Label"], y=ss["Rilis"], name="ROTW disesuaikan",
                         marker=dict(color=cfg["warna"], cornerradius=4), hovertemplate="%{y:.1f} m³/s"))
    fig.add_trace(go.Scatter(x=ss["Label"], y=ss["Kebutuhan"], name="Kebutuhan hilir", mode="lines",
                             line=dict(color="#c0392b", width=2, shape="hvh"), hovertemplate="%{y:.1f} m³/s"))
    fig.add_trace(go.Scatter(x=ss["Label"], y=ss["Inflow"], name="Inflow dipakai", mode="lines+markers",
                             line=dict(color=TINTA, width=1.6, dash="dot"), marker=dict(size=6),
                             hovertemplate="%{y:.1f} m³/s"))
    gaya(fig, f"Rencana pelepasan (outflow) per periode setengah bulan · Waduk {w}", tinggi=430,
         ket="Abu = ROTW awal, berwarna = hasil penyesuaian agar elevasi tetap di dalam batas toleransi POW.")
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    fig.update_yaxes(title="Outflow (m³/s)", rangemode="tozero")
    return fig


def grafik_prakiraan_kaskade(hasil):
    fig = go.Figure()
    for w in URUTAN:
        fc = hasil[w]["fc"]
        fig.add_trace(go.Bar(
            x=fc["Label"], y=fc["P50"], name=w, marker=dict(color=WARNA_WADUK[w], cornerradius=4),
            error_y=dict(type="data", symmetric=False, array=fc["P90"] - fc["P50"], arrayminus=fc["P50"] - fc["P10"],
                         color="#5a6f78", thickness=1.5, width=6),
            customdata=np.stack([fc["P10"], fc["P90"], fc["P50"] / fc["Normal"] * 100], axis=1),
            hovertemplate=f"<b>{w}</b> %{{y:.1f}} m³/s<br>rentang %{{customdata[0]:.1f}}–%{{customdata[1]:.1f}}"
                          f"<br>%{{customdata[2]:.0f}}% dari normal<extra></extra>"))
    gaya(fig, "Prakiraan inflow 3 bulan (6 periode) ke depan, ketiga waduk", tinggi=420,
         ket="Batang = prakiraan tengah (P50), garis kecil = rentang P10–P90. Inflow Sutami sudah termasuk aliran dari Sengguruh.")
    fig.update_layout(barmode="group", bargap=0.3, hovermode="closest")
    fig.update_yaxes(title="Inflow (m³/s)", rangemode="tozero")
    return fig


WARNA_WADUK = {w: WADUK[w]["warna"] for w in URUTAN}


def _jejak_hujan(fig, w, df, row=None, col=None, legenda=True):
    akt, fc = df[df["Jenis"] == "Aktual"], df[df["Jenis"] == "Prakiraan"]
    kw = dict(row=row, col=col) if row else {}
    fig.add_trace(go.Bar(x=akt["Label"], y=akt["Hujan"], name="Hujan tercatat", showlegend=legenda,
                         marker=dict(color="#0784a0", cornerradius=4), legendgroup="a",
                         hovertemplate="tercatat %{y:.1f} mm<extra></extra>"), **kw)
    fig.add_trace(go.Bar(x=fc["Label"], y=fc["Hujan"], name="Prakiraan hujan", showlegend=legenda,
                         marker=dict(color="rgba(7,132,160,.32)", line=dict(color="#0784a0", width=1.5), cornerradius=4),
                         legendgroup="b",
                         error_y=dict(type="data", symmetric=False, array=fc["P90"] - fc["Hujan"],
                                      arrayminus=fc["Hujan"] - fc["P10"], color="#5a6f78", thickness=1.2, width=4),
                         customdata=np.stack([fc["P10"], fc["P90"], fc["Peluang"]], axis=1),
                         hovertemplate=("prakiraan %{y:.1f} mm (%{customdata[0]:.1f}–%{customdata[1]:.1f})"
                                        "<br>peluang hujan %{customdata[2]:.0f}%<extra></extra>")), **kw)
    fig.add_trace(go.Scatter(x=df["Label"], y=df["Normal"], name="Rata-rata harian normal", mode="lines",
                             showlegend=legenda, legendgroup="c", line=dict(color="#8a9aa3", width=1.6, dash="dot"),
                             hovertemplate="normal %{y:.1f} mm<extra></extra>"), **kw)
    fig.add_vline(x=6.5, line_width=1.5, line_dash="dash", line_color="#8a9aa3", **kw)


def grafik_hujan_waduk(w, df):
    fig = go.Figure()
    _jejak_hujan(fig, w, df)
    fig.add_annotation(x=6.5, y=1, yref="paper", text=" prakiraan →", xanchor="left", yanchor="top",
                       showarrow=False, font=dict(size=12, color=TINTA2))
    gaya(fig, f"Hujan harian DAS Waduk {w}: 7 hari terakhir dan 7 hari ke depan", tinggi=400,
         ket="Batang penuh = hujan tercatat. Batang muda = prakiraan, garis kecil = kemungkinan rentang.")
    fig.update_layout(bargap=0.25, hovermode="x unified")
    fig.update_yaxes(title="Curah hujan (mm/hari)", rangemode="tozero")
    return fig


def grafik_hujan_kaskade(data_hujan):
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=[f"DAS {w}" for w in URUTAN])
    for i, w in enumerate(URUTAN, start=1):
        _jejak_hujan(fig, w, data_hujan[w], row=1, col=i, legenda=(i == 1))
    gaya(fig, "Hujan seminggu terakhir dan prakiraan seminggu ke depan", tinggi=400,
         ket="Garis putus memisahkan data tercatat (kiri) dan prakiraan (kanan).")
    for ann in fig.layout.annotations:
        ann.update(font=dict(size=14, color=TINTA))
    fig.update_layout(bargap=0.2, hovermode="x unified")
    fig.update_xaxes(tickangle=-60, tickfont=dict(size=10))
    fig.update_yaxes(title="mm/hari", rangemode="tozero", row=1, col=1)
    return fig


def ringkas_hujan(df):
    akt, fc = df[df["Jenis"] == "Aktual"], df[df["Jenis"] == "Prakiraan"]
    besar = akt.loc[akt["Hujan"].idxmax()]
    return dict(total_lalu=akt["Hujan"].sum(), hari_hujan=int((akt["Hujan"] >= 1).sum()),
                terbesar=besar["Hujan"], tgl_terbesar=besar["Label"], normal_lalu=akt["Normal"].sum(),
                total_depan=fc["Hujan"].sum(), depan_p10=fc["P10"].sum(), depan_p90=fc["P90"].sum(),
                peluang_besok=fc["Peluang"].iloc[0], hari_hujan_depan=int((fc["Peluang"] >= 50).sum()))





# =====================================================================
# 9. CHATBOT PETANI (berbasis aturan, berjalan tanpa API/internet)
# =====================================================================
def kenali_waduk(teks):
    if "sengguruh" in teks:
        return "Sengguruh"
    if "lahor" in teks:
        return "Lahor"
    return "Sutami"            # default: waduk utama pemasok irigasi


def kenali_bulan(teks, fc):
    """Indeks periode prakiraan yang ditanyakan. 'Januari II' = periode II; tanpa I/II = periode I."""
    for i, nama in enumerate(BULAN_PANJANG):
        if nama in teks:
            cocok = fc[fc["Bulan"].dt.month == i + 1]
            if cocok.empty:
                return None
            if re.search(nama + r"\s+(ii|2)\b", teks) and len(cocok) > 1:
                return int(cocok.index[1])
            return int(cocok.index[0])
    if re.search(r"(3|tiga) bulan", teks):
        return min(5, len(fc) - 1)
    if re.search(r"(2|dua) bulan", teks):
        return min(3, len(fc) - 1)
    if re.search(r"bulan depan", teks):       # periode I pada bulan setelah bulan periode acuan
        acuan = fc["Bulan"].iloc[0] - pd.Timedelta(days=1)
        cocok = fc[fc["Bulan"].dt.month == acuan.month % 12 + 1]
        return int(cocok.index[0]) if not cocok.empty else 0
    return 0


def jawab(pertanyaan, hasil, riwayat, k_ref):
    t = pertanyaan.lower()
    w = kenali_waduk(t)
    fc = hasil[w]["fc"]
    ss = hasil[w]["sesuai"]
    now = riwayat[w].loc[k_ref]

    tiket = re.search(r"\bt-?(\d{3,4})\b", t)
    if tiket or "tiket" in t or "status laporan" in t:
        if not tiket:
            return "Tuliskan nomor tiketnya ya, contoh: **cek tiket T-0001**."
        nomor = f"T-{int(tiket.group(1)):04d}"
        df = muat_laporan()
        baris = df[df["tiket"] == nomor]
        if baris.empty:
            return f"Tiket **{nomor}** belum ditemukan. Pastikan nomornya sesuai dengan yang diberikan saat melapor."
        b = baris.iloc[0]
        balasan = f"\n\nTanggapan petugas: _{b['tanggapan']}_" if b["tanggapan"] else "\n\nBelum ada tanggapan tertulis."
        return f"Tiket **{nomor}** ({b['kategori']}) saat ini berstatus **{b['status']}**.{balasan}"

    if any(k in t for k in ["lapor", "keluhan", "hubungi", "operator", "pjt", "petugas", "aduan", "rusak", "mengadu"]):
        st.session_state["buka_form"] = True
        return ("Baik, laporan Bapak/Ibu akan saya teruskan ke **operator bendungan** dan **PJT I**. "
                "Silakan isi formulir **Kirim laporan** di samping. Setelah terkirim, Anda akan mendapat nomor tiket "
                "untuk memantau tanggapannya di sini.")

    if any(k in t for k in ["hujan", "cuaca", "gerimis"]):
        rh = ringkas_hujan(hujan_mingguan(w, pd.Timestamp.today().normalize().strftime("%Y-%m-%d")))
        return (f"Hujan di DAS Waduk **{w}** selama 7 hari terakhir sekitar **{angka(rh['total_lalu'])} mm** "
                f"({rh['hari_hujan']} hari hujan, {rh['total_lalu'] / rh['normal_lalu'] * 100:.0f}% dari normal). "
                f"Prakiraan 7 hari ke depan sekitar **{angka(rh['total_depan'])} mm** "
                f"(kemungkinan {angka(rh['depan_p10'])}–{angka(rh['depan_p90'])} mm). "
                f"Peluang hujan besok **{rh['peluang_besok']:.0f}%**.")

    if any(k in t for k in ["tanam", "padi", "palawija", "jagung", "kedelai", "musim"]):
        rasio = (fc["P50"] / fc["Normal"]).mean() * 100
        if rasio >= 95:
            saran = "Pasokan air diperkirakan **cukup**. Tanam padi bisa dilakukan sesuai jadwal Komisi Irigasi."
        elif rasio >= 80:
            saran = ("Pasokan air diperkirakan **agak berkurang**. Padi masih bisa, tetapi kemungkinan dengan "
                     "**sistem giliran**. Pertimbangkan palawija di petak ujung (hilir) saluran.")
        else:
            saran = ("Pasokan air diperkirakan **jauh di bawah normal**. Disarankan **palawija** (jagung, kedelai, "
                     "kacang hijau) yang lebih hemat air, dan koordinasikan giliran dengan P3A.")
        return (f"Rata-rata prakiraan inflow Waduk {w} tiga bulan ke depan sekitar **{rasio:.0f}% dari normal**. "
                f"{saran}\n\n_Keputusan akhir pola tanam tetap mengikuti rapat Komisi Irigasi dan PJT I._")

    if any(k in t for k in ["irigasi", "jadwal", "giliran", "jatah", "pembagian", "sawah", "saluran"]):
        baris = []
        for i in range(min(N_PRAKIRAAN, len(ss))):
            r = hasil["Sutami"]["sesuai"].iloc[i]
            lh = hasil["Lahor"]["sesuai"].iloc[i]
            butuh = r["Kebutuhan"] - AIR_BAKU_SUTAMI + lh["Kebutuhan"]
            irigasi = min(max(r["Rilis"] - AIR_BAKU_SUTAMI, 0) + lh["Rilis"], butuh)
            pct = irigasi / butuh * 100
            baris.append(f"- **{r['Label']}**: {angka(irigasi)} dari kebutuhan {angka(butuh)} m³/s "
                         f"(**{pct:.0f}%** terpenuhi)")
        catatan = ("\n\nBila pemenuhan di bawah 90%, kemungkinan diberlakukan **giliran**. Jadwal rinci per "
                   "petak diumumkan juru pengairan/P3A setempat.")
        return "Perkiraan pasokan irigasi dari Sutami + Lahor (sesuai ROTW yang disesuaikan):\n\n" + "\n".join(baris) + catatan

    if any(k in t for k in ["status", "elevasi", "muka air", "tinggi air", "kondisi", "aman", "penuh", "kering"]):
        bawah, pola, atas = pita(WADUK[w], ix_periode(now["Bulan"]))
        return (f"Kondisi Waduk **{w}** ({now['Label']}): elevasi **{angka(now['Elevasi'], 2)} m**, "
                f"pola rencana {angka(pola, 2)} m (batas toleransi {angka(bawah, 2)}–{angka(atas, 2)} m). "
                f"Status: **{now['Status']}**. {STATUS[now['Status']]['arti']}")

    if any(k in t for k in ["inflow", "debit", "air masuk", "aliran", "pasokan", "berapa air", "air waduk", "prediksi",
                            "prakiraan", "ramalan"]) or ("berapa" in t and "air" in t):
        i = kenali_bulan(t, fc)
        if i is None:
            bulan_ada = ", ".join(fc["Label"])
            return f"Prakiraan baru tersedia untuk {bulan_ada}. Coba tanyakan salah satu periode itu ya."
        r = fc.iloc[i]
        persen = r["P50"] / r["Normal"] * 100
        kata = "di atas" if persen > 105 else ("di bawah" if persen < 95 else "mendekati")
        return (f"Prakiraan air masuk (inflow) Waduk **{w}** periode **{r['Label']}** sekitar "
                f"**{angka(r['P50'])} m³/s**, kemungkinan antara {angka(r['P10'])}–{angka(r['P90'])} m³/s. "
                f"Itu **{kata} normal** ({persen:.0f}% dari rata-rata {angka(r['Normal'])} m³/s).")

    if any(k in t for k in ["halo", "hai", "assalam", "selamat", "permisi", "terima kasih", "matur"]):
        return "Halo, Bapak/Ibu. Silakan tanyakan soal air waduk, jadwal irigasi, atau sampaikan laporan ke petugas."

    return ("Maaf, saya belum paham pertanyaannya. Saya bisa membantu:\n\n"
            "- **Prakiraan inflow**, contoh: _berapa inflow Sutami bulan depan?_ atau _inflow Lahor januari II_\n"
            "- **Kondisi waduk**, contoh: _bagaimana status Waduk Lahor?_\n"
            "- **Hujan seminggu**, contoh: _bagaimana hujan minggu ini di Sengguruh?_\n"
            "- **Jatah irigasi**, contoh: _jadwal irigasi 3 bulan ke depan_\n"
            "- **Saran tanam**, contoh: _sebaiknya tanam padi atau palawija?_\n"
            "- **Lapor ke operator/PJT**, contoh: _saya mau lapor saluran rusak_\n"
            "- **Cek laporan**, contoh: _cek tiket T-0001_")


# =====================================================================
# 10. SIDEBAR & DATA
# =====================================================================
html(CSS)
bulan_r, riwayat = bangun_riwayat()
HALAMAN = ["Halaman utama"] + [f"Waduk {w}" for w in URUTAN] + ["Si Lana (asisten petani)",
                                                                    "Panel operator & PJT"]


def pindah(hal):
    st.session_state["halaman"] = hal


with st.sidebar:
    html(f"<div style='font-size:1.4rem;font-weight:800;color:{TINTA}'>💧 {APP_NAME}</div>"
         f"<div style='color:{TINTA2};font-size:.92rem;margin:2px 0 14px'>{APP_SUB}</div>")
    halaman = st.radio("Halaman", HALAMAN, key="halaman")
    st.divider()
    st.markdown("**Pengaturan analisis**")
    label_r = [label_periode(b) for b in bulan_r]
    pilih = st.select_slider("Periode acuan (data aktual terakhir)", options=label_r[-N_PERIODE:], value=label_r[-1],
                             help="Geser ke periode sebelumnya untuk uji balik: prakiraan dibandingkan dengan kenyataan.")
    k_ref = label_r.index(pilih)
    kuantil = st.radio("Inflow 1–3 bulan (6 periode) yang dipakai", ["P50", "P10"], horizontal=True,
                       format_func=lambda x: "Tengah (P50)" if x == "P50" else "Kering (P10)",
                       help="P10 = uji ketahanan bila kenyataan lebih kering dari prakiraan tengah.")
    skenario = st.selectbox("Debit untuk periode ke-7 dan seterusnya", list(DEBIT_ANDALAN.keys()), index=2)
    prioritas_pita = st.toggle("Utamakan batas toleransi POW", value=True,
                               help="Aktif: pelepasan dikurangi bila perlu agar elevasi tidak turun di bawah batas toleransi. "
                                    "Mati: kebutuhan hilir dipenuhi lebih dulu.")
    with st.expander("Unggah prakiraan inflow (CSV)"):
        berkas = st.file_uploader("Pilih file CSV", type="csv", label_visibility="collapsed",
                                  help="Kolom: waduk, periode (tanggal awal periode YYYY-MM-DD: tgl 01 = periode I, "
                                       "tgl 16 = periode II), p10, p50, p90 dalam m³/s. "
                                       "Inflow Sutami adalah total, termasuk aliran dari Sengguruh.")
        contoh = pd.DataFrame([{"waduk": w, "periode": p.strftime("%Y-%m-%d"), "p10": "", "p50": "", "p90": ""}
                               for w in URUTAN for p in deret_periode(periode_berikut(bulan_r[-1]), N_PRAKIRAAN)])
        st.download_button("Unduh templat CSV", contoh.to_csv(index=False).encode("utf-8"),
                           file_name="templat_prakiraan_inflow.csv", mime="text/csv")

unggahan = None
if berkas is not None:
    try:
        unggahan = pd.read_csv(berkas)
        unggahan.columns = [c.strip().lower() for c in unggahan.columns]
        if "periode" not in unggahan.columns and "tanggal_awal" in unggahan.columns:
            unggahan = unggahan.rename(columns={"tanggal_awal": "periode"})
        unggahan = unggahan.dropna(subset=["p10", "p50", "p90"])
        unggahan["periode"] = [awal_periode(t).strftime("%Y-%m-%d") for t in pd.to_datetime(unggahan["periode"])]
        st.sidebar.success(f"{len(unggahan)} baris prakiraan dipakai.")
    except Exception as e:                                  # format salah -> pakai model contoh
        st.sidebar.error(f"File tidak bisa dibaca ({e}). Prakiraan tetap memakai model SARIMAX.")
        unggahan = None

hasil = analisis(k_ref, kuantil, skenario, prioritas_pita, unggahan)
status_now = {w: riwayat[w].loc[k_ref, "Status"] for w in URUTAN}
HARI_INI = pd.Timestamp.today().normalize()
hujan7 = {w: hujan_mingguan(w, HARI_INI.strftime("%Y-%m-%d")) for w in URUTAN}
horizon_txt = f"{hasil['Sutami']['sesuai']['Label'].iloc[0]} – {hasil['Sutami']['sesuai']['Label'].iloc[-1]}"


def kepala(judul, sub):
    chips = "".join(
        f'<div class="chip"><small>{w}</small><b><span class="titik" style="background:{STATUS[status_now[w]]["warna"]}">'
        f'</span>{status_now[w]} · {angka(riwayat[w].loc[k_ref, "Elevasi"], 2)} m</b></div>' for w in URUTAN)
    html(f'<div class="kepala"><div><h1>{judul}</h1><p>{sub}</p></div><div class="chip-wrap">{chips}</div></div>')


# =====================================================================
# 11. HALAMAN: Halaman utama
# =====================================================================
def halaman_ringkasan():
    kepala(APP_NAME, f"Data aktual s.d. {pilih} · rencana operasi {horizon_txt}")

    # EWS gabungan
    urut = ["Bahaya", "Waspada", "Aman"]
    terburuk = min(status_now.values(), key=urut.index)
    kena = [w for w in URUTAN if status_now[w] == terburuk]
    s = STATUS[terburuk]
    pesan = ("Semua waduk berada di dalam batas toleransi POW." if terburuk == "Aman"
             else f"Perlu perhatian: {', '.join(kena)}. Lihat penyesuaian ROTW di dashboard masing-masing waduk.")
    html(f'<div class="ews" style="--w:{s["warna"]};--l:{s["latar"]}"><div class="ikon">{s["ikon"]}</div>'
         f'<div><b>Peringatan dini: {terburuk}</b><br>{pesan}</div></div>')
    keterangan_status()

    cols = st.columns(3)
    for col, w in zip(cols, URUTAN):
        cfg = WADUK[w]
        now = riwayat[w].loc[k_ref]
        fc1 = hasil[w]["fc"].iloc[0]
        bawah, pola, atas = pita(cfg, ix_periode(now["Bulan"]))
        foto = gambar_b64(cfg["foto"])
        img = f'<img src="{foto}" alt="Foto {cfg["judul"]}" style="object-position:{cfg["posisi_foto"]}">' if foto else ""
        with col:
            with bingkai():
                html(f"""<div class="wkartu">{img}<div class="isi">
                    <div class="atas"><h3>Bendungan {w}</h3>{pita_status(now['Status'])}</div>
                    <div class="baris"><span>Elevasi aktual</span><b>{angka(now['Elevasi'], 2)} m</b></div>
                    <div class="baris"><span>Kurva POW</span><b>{angka(pola, 2)} m</b></div>
                    <div class="baris"><span>Batas toleransi POW</span><b>{angka(bawah, 2)}–{angka(atas, 2)} m</b></div>
                    <div class="baris"><span>Zona aman</span><b>{angka(zona_status(cfg, ix_periode(now['Bulan']))['aman_bawah'], 2)}–{angka(zona_status(cfg, ix_periode(now['Bulan']))['aman_atas'], 2)} m</b></div>
                    <div class="baris"><span>Prakiraan inflow {fc1['Label']}</span><b>{angka(fc1['P50'])} m³/s</b></div>
                    <div class="baris"><span>Dibanding normal</span><b>{fc1['P50'] / fc1['Normal'] * 100:.0f}%</b></div>
                    <div class="baris"><span>Outflow periode ini</span><b>{angka(now['Outflow'])} m³/s</b></div>
                    </div></div>""")
                tombol(f"Buka dashboard {w}", key=f"buka_{w}", on_click=pindah, args=(f"Waduk {w}",))

    judul_bagian("Letak waduk di Wilayah Sungai Brantas",
                 "Titik berwarna menandai posisi bendungan. Geser dan perbesar peta untuk melihat detail.")
    t1, t2 = st.tabs(["Peta WS Brantas", "Peta jalan (interaktif)"])
    with t1:
        fokus = st.toggle("Perbesar ke lokasi tiga waduk", value=False)
        tampil(grafik_peta_ws(status_now, fokus), key="peta_ws")
        st.caption(f"Sumber peta dasar: {PETA['sumber']}.")
    with t2:
        tampil(grafik_peta_interaktif(status_now), key="peta_osm")
        st.caption("Peta dasar © OpenStreetMap contributors.")

    judul_bagian("Hujan seminggu terakhir dan prakiraan seminggu ke depan",
                 f"Curah hujan harian rata-rata DAS tiap waduk, {hujan7['Sutami']['Label'].iloc[0]} sampai "
                 f"{hujan7['Sutami']['Label'].iloc[-1]}.")
    tampil(grafik_hujan_kaskade(hujan7), key="hujan_kaskade")
    tabel(pd.DataFrame([{
        "DAS waduk": w,
        "Hujan 7 hari terakhir (mm)": round(r["total_lalu"], 1),
        "Dibanding normal": f"{r['total_lalu'] / r['normal_lalu'] * 100:.0f}%",
        "Hari hujan": f"{r['hari_hujan']} dari 7",
        "Prakiraan 7 hari ke depan (mm)": round(r["total_depan"], 1),
        "Kemungkinan rentang (mm)": f"{angka(r['depan_p10'])}–{angka(r['depan_p90'])}",
        "Peluang hujan besok": f"{r['peluang_besok']:.0f}%",
    } for w, r in ((w, ringkas_hujan(hujan7[w])) for w in URUTAN)]))

    judul_bagian("Prakiraan inflow dan dampaknya pada elevasi",
                 "Prakiraan 1–3 bulan (6 periode setengah bulan) dibandingkan dengan elevasi aktual tiap waduk "
                 "dan batas toleransi POW.")
    tampil(grafik_prakiraan_kaskade(hasil), key="fc_kaskade")
    cols = st.columns(3)
    for col, w in zip(cols, URUTAN):
        with col:
            tampil(grafik_elevasi(w, hasil, riwayat, k_ref, tinggi=360, ringkas=True), key=f"mini_{w}")

    judul_bagian("Ringkasan penyesuaian ROTW", f"Perubahan rencana pelepasan untuk {horizon_txt}.")
    baris = []
    for w in URUTAN:
        aw, ss = hasil[w]["awal"], hasil[w]["sesuai"]
        baris.append({
            "Waduk": w,
            "Periode di luar batas toleransi (ROTW awal)": int((aw["Status"] == "Bahaya").sum()),
            "Periode di luar batas toleransi (disesuaikan)": int((ss["Status"] == "Bahaya").sum()),
            "Rata-rata outflow awal (m³/s)": round(aw["Rilis"].mean(), 1),
            "Rata-rata outflow disesuaikan (m³/s)": round(ss["Rilis"].mean(), 1),
            "Pemenuhan kebutuhan terendah (%)": round(ss["Pemenuhan"].min(), 0),
            "Elevasi akhir tahun (m)": round(ss["Elevasi"].iloc[-1], 2),
        })
    tabel(pd.DataFrame(baris))


# =====================================================================
# 12. HALAMAN: DASHBOARD PER WADUK
# =====================================================================
def halaman_waduk(w):
    cfg = WADUK[w]
    now = riwayat[w].loc[k_ref]
    prev = riwayat[w].loc[max(k_ref - 1, 0)]
    bawah, pola, atas = pita(cfg, ix_periode(now["Bulan"]))
    fc, aw, ss = hasil[w]["fc"], hasil[w]["awal"], hasil[w]["sesuai"]

    foto = gambar_b64(cfg["foto"])
    latar = f"background-image:url('{foto}');background-position:{cfg['posisi_foto']};" if foto else ""
    fakta = "".join(f"<div>{k}<b>{v}</b></div>" for k, v in cfg["fakta"].items())
    kredit = f'<div class="kredit">{cfg["kredit"]}</div>' if cfg["kredit"] else ""
    html(f"""<div class="hero"><div class="isi">
        {pita_status(now['Status'])}
        <h1>{cfg['judul']}</h1>
        <p>{cfg['peran']}<br><span style="opacity:.85">{cfg['lokasi']}</span></p>
        <div class="fakta">{fakta}</div>
        </div><div class="foto" style="{latar}">{kredit}</div></div>""")

    s = STATUS[now["Status"]]
    dev = now["Elevasi"] - pola
    letak, aksi = posisi_elevasi(cfg, now["Elevasi"], ix_periode(now["Bulan"]))
    html(f'<div class="ews" style="--w:{s["warna"]};--l:{s["latar"]}"><div class="ikon">{s["ikon"]}</div><div>'
         f'<b>{now["Status"]}</b> · Elevasi {angka(now["Elevasi"], 2)} m, {angka(abs(dev), 2)} m '
         f'{"di atas" if dev > 0 else "di bawah"} kurva POW ({angka(pola, 2)} m), {letak}. '
         f'{s["arti"]}<br><b style="font-size:.95rem">Tindakan:</b> {aksi}'
         f'</div></div>')
    bar_zona(cfg, now["Elevasi"], ix_periode(now["Bulan"]), now["Label"])
    with st.expander("Apa arti Aman, Waspada, dan Bahaya?"):
        keterangan_status()

    c = st.columns(5)
    with c[0]:
        kartu("Elevasi aktual", angka(now["Elevasi"], 2), "m", f"{'naik' if now['Elevasi'] >= prev['Elevasi'] else 'turun'} "
              f"{angka(abs(now['Elevasi'] - prev['Elevasi']), 2)} m dari periode lalu")
    with c[1]:
        kartu("Tampungan efektif", angka(now["Tampungan"], 1), "juta m³",
              f"{now['Tampungan'] / cfg['s_eff'] * 100:.0f}% dari kapasitas efektif")
    with c[2]:
        kartu("Inflow periode ini", angka(now["Inflow"]), "m³/s", f"{now['Inflow'] / now['Inflow_Normal'] * 100:.0f}% dari normal")
    with c[3]:
        kartu(f"Prakiraan {fc['Label'].iloc[0]}", angka(fc["P50"].iloc[0]), "m³/s",
              f"rentang {angka(fc['P10'].iloc[0])}–{angka(fc['P90'].iloc[0])}")
    with c[4]:
        if cfg["mw"] > 0:
            kartu("Daya PLTA", angka(now["PLTA_MW"]), "MW", f"kapasitas {angka(cfg['mw'], 0)} MW")
        else:
            kartu("Outflow periode ini", angka(now["Outflow"]), "m³/s", "dioperasikan bersama Sutami")

    # --- Hujan mingguan
    rh = ringkas_hujan(hujan7[w])
    judul_bagian("Hujan seminggu terakhir dan prakiraan seminggu ke depan",
                 f"Curah hujan harian rata-rata DAS Waduk {w}.")
    c = st.columns(4)
    with c[0]:
        kartu("Hujan 7 hari terakhir", angka(rh["total_lalu"]), "mm",
              f"{rh['total_lalu'] / rh['normal_lalu'] * 100:.0f}% dari normal, {rh['hari_hujan']} hari hujan")
    with c[1]:
        kartu("Hujan terbesar", angka(rh["terbesar"]), "mm", f"pada {rh['tgl_terbesar']}")
    with c[2]:
        kartu("Prakiraan 7 hari ke depan", angka(rh["total_depan"]), "mm",
              f"kemungkinan {angka(rh['depan_p10'])}–{angka(rh['depan_p90'])} mm")
    with c[3]:
        kartu("Peluang hujan besok", f"{rh['peluang_besok']:.0f}", "%",
              f"{rh['hari_hujan_depan']} dari 7 hari berpeluang ≥ 50%")
    tampil(grafik_hujan_waduk(w, hujan7[w]), key=f"hujan7_{w}")

    # --- Prakiraan inflow
    judul_bagian("Prakiraan inflow 1–3 bulan (6 periode setengah bulan) ke depan",
                 "Hasil model prakiraan (hujan → debit). Bila periode acuan digeser mundur, kenyataan ditampilkan untuk uji balik.")
    kiri, kanan = st.columns([1.7, 1])
    with kiri:
        tampil(grafik_prakiraan(w, hasil, riwayat, k_ref), key=f"fc_{w}")
    with kanan:
        t = fc.assign(**{
            "Periode": fc["Label"],
            "P50 (m³/s)": fc["P50"].round(1),
            "Rentang P10–P90": [f"{angka(a)}–{angka(b)}" for a, b in zip(fc["P10"], fc["P90"])],
            "vs normal": [f"{p / n * 100:.0f}%" for p, n in zip(fc["P50"], fc["Normal"])],
            "Hujan P50 (mm)": fc["Hujan_P50"].round(0),
        })[["Periode", "P50 (m³/s)", "Rentang P10–P90", "vs normal", "Hujan P50 (mm)"]]
        tabel(t)
        if fc["Aktual"].notna().any():
            cek = fc[fc["Aktual"].notna()]
            galat = (cek["P50"] - cek["Aktual"]).abs().mean()
            masuk = ((cek["Aktual"] >= cek["P10"]) & (cek["Aktual"] <= cek["P90"])).mean() * 100
            st.metric("Uji balik: rata-rata selisih P50 vs kenyataan", f"{angka(galat)} m³/s",
                      f"{masuk:.0f}% kenyataan jatuh di rentang P10–P90", delta_color="off")

    # --- Elevasi
    judul_bagian("Elevasi aktual dibandingkan proyeksi",
                 "Proyeksi dihitung dari prakiraan inflow dan rencana pelepasan sampai akhir tahun operasi.")
    tampil(grafik_elevasi(w, hasil, riwayat, k_ref), key=f"elev_{w}")
    st.caption("Warna titik proyeksi menunjukkan status tiap periode: hijau = Aman, kuning = Waspada, merah = Bahaya.")

    # --- ROTW
    judul_bagian("Penyesuaian ROTW untuk sisa tahun operasi",
                 f"Periode {horizon_txt}. Pelepasan digeser seperlunya agar elevasi tetap di dalam batas toleransi POW.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kartu("Periode di luar batas toleransi", f"{int((aw['Status'] == 'Bahaya').sum())} → {int((ss['Status'] == 'Bahaya').sum())}",
              "periode", "ROTW awal → disesuaikan")
    with c2:
        kartu("Elevasi akhir periode", angka(ss["Elevasi"].iloc[-1], 2), "m",
              f"ROTW awal: {angka(aw['Elevasi'].iloc[-1], 2)} m")
    with c3:
        kartu("Pemenuhan kebutuhan terendah", f"{ss['Pemenuhan'].min():.0f}", "%",
              f"periode {ss.loc[ss['Pemenuhan'].idxmin(), 'Label']}")
    with c4:
        if cfg["mw"] > 0:
            kartu("Energi PLTA periode ini", angka(ss["Energi_GWh"].sum(), 0), "GWh",
                  f"ROTW awal: {angka(aw['Energi_GWh'].sum(), 0)} GWh")
        else:
            kartu("Total pelepasan", angka((ss["Rilis"] * ss["Bulan"].map(hari_periode) * 0.0864).sum(), 1),
                  "juta m³", "untuk irigasi bersama Sutami")
    tampil(grafik_rotw(w, hasil), key=f"rotw_{w}")

    tabel_rotw = pd.DataFrame({
        "Periode": ss["Label"],
        "Inflow (m³/s)": ss["Inflow"].round(1),
        "ROTW awal (m³/s)": aw["Rilis"].round(1),
        "ROTW disesuaikan (m³/s)": ss["Rilis"].round(1),
        "Perubahan (m³/s)": (ss["Rilis"] - aw["Rilis"]).round(1),
        "Elevasi proyeksi (m)": ss["Elevasi"].round(2),
        "Batas toleransi (m)": [f"{angka(b, 2)}–{angka(a, 2)}" for b, a in zip(ss["Bawah"], ss["Atas"])],
        "Status": ss["Status"],
        "Pemenuhan (%)": ss["Pemenuhan"].round(0),
        "Catatan": ss["Catatan"],
    })
    tabel(tabel_rotw)
    st.download_button("Unduh tabel ROTW (CSV)", tabel_rotw.to_csv(index=False).encode("utf-8"),
                       file_name=f"rotw_disesuaikan_{w.lower()}.csv", mime="text/csv")
    if kuantil == "P10":
        st.info("Tabel ini memakai inflow kering (P10) untuk 6 periode pertama (3 bulan): rencana yang lebih aman bila prakiraan meleset.")


# =====================================================================
# 13. HALAMAN: CHATBOT PETANI
# =====================================================================
def kirim(teks):
    st.session_state.setdefault("chat", [])
    st.session_state["chat"].append(("user", teks))
    st.session_state["chat"].append(("assistant", jawab(teks, hasil, riwayat, k_ref)))


def halaman_chatbot():
    kepala("Si Lana", "Asisten untuk petani & P3A: prakiraan air, jatah irigasi, dan penghubung ke operator/PJT I")
    if "chat" not in st.session_state:
        st.session_state["chat"] = [("assistant",
                                     "Sugeng rawuh, Bapak/Ibu. Saya **Si Lana**. Saya bisa menjelaskan **perkiraan air masuk waduk**, "
                                     "**jatah irigasi**, dan meneruskan **laporan** Anda ke operator bendungan dan PJT I. "
                                     "Silakan pilih pertanyaan cepat di bawah atau ketik sendiri.")]

    kiri, kanan = st.columns([1.6, 1])
    with kiri:
        cepat = ["Berapa inflow Sutami periode depan?", "Bagaimana hujan seminggu ke depan?",
                 "Jadwal irigasi 3 bulan ke depan", "Sebaiknya tanam padi atau palawija?"]
        kol = st.columns(2)
        for i, q in enumerate(cepat):
            with kol[i % 2]:
                tombol(q, key=f"cepat_{i}", on_click=kirim, args=(q,))
        try:
            wadah = st.container(height=520, border=True)
        except TypeError:
            wadah = st.container()
        with wadah:
            for peran, isi in st.session_state["chat"]:
                with st.chat_message(peran, avatar="🧑‍🌾" if peran == "user" else "💧"):
                    st.markdown(isi)

    with kanan:
        st.markdown("#### Prakiraan singkat")
        for w in URUTAN:
            r = hasil[w]["fc"].iloc[0]
            st.markdown(f"**{w}** · {r['Label']}: {angka(r['P50'])} m³/s "
                        f"({r['P50'] / r['Normal'] * 100:.0f}% normal) · status {status_now[w].lower()}")
        st.markdown("#### Kirim laporan ke operator / PJT I")
        with st.expander("Isi formulir laporan", expanded=st.session_state.get("buka_form", False)):
            with st.form("form_laporan", clear_on_submit=True):
                nama = st.text_input("Nama")
                kelompok = st.text_input("Kelompok tani / P3A")
                desa = st.text_input("Desa / daerah irigasi")
                hp = st.text_input("No. HP (opsional)")
                waduk = st.selectbox("Waduk terkait", URUTAN + ["Tidak tahu"], index=1)
                kategori = st.selectbox("Jenis laporan", ["Air irigasi kurang", "Saluran rusak / bocor",
                                                          "Banjir / air meluap", "Pertanyaan jadwal giliran", "Lainnya"])
                tujuan = st.radio("Diteruskan ke", ["Operator bendungan", "PJT I", "Keduanya"], index=2, horizontal=True)
                pesan = st.text_area("Isi laporan", placeholder="Misalnya: saluran tersier di blok 3 bocor sejak 2 hari.")
                if st.form_submit_button("Kirim laporan", type="primary"):
                    if not nama.strip() or not pesan.strip():
                        st.error("Nama dan isi laporan wajib diisi.")
                    else:
                        nomor = tambah_laporan(dict(nama=nama, kelompok=kelompok, desa=desa, hp=hp, waduk=waduk,
                                                    kategori=kategori, tujuan=tujuan, pesan=pesan))
                        st.success(f"Laporan terkirim. Nomor tiket Anda **{nomor}**.")
                        st.session_state["chat"].append(
                            ("assistant", f"Laporan Anda sudah diteruskan ke **{tujuan.lower()}** dengan nomor tiket "
                                          f"**{nomor}**. Ketik _cek tiket {nomor}_ untuk melihat tanggapannya."))
                        st.session_state["buka_form"] = False
        html('<div class="saran">Jawaban Si Lana memakai prakiraan inflow dan ROTW terbaru. '
             'Keputusan pembagian air tetap mengikuti PJT I dan Komisi Irigasi.</div>')

    teks = st.chat_input("Tulis pertanyaan, misalnya: berapa inflow Lahor bulan Januari?")
    if teks:
        kirim(teks)
        st.rerun()


# =====================================================================
# 14. HALAMAN: PANEL OPERATOR & PJT
# =====================================================================
def halaman_operator():
    kepala("Panel operator & PJT I", "Laporan dari petani/P3A yang masuk lewat Si Lana")
    if not st.session_state.get("operator_ok"):
        pin = st.text_input("Masukkan PIN operator", type="password")
        if st.button("Masuk", type="primary"):
            if pin == OPERATOR_PIN:
                st.session_state["operator_ok"] = True
                st.rerun()
            else:
                st.error("PIN salah.")
        return

    df = muat_laporan()
    c = st.columns(3)
    for col, stt in zip(c, ["Baru", "Diproses", "Selesai"]):
        with col:
            kartu(f"Laporan {stt.lower()}", str(int((df["status"] == stt).sum())), "tiket")
    if df.empty:
        st.info("Belum ada laporan masuk.")
        return

    saring = st.multiselect("Tampilkan status", ["Baru", "Diproses", "Selesai"], default=["Baru", "Diproses"])
    tabel(df[df["status"].isin(saring)].iloc[::-1])

    st.markdown("#### Tanggapi laporan")
    pilih_tiket = st.selectbox("Nomor tiket", df["tiket"].iloc[::-1])
    baris = df[df["tiket"] == pilih_tiket].iloc[0]
    st.markdown(f"**{baris['nama']}** ({baris['kelompok'] or '-'}, {baris['desa'] or '-'}) · {baris['kategori']} · "
                f"waduk {baris['waduk']}\n\n> {baris['pesan']}")
    with st.form("form_tanggapan"):
        status_baru = st.radio("Status", ["Baru", "Diproses", "Selesai"], horizontal=True,
                               index=["Baru", "Diproses", "Selesai"].index(baris["status"] or "Baru"))
        tanggapan = st.text_area("Tanggapan untuk petani", value=baris["tanggapan"])
        if st.form_submit_button("Simpan tanggapan", type="primary"):
            df.loc[df["tiket"] == pilih_tiket, ["status", "tanggapan", "waktu_tanggapan"]] = [
                status_baru, tanggapan, datetime.now().strftime("%d/%m/%Y %H:%M")]
            simpan_laporan(df)
            st.success("Tersimpan. Petani bisa melihatnya lewat chatbot dengan nomor tiket.")
    st.download_button("Unduh semua laporan (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="laporan_petani.csv", mime="text/csv")


# =====================================================================
# 15. TAMPILKAN HALAMAN
# =====================================================================
if halaman == "Halaman utama":
    halaman_ringkasan()
elif halaman.startswith("Waduk "):
    halaman_waduk(halaman.replace("Waduk ", ""))
elif halaman.startswith("Si Lana"):
    halaman_chatbot()
else:
    halaman_operator()

html('<div class="kaki">© 2026 Sengkala Lana · Tim ITC 2026</div>')
