"""
Satu pintu untuk seluruh pipeline tugas besar.

Urutan: kalibrasi -> desain kendali -> analisis sifat -> simulasi & grafik.
Output terminal disimpan ke output/log/run_terakhir.txt.
Ringkasan hasil ditulis ke output/tables/ringkasan.csv.

Jalankan dari root project (venv aktif):
    python main.py
"""
import csv
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from src import calibrate as kalibrasi
from src import control
from src import plots
from src.analysis import rank_Mc, rank_Mo, routh_stabil
from src.control import K_LQR_JURNAL, lqr_4x4
from src.model import build_AB, build_C, load_params
from src.simulate import metrik, run as simulasi_run
from src.report import Tee, waktu_sekarang

ROOT = Path(__file__).resolve().parent
OUT_LOG = ROOT / "output" / "log"
OUT_TAB = ROOT / "output" / "tables"


def cek_sifat(p):
    """Cek sifat sistem open-loop: Routh-Hurwitz, rank M_c, rank M_o."""
    A, B = build_AB(p)
    C = build_C()
    stabil, n_tanda, _ = routh_stabil(A)
    _, rank_c = rank_Mc(A, B)
    _, rank_o = rank_Mo(A, C)
    return {
        "open_loop_stabil": stabil,
        "jumlah_perubahan_tanda_routh": n_tanda,
        "rank_Mc": rank_c,
        "rank_Mo": rank_o,
        "eigen_maks_real": float(np.max(np.linalg.eigvals(A).real)),
    }


def selisih_eigen(p):
    """Selisih eigen maks antara open-loop 5x5 dan nilai eigen jurnal acuan."""
    A, _ = build_AB(p)
    a, b = kalibrasi.cocokkan(np.linalg.eigvals(A), kalibrasi.target_eigen())
    return float(np.max(np.abs(a - b)))


OUT_FIG = ROOT / "output" / "figures"
NAMA_DESAIN = [
    ("pp5", "pole placement 5x5"),
    ("lqr5", "K LQR 5x5"),
    ("lqr4", "K LQR jurnal acuan 4x4"),
    ("pp5_halus", "pole placement halus (pembanding)"),
]
BERKAS_WAJIB = [
    OUT_FIG / "eigen_lingkar.png",
    OUT_FIG / "respon_celah.png",
    OUT_FIG / "respon_celah_open.png",
    OUT_FIG / "respon_arus.png",
    OUT_FIG / "respon_states.png",
    OUT_TAB / "metrik.csv",
    OUT_TAB / "states.csv",
    OUT_TAB / "eigen.csv",
]


def hitung_metrik(hasil, p):
    """Hitung metrik tiap desain. Gagal kalau ada nilai tak hingga,
    kecuali u_maks_V untuk 4x4 (NaN karena inputnya arus)."""
    hasil_m = {}
    for key, nama in NAMA_DESAIN:
        m = metrik(hasil[f"gap_{key}"], hasil[f"i_{key}"], hasil[f"u_{key}"], hasil["t"], p)
        for k, v in m.items():
            if key == "lqr4" and k == "u_maks_V":
                continue
            if not np.isfinite(v):
                raise ValueError(f"Metrik {k} untuk {nama} tidak hingga: {v}")
        hasil_m[key] = (nama, m)
    return hasil_m


def selisih_k4(p):
    """Selisih maksimum (%) K LQR 4x4 hitung vs K jurnal acuan."""
    A, B = build_AB(p)
    K_hitung = lqr_4x4(A, B).ravel()
    return float(np.max(np.abs((K_hitung - K_LQR_JURNAL) / K_LQR_JURNAL)) * 100)


def cek_keluaran():
    hilang = [str(b.relative_to(ROOT)) for b in BERKAS_WAJIB if not b.exists()]
    if hilang:
        raise FileNotFoundError(f"Berkas keluaran tidak terbentuk: {hilang}")


def tulis_ringkasan(p, sifat, err, selisih_k, hasil_m):
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    with open(OUT_TAB / "ringkasan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "nilai"])
        w.writerow(["waktu_run", waktu_sekarang()])
        w.writerow(["selisih_eigen_maks_vs_jurnal", f"{err:.4f}"])
        w.writerow(["selisih_K4x4_maks_persen", f"{selisih_k:.2f}"])
        for k, v in sifat.items():
            w.writerow([k, v])
        for key, (nama, m) in hasil_m.items():
            for k, v in m.items():
                w.writerow([f"{key}_{k}", "nan" if not np.isfinite(v) else round(float(v), 4)])
        for k in ["C", "i0", "omega1", "eta1", "a", "mg", "mb"]:
            w.writerow([f"param_{k}", p[k]])


def jalankan():
    print(f"=== Run {waktu_sekarang()} ===")

    print("\n[1] Parameter dari config/params.json (hasil kalibrasi beku)")
    p = load_params()
    print(f"  omega1 = {p['omega1']:.6g}, eta1 = {p['eta1']:.6g}")

    print("\n[2] Desain kendali")
    control.main()

    print("\n[3] Analisis sifat sistem")
    sifat = cek_sifat(p)
    for k, v in sifat.items():
        print(f"  {k:30s} = {v}")

    print("\n[4] Simulasi dan grafik")
    plots.main()

    print("\n[5] Metrik dan ringkasan")
    hasil = simulasi_run()
    hasil_m = hitung_metrik(hasil, p)
    err = selisih_eigen(p)
    selisih_k = selisih_k4(p)
    print(f"Selisih eigen maks vs jurnal acuan: {err:.4f}")
    print(f"Selisih K 4x4 maks vs jurnal acuan: {selisih_k:.2f} %")
    tulis_ringkasan(p, sifat, err, selisih_k, hasil_m)

    print("\n[6] Pemeriksaan keluaran")
    cek_keluaran()
    print("Semua berkas keluaran ada.")
    print("Ringkasan ditulis ke output/tables/ringkasan.csv")


def main():
    OUT_LOG.mkdir(parents=True, exist_ok=True)
    tee = Tee(OUT_LOG / "run_terakhir.txt")
    try:
        with redirect_stdout(tee):
            jalankan()
    finally:
        tee.close()


if __name__ == "__main__":
    main()