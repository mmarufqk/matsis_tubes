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
from src.model import build_AB, build_C, load_params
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
    """Selisih eigen maks antara open-loop 5x5 dan nilai eigen paper."""
    A, _ = build_AB(p)
    a, b = kalibrasi.cocokkan(np.linalg.eigvals(A), kalibrasi.target_eigen())
    return float(np.max(np.abs(a - b)))


def tulis_ringkasan(p, sifat, err):
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    with open(OUT_TAB / "ringkasan.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "nilai"])
        w.writerow(["waktu_run", waktu_sekarang()])
        w.writerow(["selisih_eigen_maks_vs_paper", f"{err:.4f}"])
        w.writerow(["catatan_selisih",
                    "Selisih ~0.36 berasal dari angka paper yang tidak konsisten "
                    "dengan persamaan (14); dilaporkan apa adanya"])
        for k, v in sifat.items():
            w.writerow([k, v])
        for k in ["C", "i0", "omega1", "eta1", "a", "mg", "mb"]:
            w.writerow([f"param_{k}", p[k]])


def jalankan():
    print(f"=== Run {waktu_sekarang()} ===")

    print("\n[1] Kalibrasi parameter")
    kalibrasi.calibrate()

    p = load_params()

    print("\n[2] Desain kendali")
    control.main()

    print("\n[3] Analisis sifat sistem")
    sifat = cek_sifat(p)
    for k, v in sifat.items():
        print(f"  {k:30s} = {v}")

    print("\n[4] Simulasi dan grafik")
    plots.main()

    err = selisih_eigen(p)
    print(f"\nSelisih eigen maks vs paper: {err:.4f}")
    print("Selisih ini dilaporkan apa adanya di slide dan laporan.")

    tulis_ringkasan(p, sifat, err)
    print("\nRingkasan ditulis ke output/tables/ringkasan.csv")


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