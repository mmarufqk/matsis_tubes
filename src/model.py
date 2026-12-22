"""
Membentuk matriks ruang keadaan linear 5x5 (A, B, C) dari persamaan (13)-(14)
jurnal acuan Liang et al. (2025).

State: x1 = z_g, x2 = z_g', x3 = z_e, x4 = z_e', x5 = i (arus, deviasi)
"""
import json
from pathlib import Path

import numpy as np

PARAMS_PATH = Path(__file__).resolve().parent.parent / "config" / "params.json"
KALIBRASI_KEYS = ["C", "i0", "omega1", "eta1", "a", "mg"]


def load_params(path=PARAMS_PATH):
    """Baca params.json, kembalikan dict {nama: nilai}."""
    with open(path) as f:
        raw = json.load(f)
    return {k: v["nilai"] for k, v in raw.items() if k != "eigen_jurnal"}


def check_ready(p):
    """Pastikan semua parameter kalibrasi sudah terisi."""
    kosong = [k for k in KALIBRASI_KEYS if p[k] is None]
    if kosong:
        raise ValueError(f"Parameter belum dikalibrasi: {kosong}")


def phi_a(a, mg, lg):
    """Mode pertama balok di posisi a: phi(a) = sqrt(2/mg) * sin(pi*a/lg)."""
    return np.sqrt(2 / mg) * np.sin(np.pi * a / lg)


def gaya_linear(p):
    """Turunan gaya magnet di titik setimbang: Fi (terhadap arus), Fz (terhadap celah)."""
    z0, i0, C = p["z0"], p["i0"], p["C"]
    Fi = 2 * C * i0 / z0**2
    Fz = 2 * C * i0**2 / z0**3
    return Fi, Fz


def build_AB(p):
    """Kembalikan A (5x5) dan B (5x1) sesuai persamaan (14) jurnal acuan."""
    check_ready(p)
    Fi, Fz = gaya_linear(p)
    phi = phi_a(p["a"], p["mg"], p["lg"])
    w1, eta1 = p["omega1"], p["eta1"]
    me, R, z0, C = p["me"], p["R"], p["z0"], p["C"]

    A = np.array([
        [0,                      1,       0,          0,  0],
        [phi**2 * Fz - w1**2,  -2*eta1*w1, -phi**2 * Fz, 0,  phi**2 * Fi],
        [0,                      0,       0,          1,  0],
        [-Fz / me,               0,       Fz / me,    0, -Fi / me],
        [0,                      0,       0,          0, -R * z0 / (2 * C)],
    ])
    B = np.array([[0], [0], [0], [0], [z0 / (2 * C)]])
    return A, B


def build_C():
    """Matriks output y = z_e - z_g (celah udara)."""
    return np.array([[-1, 0, 1, 0, 0]])


def cek_ekuilibrium(p):
    """Selisih (me + mb/4) g dengan C i0^2 / z0^2. Harus mendekati 0."""
    kiri = (p["me"] + p["mb"] / 4) * p["g"]
    kanan = p["C"] * p["i0"]**2 / p["z0"]**2
    return kiri - kanan