"""
Simulasi respons lingkar tertutup (deviasi dari titik setimbang), tiga desain:
- Pole placement 5x5 (input = tegangan u)
- K LQR 5x5 (input = tegangan u)
- K LQR jurnal acuan 4x4 (current loop ideal, input = arus i)

Jalankan dari root project (venv aktif):
    python -m src.simulate
"""
import numpy as np
from scipy.linalg import expm

from src.control import K_LQR_JURNAL, POLES_PP, POLES_PP_HALUS, lqr_5x5, pole_placement
from src.model import build_AB, build_C, load_params

T_END = 10.0
N_POINTS = 5001
GAP0_DEV = 0.002  # simpangan awal z_e: +2 mm, celah awal 12 mm


def t_grid():
    return np.linspace(0.0, T_END, N_POINTS)


def respon(Acl, x0, t):
    """x(t) dengan langkah tetap, x[k+1] = expm(Acl*dt) x[k]."""
    dt = t[1] - t[0]
    Ad = expm(Acl * dt)
    X = np.empty((len(t), len(x0)))
    X[0] = x0
    for k in range(1, len(t)):
        X[k] = Ad @ X[k - 1]
    return X


def model_4x4(A):
    """Model 4x4 dengan current loop: arus x5 jadi input, B4 = kolom arus dari A."""
    A4 = A[:4, :4]
    B4 = A[:4, 4].reshape(4, 1)
    return A4, B4


def metrik(gap, i, u, t, p):
    """
    Metrik untuk tabel slide 13. gap, i, u = deviasi dari titik setimbang.
    Arus dan tegangan dilaporkan sebagai nilai absolut:
    - i_maks_A : max |i0 + Δi|
    - u_maks_V : max |u0 + Δu|, u0 = R i0 (NaN untuk model 4x4)
    - t_10mm_s         : waktu sampel pertama saat celah absolut <= 10 mm
                         (deviasi <= 0); NaN kalau tidak pernah tercapai
    - t_settle_2persen : waktu sampel terakhir saat |deviasi| > 2% x 2 mm
                         (= 0,04 mm) dari titik setimbang; kalau masih di luar
                         band sampai T_END, nilainya T_END (belum settle)
    - undershoot_%     : celah turun di bawah 10 mm sebesar (deviasi negatif
                         maks) / 2 mm x 100; 0 kalau tidak pernah di bawah 10 mm
    - celah_maks_mm    : puncak celah absolut (z0 + deviasi maks), dalam mm
    """
    base = GAP0_DEV
    tol = 0.02 * base
    keluar = np.where(np.abs(gap) > tol)[0]
    t_settle = t[keluar[-1]] if len(keluar) else 0.0
    turun = np.where(gap <= 0)[0]
    t_10mm = t[turun[0]] if len(turun) else np.nan
    undershoot = max(0.0, -gap.min()) / base * 100
    i_maks = np.max(np.abs(p["i0"] + i))
    u0 = p["R"] * p["i0"]
    u_maks = np.max(np.abs(u0 + u)) if u is not None else np.nan
    return {
        "t_10mm_s": t_10mm,
        "t_settle_2persen_s": t_settle,
        "undershoot_%": undershoot,
        "celah_maks_mm": (p["z0"] + gap.max()) * 1000,
        "i_maks_A": i_maks,
        "u_maks_V": u_maks,
    }


def run():
    p = load_params()
    A, B = build_AB(p)
    C5 = build_C()
    t = t_grid()

    x0 = np.zeros(5)
    x0[2] = GAP0_DEV

    hasil = {"t": t}

    # Dua desain 5x5 (input = tegangan u)
    desain5 = {
        "pp5": pole_placement(A, B, POLES_PP),
        "lqr5": lqr_5x5(A, B),
        "pp5_halus": pole_placement(A, B, POLES_PP_HALUS),
    }
    for nama, K in desain5.items():
        X = respon(A - B @ K, x0, t)
        hasil[f"gap_{nama}"] = (X @ C5.T).ravel()
        hasil[f"i_{nama}"] = X[:, 4]
        hasil[f"u_{nama}"] = -(X @ K.T).ravel()
        hasil[f"K_{nama}"] = K.ravel()
        hasil[f"x_{nama}"] = X

    # K LQR jurnal acuan 4x4 (input = arus)
    A4, B4 = model_4x4(A)
    K4 = K_LQR_JURNAL.reshape(1, 4)
    X4 = respon(A4 - B4 @ K4, x0[:4], t)
    C4 = np.array([-1.0, 0.0, 1.0, 0.0])
    hasil["gap_lqr4"] = X4 @ C4
    hasil["i_lqr4"] = -(X4 @ K4.T).ravel()
    hasil["u_lqr4"] = None
    hasil["K_lqr4"] = K4.ravel()
    hasil["x_lqr4"] = np.column_stack([X4, hasil["i_lqr4"]])

    print(f"{'Model':16s} {'t_10mm':>8s} {'t_settle':>9s} {'undershoot%':>11s} "
          f"{'celah_maks':>11s} {'i_maks':>8s} {'u_maks':>8s}")
    for nama, label in [("pp5", "PP 5x5"), ("lqr5", "LQR 5x5"), ("lqr4", "LQR jurnal acuan 4x4"), ("pp5_halus", "PP halus (pemb.)")]:
        m = metrik(hasil[f"gap_{nama}"], hasil[f"i_{nama}"], hasil[f"u_{nama}"], t, p)
        print(f"{label:16s} {m['t_10mm_s']:8.3f} {m['t_settle_2persen_s']:9.3f} "
              f"{m['undershoot_%']:11.2f} {m['celah_maks_mm']:11.3f} "
              f"{m['i_maks_A']:8.3f} {m['u_maks_V']:8.3f}")
    return hasil


if __name__ == "__main__":
    run()