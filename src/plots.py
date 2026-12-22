"""
Grafik dan tabel untuk slide 12 dan 13.

Output:
- output/figures/eigen_lingkar.png : eigen open-loop dan closed-loop (slide 12)
- output/figures/respon_celah.png  : z(t) 5x5 vs 4x4, referensi 10 mm (slide 13)
- output/figures/respon_arus.png   : i(t) 5x5 vs 4x4 (slide 13)
- output/tables/metrik.csv         : waktu settle, undershoot, arus maks, tegangan maks (slide 13)
- output/figures/respon_states.png : respon tiap variabel keadaan
- output/tables/states.csv         : data x1..x5 tiap desain

Jalankan dari root project (venv aktif):
    python -m src.plots
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # simpan ke file, tanpa jendela
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
})
import numpy as np

from src.control import K_LQR_JURNAL, POLES_PP, lqr_5x5, pole_placement
from src.model import build_AB, build_C, load_params
from src.simulate import GAP0_DEV, metrik, model_4x4, respon, run

ROOT = Path(__file__).resolve().parent.parent
OUT_FIG = ROOT / "output" / "figures"
OUT_TAB = ROOT / "output" / "tables"


def _seri_eigen(p):
    A, B = build_AB(p)
    A4, B4 = model_4x4(A)
    K5 = pole_placement(A, B, POLES_PP)
    K_lq5 = lqr_5x5(A, B)
    K4 = K_LQR_JURNAL.reshape(1, 4)
    return [
        (np.linalg.eigvals(A), dict(marker="x", s=80, c="red"),
         "Open-loop 5x5"),
        (np.linalg.eigvals(A - B @ K5),
         dict(marker="o", s=60, facecolors="none", edgecolors="blue"),
         "Closed-loop 5x5 (pole placement)"),
        (np.linalg.eigvals(A - B @ K_lq5),
         dict(marker="^", s=60, facecolors="none", edgecolors="orange"),
         "Closed-loop 5x5 (K LQR)"),
        (np.linalg.eigvals(A4 - B4 @ K4),
         dict(marker="s", s=50, facecolors="none", edgecolors="green"),
         "Closed-loop 4x4 (K LQR jurnal acuan)"),
    ]


def _gambar_eigen(ax, seri):
    for lam, gaya, label in seri:
        ax.scatter(lam.real, lam.imag, label=label, **gaya)
    ax.axvline(0, color="k", lw=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel(r"Re($\lambda$) [1/s]")
    ax.set_ylabel(r"Im($\lambda$) [1/s]")
    ax.grid(alpha=0.3)


def plot_eigen(p):
    seri = _seri_eigen(p)

    # Gambar 1: tampilan penuh seluruh nilai eigen
    fig, ax = plt.subplots(figsize=(7, 5))
    _gambar_eigen(ax, seri)
    ax.set_title("Nilai eigen open-loop dan lingkar tertutup")
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "eigen_lingkar_penuh.png", dpi=300)
    plt.close(fig)

    # Gambar 2: perbesaran dekat sumbu imajiner
    fig, ax = plt.subplots(figsize=(7, 5))
    _gambar_eigen(ax, seri)
    ax.set_xlim(-13, 3)
    ax.set_ylim(-60, 60)
    ax.set_title("Perbesaran dekat sumbu imajiner")
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "eigen_lingkar_zoom.png", dpi=300)
    plt.close(fig)


def plot_respon_celah(hasil, p):
    t = hasil["t"]
    z0_mm = p["z0"] * 1000
    gap5 = z0_mm + hasil["gap_pp5"] * 1000
    gap_lqr5 = z0_mm + hasil["gap_lqr5"] * 1000
    gap4 = z0_mm + hasil["gap_lqr4"] * 1000
    gap_halus = z0_mm + hasil["gap_pp5_halus"] * 1000

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, gap5, color="blue", label="Pole placement 5x5 (kelompok)")
    ax.plot(t, gap_lqr5, color="orange", label="K LQR 5x5 (kelompok)")
    ax.plot(t, gap4, color="green", ls="--", label="K LQR jurnal acuan, model 4x4")
    ax.plot(t, gap_halus, color="gray", ls="-.", label="Pole placement halus (pembanding)")
    ax.axhline(z0_mm, color="red", ls=":", lw=1.2, label="Referensi 10 mm")
    ax.set_xlabel("Waktu t [s]")
    ax.set_ylabel("Celah z(t) [mm]")
    ax.set_title("Respon celah udara, z = z_e - z_g")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "respon_celah.png", dpi=200)
    plt.close(fig)

def plot_respon_celah_open(hasil, p):
    """Respon celah sebelum kendali (open-loop), dibatasi 0-0.3 s karena divergen."""
    A, _ = build_AB(p)
    t = hasil["t"]
    x0 = np.zeros(5)
    x0[2] = GAP0_DEV
    X = respon(A, x0, t)
    gap = p["z0"] * 1000 + (X @ build_C().T).ravel() * 1000
    mask = (t <= 0.3) & (gap <= 50)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t[mask], gap[mask], color="purple", label="Open-loop 5x5 (tanpa kendali)")
    ax.axhline(p["z0"] * 1000, color="red", ls=":", lw=1.2, label="Referensi 10 mm")
    ax.set_ylim(0, 50)
    ax.set_xlabel("Waktu t [s]")
    ax.set_ylabel("Celah z(t) [mm]")
    ax.set_title("Respon celah sebelum kendali (open-loop, linear, dipotong di 50 mm)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "respon_celah_open.png", dpi=200)
    plt.close(fig)

def plot_respon_arus(hasil, p):
    t = hasil["t"]
    i0 = p["i0"]
    i5 = i0 + hasil["i_pp5"]
    i_lqr5 = i0 + hasil["i_lqr5"]
    i4 = i0 + hasil["i_lqr4"]
    i_halus = i0 + hasil["i_pp5_halus"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(t, i5, color="blue", label="Pole placement 5x5 (kelompok)")
    ax.plot(t, i_lqr5, color="orange", label="K LQR 5x5 (kelompok)")
    ax.plot(t, i4, color="green", ls="--",
            label="K LQR jurnal acuan, model 4x4 (arus perintah)")
    ax.plot(t, i_halus, color="gray", ls="-.", label="Pole placement halus (pembanding)")
    ax.axhline(i0, color="red", ls=":", lw=1.2, label=f"Titik setimbang i0 = {i0:.2f} A")
    ax.set_xlim(0, 4)  # 0-10 s terlalu lebar, transien terjadi di 0-2 s
    ax.set_xlabel("Waktu t [s]")
    ax.set_ylabel("Arus i(t) [A]")
    ax.set_title("Respon arus, i = x5")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "respon_arus.png", dpi=200)
    plt.close(fig)


def tulis_metrik(hasil, p):
    t = hasil["t"]
    daftar = [
        ("pole placement 5x5", "pp5"),
        ("K LQR 5x5", "lqr5"),
        ("K LQR jurnal acuan 4x4 (arus perintah)", "lqr4"),
        ("pole placement halus (pembanding)", "pp5_halus"),
    ]
    with open(OUT_TAB / "metrik.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "t_10mm_s", "t_settle_2persen_s", "undershoot_persen",
                    "celah_maks_mm", "i_maks_A", "u_maks_V"])
        for nama, key in daftar:
            m = metrik(hasil[f"gap_{key}"], hasil[f"i_{key}"], hasil[f"u_{key}"], t, p)
            w.writerow([nama,
                        round(m["t_10mm_s"], 3),
                        round(m["t_settle_2persen_s"], 3),
                        round(m["undershoot_%"], 2),
                        round(m["celah_maks_mm"], 3),
                        round(m["i_maks_A"], 3),
                        round(m["u_maks_V"], 3)])

LABEL_STATE = [
    ("x1 = z_g [mm]", 1000.0),
    ("x2 = z_g' [mm/s]", 1000.0),
    ("x3 = z_e [mm]", 1000.0),
    ("x4 = z_e' [mm/s]", 1000.0),
    ("x5 = i [A] (deviasi)", 1.0),
]
MODEL_STATE = [
    ("x_pp5", "Pole placement 5x5", "blue", "-"),
    ("x_lqr5", "K LQR 5x5", "orange", "-"),
    ("x_lqr4", "K LQR jurnal acuan 4x4 (x5 = arus perintah)", "green", "--"),
]


def plot_states(hasil):
    t = hasil["t"]
    fig, axes = plt.subplots(5, 1, figsize=(7, 13), sharex=True)
    for k, ax in enumerate(axes):
        label_k, skala = LABEL_STATE[k]
        for key, nama, warna, gaya in MODEL_STATE:
            ax.plot(t, hasil[key][:, k] * skala, color=warna, ls=gaya, label=nama)
        ax.set_ylabel(label_k)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Waktu t [s]")
    fig.suptitle("Respon variabel keadaan (deviasi dari titik setimbang)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "respon_states.png", dpi=200)
    plt.close(fig)


def tulis_states(hasil):
    t = hasil["t"]
    with open(OUT_TAB / "states.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "model", "x1_zg_mm", "x2_zg_dot_mm_s",
                    "x3_ze_mm", "x4_ze_dot_mm_s", "x5_i_A"])
        for key, nama, _, _ in MODEL_STATE:
            X = hasil[key]
            for k in range(len(t)):
                w.writerow([round(t[k], 6), nama,
                            round(X[k, 0] * 1000, 6), round(X[k, 1] * 1000, 6),
                            round(X[k, 2] * 1000, 6), round(X[k, 3] * 1000, 6),
                            round(X[k, 4], 6)])


def tulis_eigen(p):
    A, B = build_AB(p)
    A4, B4 = model_4x4(A)
    K5 = pole_placement(A, B, POLES_PP)
    K_lq5 = lqr_5x5(A, B)
    K4 = K_LQR_JURNAL.reshape(1, 4)

    def urut(lam):
        return lam[np.argsort(lam.real)]

    baris = [
        ("open-loop 5x5", urut(np.linalg.eigvals(A))),
        ("closed-loop 5x5 (pole placement)", urut(np.linalg.eigvals(A - B @ K5))),
        ("closed-loop 5x5 (K LQR)", urut(np.linalg.eigvals(A - B @ K_lq5))),
        ("closed-loop 4x4 (K LQR jurnal acuan)", urut(np.linalg.eigvals(A4 - B4 @ K4))),
    ]
    with open(OUT_TAB / "eigen.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "re", "im"])
        for nama, lam in baris:
            for x in lam:
                w.writerow([nama, round(x.real, 4), round(x.imag, 4)])

def main():
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)

    p = load_params()
    hasil = run()

    plot_eigen(p)
    plot_respon_celah(hasil, p)
    plot_respon_celah_open(hasil, p)
    plot_respon_arus(hasil, p)
    tulis_metrik(hasil, p)
    plot_states(hasil)
    tulis_states(hasil)
    tulis_eigen(p)

    print("\nGrafik disimpan di output/figures, tabel di output/tables.")


if __name__ == "__main__":
    main()