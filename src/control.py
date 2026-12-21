"""
Desain kendali state feedback untuk sistem 5x5.

- Kutub target dipilih manual (POLES_PP), bukan dari LQR.
- K pole placement dihitung dari kutub target itu.
- K_LQR paper (4x4) hanya referensi, dipakai di simulate.py.

Jalankan dari root project (venv aktif):
    python -m src.control
"""
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.signal import place_poles

from src.model import build_AB, load_params

# K_LQR paper untuk sistem 4x4, urutan x1..x4 = [z_g, z_g', z_e, z_e'].
K_LQR_PAPER = np.array([2000.0, 30.0, -4100.0, -67.0])

R_LQR = 1000.0


def lqr_5x5(A, B, Q=None, R=R_LQR):
    """K LQR untuk sistem 5x5 dengan Q = I dan R = 1000."""
    if Q is None:
        Q = np.eye(A.shape[0])
    Rm = np.array([[R]])
    P = solve_continuous_are(A, B, Q, Rm)
    return np.linalg.solve(Rm, B.T @ P)


# Kutub target pole placement yang dipakai (lolos batas arus dan celah).
POLES_PP = np.array([-5 + 50j, -5 - 50j, -11.3708, -30.0, -45.0])

# Pembanding untuk slide: ditolak karena i_maks 94.8 A dan celah maks 51 mm.
POLES_PP_HALUS = np.array([-8 + 20j, -8 - 20j, -11.3708, -15.0, -30.0])


def pole_placement(A, B, poles=POLES_PP):
    """K (1x5) sehingga eigen (A - BK) sama dengan poles."""
    return place_poles(A, B, poles).gain_matrix


def closed_loop(A, B, K):
    return A - B @ K


def urut_eigen(M):
    """Terima matriks atau array nilai eigen, kembalikan nilai eigen terurut."""
    lam = M if np.ndim(M) == 1 else np.linalg.eigvals(M)
    return lam[np.argsort(lam.real)]


def main():
    p = load_params()
    A, B = build_AB(p)
    K_lq = lqr_5x5(A, B)
    print("K LQR 5x5:", np.round(K_lq, 4))
    print("K_LQR paper (4x4):", K_LQR_PAPER)

    for nama, poles in [("asli (dipakai)", POLES_PP), ("halus (pembanding)", POLES_PP_HALUS)]:
        K = pole_placement(A, B, poles)
        eig_cl = urut_eigen(closed_loop(A, B, K))
        print(f"\nKandidat {nama}")
        print("  Kutub target :", np.round(np.sort_complex(poles), 4))
        print("  K            :", np.round(K, 4))
        print("  Eigen A - BK :", np.round(eig_cl, 4))
        print("  Semua di kiri sumbu imajiner:", bool(np.all(eig_cl.real < 0)))


if __name__ == "__main__":
    main()