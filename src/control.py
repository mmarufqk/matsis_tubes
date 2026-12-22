"""
Desain kendali state feedback untuk sistem 5x5.

- Kutub target dipilih manual (POLES_PP), bukan dari LQR.
- K pole placement dihitung dari kutub target itu.
- K_LQR jurnal acuan (4x4) hanya referensi, dipakai di simulate.py.

Jalankan dari root project (venv aktif):
    python -m src.control
"""
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.signal import place_poles

from src.model import build_AB, build_C, load_params

# K_LQR jurnal acuan untuk sistem 4x4, urutan x1..x4 = [z_g, z_g', z_e, z_e'].
K_LQR_JURNAL = np.array([2000.0, 30.0, -4100.0, -67.0])

R_LQR = 1000.0


def lqr_5x5(A, B, Q=None, R=R_LQR):
    """K LQR untuk sistem 5x5 dengan Q = I dan R = 1000."""
    if Q is None:
        Q = np.eye(A.shape[0])
    Rm = np.array([[R]])
    P = solve_continuous_are(A, B, Q, Rm)
    return np.linalg.solve(Rm, B.T @ P)


def lqr_4x4(A, B, R=R_LQR):
    """
    K LQR untuk model 4x4 (current loop ideal): arus x5 jadi input.
    A4 = A[:4, :4], B4 = A[:4, 4], Q = I (4x4), R = 1000.
    Konvensi sama dengan jurnal acuan (Q = I, R = 1000).
    """
    A4 = A[:4, :4]
    B4 = A[:4, 4:5]
    Rm = np.array([[R]])
    P = solve_continuous_are(A4, B4, np.eye(4), Rm)
    return np.linalg.solve(Rm, B4.T @ P)


# Kutub target pole placement yang dipakai (lolos batas arus dan celah).
POLES_PP = np.array([-5 + 50j, -5 - 50j, -11.3708, -30.0, -45.0])

# Pembanding: frekuensi osilasi lebih rendah. i_maks dan celah maks dihitung di simulate.py.
POLES_PP_HALUS = np.array([-8 + 20j, -8 - 20j, -11.3708, -15.0, -30.0])


def pole_placement(A, B, poles=POLES_PP):
    """K (1x5) sehingga eigen (A - BK) sama dengan poles."""
    return place_poles(A, B, poles).gain_matrix


def ackermann(A, B, poles=POLES_PP):
    """
    K (1x5) dengan formula Ackermann, untuk hukum kendali u = -Kx:
        K = e_n^T Mc^{-1} alpha_c(A)
    dengan alpha_c(s) = (s - p1)(s - p2)...(s - pn) dan
    Mc = [B, AB, ..., A^(n-1) B].
    """
    n = A.shape[0]
    alpha = np.real(np.poly(poles))  # koefisien alpha_c, pangkat tertinggi dulu
    alpha_A = np.zeros((n, n))
    for k, c in enumerate(alpha):    # alpha_c(A) = sum_k c_k A^(n-k)
        alpha_A += c * np.linalg.matrix_power(A, n - k)
    Mc = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])
    e_n = np.zeros(n)
    e_n[-1] = 1.0
    w = np.linalg.solve(Mc.T, e_n)   # w^T = e_n^T Mc^{-1}
    return (w @ alpha_A).reshape(1, n)


def prekompensasi(A, B, C, K):
    """
    Prapengompensasi referensi, persamaan (23) jurnal acuan:
        [A  B] [N]   [0]
        [C  0] [M] = [1]
    Hasilnya N (n x 1), M (1 x 1), dan Kbar = M + K N
    untuk hukum kendali u = -Kx + Kbar r.
    """
    n = A.shape[0]
    S = np.vstack([
        np.hstack([A, B]),
        np.hstack([C, np.zeros((C.shape[0], B.shape[1]))]),
    ])
    rhs = np.zeros((n + C.shape[0], 1))
    rhs[-1, 0] = 1.0
    sol = np.linalg.solve(S, rhs)
    N = sol[:n, :]
    M = sol[n:, :]
    Kbar = M + K @ N
    return N, M, Kbar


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
    K_lq4 = lqr_4x4(A, B)
    print("K LQR 5x5:", np.round(K_lq, 4))
    print("K LQR 4x4 (hitung):", np.round(K_lq4.ravel(), 4))
    print("K_LQR jurnal acuan (4x4):", K_LQR_JURNAL)
    selisih4 = (K_lq4.ravel() - K_LQR_JURNAL) / K_LQR_JURNAL * 100
    print("Selisih % hitung vs jurnal acuan:", np.round(selisih4, 2))
    A4, B4 = A[:4, :4], A[:4, 4:5]
    eig_jurnal4 = urut_eigen(A4 - B4 @ K_LQR_JURNAL.reshape(1, 4))
    print("Eigen A4 - B4 K_jurnal:", np.round(eig_jurnal4, 4))

    for nama, poles in [("asli (dipakai)", POLES_PP), ("halus (pembanding)", POLES_PP_HALUS)]:
        K = pole_placement(A, B, poles)
        K_ack = ackermann(A, B, poles)
        selisih = np.max(np.abs(K - K_ack)) / np.max(np.abs(K))
        eig_cl = urut_eigen(closed_loop(A, B, K))
        C = build_C()
        N, M, Kbar = prekompensasi(A, B, C, K)
        print(f"\nKandidat {nama}")
        print("  Kutub target :", np.round(np.sort_complex(poles), 4))
        print("  K place      :", np.round(K, 4))
        print("  K Ackermann  :", np.round(K_ack, 4))
        print(f"  Selisih relatif K vs Ackermann: {selisih:.2e}")
        print("  Eigen A - BK :", np.round(eig_cl, 4))
        print("  Semua di kiri sumbu imajiner:", bool(np.all(eig_cl.real < 0)))
        print("  N            :", np.round(N.ravel(), 6))
        print("  M            :", np.round(M.ravel(), 6))
        print("  Kbar = M + KN:", np.round(Kbar.ravel(), 4))
        print(f"  Cek A N + B M (maks abs) : {np.max(np.abs(A @ N + B @ M)):.2e}")
        print(f"  Cek C N (harus 1)        : {float((C @ N).ravel()[0]):.6f}")


if __name__ == "__main__":
    main()