"""
Analisis sifat sistem: Routh-Hurwitz, keterkontrolan M_c, keteramatan M_o.
"""
import numpy as np


def routh_table(coef):
    """Tabel Routh dari koefisien polinomial (urutan pangkat tertinggi dulu)."""
    coef = np.asarray(coef, dtype=float)
    n = len(coef) - 1
    ncol = (n // 2) + 1
    tabel = np.zeros((n + 1, ncol))
    tabel[0, :len(coef[0::2])] = coef[0::2]
    tabel[1, :len(coef[1::2])] = coef[1::2]
    eps = 1e-9
    for i in range(2, n + 1):
        for j in range(ncol - 1):
            a, b = tabel[i - 2, 0], tabel[i - 1, 0]
            if abs(b) < eps:
                b = eps
            tabel[i, j] = ((b * tabel[i - 2, j + 1]) - (a * tabel[i - 1, j + 1])) / b
    return tabel


def routh_stabil(A):
    """Kembalikan (stabil?, jumlah perubahan tanda kolom pertama, tabel)."""
    koef = np.poly(A)  # koefisien det(sI - A)
    tabel = routh_table(koef)
    kol = tabel[:, 0]
    tanda = np.sign(kol)
    perubahan = int(np.sum(tanda[:-1] != tanda[1:]))
    return bool(np.all(kol > 0) and perubahan == 0), perubahan, tabel


def rank_Mc(A, B):
    n = A.shape[0]
    Mc = np.hstack([np.linalg.matrix_power(A, k) @ B for k in range(n)])
    return Mc, int(np.linalg.matrix_rank(Mc))


def rank_Mo(A, C):
    n = A.shape[0]
    Mo = np.vstack([C @ np.linalg.matrix_power(A, k) for k in range(n)])
    return Mo, int(np.linalg.matrix_rank(Mo))