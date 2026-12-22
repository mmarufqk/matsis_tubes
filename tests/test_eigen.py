"""
Tes otomatis untuk pipeline tugas besar.

Jalankan dari root project (venv aktif):
    python -m pytest tests/ -v
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import calibrate as kalibrasi
from src.analysis import rank_Mc, rank_Mo, routh_stabil
from src.control import POLES_PP, ackermann, lqr_5x5, pole_placement, prekompensasi
from src.model import build_AB, build_C, cek_ekuilibrium, load_params
from src.simulate import metrik

TOL_EIGEN_JURNAL = 0.5  # selisih maks yang diterima (terukur 0.3621)
DET_MC_REF = 8.0718524562e10  # nilai terverifikasi sebelumnya (lihat laporan)
DET_MO_REF = -1.47658e11


def _p():
    return load_params()


def _ab():
    return build_AB(_p())


def _urut(lam):
    return lam[np.argsort(lam.real + 1e-9 * lam.imag)]


def test_bentuk_matriks():
    A, B = _ab()
    assert A.shape == (5, 5)
    assert B.shape == (5, 1)
    assert np.all(np.isfinite(A)) and np.all(np.isfinite(B))


def test_eigen_open_loop_dekat_jurnal():
    A, _ = _ab()
    a, b = kalibrasi.cocokkan(np.linalg.eigvals(A), kalibrasi.target_eigen())
    err = np.max(np.abs(a - b))
    assert err < TOL_EIGEN_JURNAL, f"selisih eigen {err:.4f} melebihi {TOL_EIGEN_JURNAL}"


def test_kesetimbangan():
    # Dengan i0 dari persamaan (11), selisihnya harus nol (hingga pembulatan)
    p = _p()
    skala = (p["me"] + p["mb"] / 4) * p["g"]
    assert abs(cek_ekuilibrium(p)) < 1e-9 * skala


def test_eigen_pole_placement_sesuai_target():
    A, B = _ab()
    K = pole_placement(A, B, POLES_PP)
    eig = _urut(np.linalg.eigvals(A - B @ K))
    tgt = _urut(POLES_PP.astype(complex))
    assert np.allclose(eig, tgt, atol=1e-6)


def test_ackermann_sama_dengan_place():
    A, B = _ab()
    K = pole_placement(A, B, POLES_PP)
    K_ack = ackermann(A, B, POLES_PP)
    rel = np.max(np.abs(K - K_ack)) / np.max(np.abs(K))
    assert rel < 1e-10, f"selisih relatif K place vs Ackermann {rel:.2e}"


def test_lqr_5x5_stabil():
    A, B = _ab()
    K = lqr_5x5(A, B)
    eig = np.linalg.eigvals(A - B @ K)
    assert np.all(eig.real < 0)


def test_prekompensasi_memenuhi_persamaan():
    A, B = _ab()
    C = build_C()
    K = pole_placement(A, B, POLES_PP)
    N, M, Kbar = prekompensasi(A, B, C, K)
    assert np.max(np.abs(A @ N + B @ M)) < 1e-8
    assert abs(float((C @ N).ravel()[0]) - 1.0) < 1e-8
    assert np.allclose(Kbar, M + K @ N)


def test_routh_sama_dengan_jumlah_akar_kanan():
    A, _ = _ab()
    _, n_tanda, _ = routh_stabil(A)
    n_kanan = int(np.sum(np.linalg.eigvals(A).real > 0))
    assert n_tanda == n_kanan


def test_rank_mc_mo_penuh():
    A, B = _ab()
    _, rc = rank_Mc(A, B)
    _, ro = rank_Mo(A, build_C())
    assert rc == 5 and ro == 5


def test_det_mc_mo_sesuai_nilai_verifikasi():
    A, B = _ab()
    Mc, _ = rank_Mc(A, B)
    Mo, _ = rank_Mo(A, build_C())
    assert np.isclose(np.linalg.det(Mc), DET_MC_REF, rtol=1e-6)
    assert np.isclose(np.linalg.det(Mo), DET_MO_REF, rtol=1e-6)


def test_metrik_tegangan_absolut():
    # u_maks harus max |u0 + du|, dengan u0 = R i0
    p = _p()
    t = np.linspace(0.0, 1.0, 101)
    gap = np.full_like(t, -0.001)
    i = np.zeros_like(t)
    u = np.linspace(-5.0, 5.0, 101)
    m = metrik(gap, i, u, t, p)
    u0 = p["R"] * p["i0"]
    assert np.isclose(m["u_maks_V"], np.max(np.abs(u0 + u)))


def test_metrik_undershoot_dan_celah():
    p = _p()
    t = np.linspace(0.0, 1.0, 101)
    gap = np.zeros_like(t)
    gap[10] = -0.004  # turun 4 mm di bawah 10 mm, simpangan awal 2 mm
    m = metrik(gap, np.zeros_like(t), np.zeros_like(t), t, p)
    assert np.isclose(m["undershoot_%"], 200.0)
    assert np.isclose(m["celah_maks_mm"], p["z0"] * 1000)