"""
Kalibrasi parameter rekonstruksi dengan Tabel I apa adanya.

- mb      : tetap 10 kg dari Tabel I (tidak dicari)
- C       : diturunkan dari lambda5 jurnal acuan, C = R*z0/(2*11.3708)
- i0      : dari C dan mb lewat persamaan kesetimbangan (11)
- omega1, eta1, phi^2 : dicari dengan least squares

Selisih nilai eigen yang tersisa dilaporkan, tidak dipaksa.

Jalankan dari root project (venv aktif):
    python -m src.calibrate
"""
import json

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from src.model import PARAMS_PATH, build_AB, load_params

LAMBDA5_JURNAL = 11.3708
TOL = 0.1

SUMBER = {
    "C": "diturunkan dari lambda5 jurnal acuan: C = R*z0/(2*11.3708)",
    "i0": "dihitung dari C dan mb lewat persamaan kesetimbangan (11)",
    "omega1": "kalibrasi terhadap nilai eigen jurnal acuan",
    "eta1": "kalibrasi terhadap nilai eigen jurnal acuan",
    "a": "asumsi a = lg/2 (tengah bentang)",
    "mg": "turunan dari phi^2 = 2/mg dengan a = lg/2",
}

STATUS = {
    "C": "turunan",
    "i0": "turunan",
    "omega1": "kalibrasi",
    "eta1": "kalibrasi",
    "a": "asumsi",
    "mg": "asumsi",
}

LOWER = [1.0, 1e-4, np.log(1e-6)]
UPPER = [500.0, 1.0, np.log(1.0)]


def target_eigen(path=PARAMS_PATH):
    with open(path) as f:
        e = json.load(f)["eigen_jurnal"]
    return np.array(e["real"]) + 1j * np.array(e["imag"])


def build_from_x(x, base):
    """x = [omega1, eta1, log(phi^2)]. mb diambil dari base, tidak dicari."""
    omega1, eta1, logphi2 = x
    C = base["R"] * base["z0"] / (2 * LAMBDA5_JURNAL)
    mb = base["mb"]
    p = dict(base)
    p["C"] = C
    p["i0"] = base["z0"] * np.sqrt((base["me"] + mb / 4) * base["g"] / C)
    p["omega1"] = omega1
    p["eta1"] = eta1
    p["a"] = base["lg"] / 2
    p["mg"] = 2.0 / np.exp(logphi2)
    return p


def cocokkan(lam, target):
    cost = np.abs(lam[:, None] - target[None, :])
    r, c = linear_sum_assignment(cost)
    return lam[r], target[c]


def residual(x, base, target):
    A, _ = build_AB(build_from_x(x, base))
    a, b = cocokkan(np.linalg.eigvals(A), target)
    diff = a - b
    return np.concatenate([diff.real, diff.imag])


def simpan(p, err, path=PARAMS_PATH):
    with open(path) as f:
        raw = json.load(f)
    for k, sumber in SUMBER.items():
        if k == "omega1":
            sumber = f"{sumber}, selisih eigen maks {err:.3f}"
        raw[k]["nilai"] = float(p[k])
        raw[k]["status"] = STATUS[k]
        raw[k]["sumber"] = sumber
    with open(path, "w") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)


def calibrate():
    base = load_params()
    target = target_eigen()

    terbaik = None
    for w0 in [30.0, 52.0, 72.0, 100.0]:
        for e0 in [0.005, 0.02, 0.05]:
            for lp0 in [np.log(1e-5), np.log(1e-3), np.log(1e-1)]:
                x0 = np.array([w0, e0, lp0])
                hasil = least_squares(residual, x0, args=(base, target),
                                      bounds=(LOWER, UPPER))
                if terbaik is None or hasil.cost < terbaik.cost:
                    terbaik = hasil

    p = build_from_x(terbaik.x, base)
    A, _ = build_AB(p)
    a, b = cocokkan(np.linalg.eigvals(A), target)
    err = np.max(np.abs(a - b))

    print("Parameter hasil kalibrasi:")
    for k in ["C", "i0", "omega1", "eta1", "a", "mg"]:
        print(f"  {k:8s} = {p[k]:.6g}")
    print(f"  mb       = {p['mb']} (dari Tabel I, tidak dicari)")
    print(f"  eta1*omega1 = {p['eta1'] * p['omega1']:.4f}")
    pasangan = a[np.argmax(a.imag)]
    print(f"  Re pole kompleks hasil = {pasangan.real:.4f}  (jurnal acuan: -1.05)")

    print("\nNilai eigen: hasil vs jurnal acuan")
    for x, y in zip(a, b):
        print(f"  {x.real:10.4f} {x.imag:+10.4f}j   vs   {y.real:10.4f} {y.imag:+10.4f}j")
    print(f"\nSelisih maksimum: {err:.4g}")

    simpan(p, err)
    if err < TOL:
        print("Cocok dengan jurnal acuan. params.json sudah diperbarui.")
    else:
        print("Belum cocok dengan jurnal acuan. params.json sudah diperbarui dengan selisih dicatat.")
        print("Di slide, tulis bahwa parameter direkonstruksi dan selisihnya dilaporkan.")


if __name__ == "__main__":
    calibrate()