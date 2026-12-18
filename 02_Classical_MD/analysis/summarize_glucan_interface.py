#!/usr/bin/env python3

import numpy as np
from pathlib import Path

D = Path("analysis/interface")

def read_cpptraj(path):
    header = None

    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                header = line[1:].split()
                break

    data = np.loadtxt(path, comments="#")

    if data.ndim == 1:
        data = data.reshape(1, -1)

    return header, data


def get_mindist(res):
    h, d = read_cpptraj(D / f"MD{res}.dat")

    for i, name in enumerate(h):
        if "mindist" in name.lower():
            return d[:, i]

    raise RuntimeError(
        f"No mindist column found for residue {res}: {h}"
    )


def get_sasa(res):
    h, d = read_cpptraj(D / f"SASA{res}.dat")

    if d.shape[1] < 2:
        raise RuntimeError(
            f"Unexpected SASA file for residue {res}: {h}"
        )

    return d[:, 1]


print(
    "Res   <dmin>   <3.5A   <4.0A   <5.0A    SASA\n"
    "       (A)      (%)     (%)     (%)     (A2)"
)
print("-" * 58)

rows = {}

for r in range(494, 530):

    x = get_mindist(r)
    s = get_sasa(r)

    rows[r] = {
        "dmean": np.mean(x),
        "p35": 100*np.mean(x < 3.5),
        "p40": 100*np.mean(x < 4.0),
        "p50": 100*np.mean(x < 5.0),
        "sasa": np.mean(s),
    }

    a = rows[r]

    print(
        f"{r:3d} "
        f"{a['dmean']:8.3f} "
        f"{a['p35']:7.1f} "
        f"{a['p40']:7.1f} "
        f"{a['p50']:7.1f} "
        f"{a['sasa']:8.1f}"
    )


print("\n===== CATALYTIC REGION 498-503 =====")

for r in range(498, 504):
    a = rows[r]

    print(
        f"{r}: "
        f"<dmin>={a['dmean']:5.2f} A   "
        f"<4A={a['p40']:5.1f}%   "
        f"<5A={a['p50']:5.1f}%   "
        f"SASA={a['sasa']:6.1f} A2"
    )


print("\n===== MOBILE REGION 510-518 =====")

for r in range(510, 519):
    a = rows[r]

    print(
        f"{r}: "
        f"<dmin>={a['dmean']:5.2f} A   "
        f"<4A={a['p40']:5.1f}%   "
        f"<5A={a['p50']:5.1f}%   "
        f"SASA={a['sasa']:6.1f} A2"
    )


print("\n===== CLASSIFICATION =====")

for r in range(494, 530):
    a = rows[r]

    if a["p40"] >= 75:
        cls = "persistent protein interface"
    elif a["p40"] >= 25:
        cls = "intermittent protein contact"
    elif a["p50"] >= 25:
        cls = "peripheral/loose contact"
    else:
        cls = "mostly solvent exposed"

    print(
        f"{r:3d}: {cls:30s} "
        f"(<4A {a['p40']:5.1f}%, <5A {a['p50']:5.1f}%)"
    )
