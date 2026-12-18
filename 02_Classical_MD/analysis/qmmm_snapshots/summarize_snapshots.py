#!/usr/bin/env python3
import numpy as np

PFILE = "analysis/qmmm_snapshots/puckering_20ns_45ns.dat"
DFILE = "analysis/qmmm_snapshots/catalytic_distances.dat"
AFILE = "analysis/qmmm_snapshots/catalytic_angles.dat"
TFILE = "analysis/qmmm_snapshots/catalytic_dihedral.dat"

snapshots = ["20 ns", "45 ns"]


def read_cpptraj(fname):
    with open(fname) as f:
        header = next(line for line in f if line.startswith("#"))
    names = header[1:].split()
    data = np.loadtxt(fname, comments="#")
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return names, data


# ============================================================
# PUCKERING
# ============================================================

h, d = read_cpptraj(PFILE)

print("=" * 86)
print("CREMER-POPLE PUCKERING")
print("Frame 1 = 20 ns; Frame 2 = 45 ns")
print("=" * 86)

rings = list(range(495,523)) + list(range(524,530))

for iframe, snap in enumerate(snapshots):
    print(f"\n{snap}")
    print("Residue       phi(deg)    theta(deg)      Amp")
    print("-" * 50)

    for r in rings:
        base = f"P{r}"

        iphi = h.index(base)
        itheta = h.index(base + "[Theta]")
        iamp = h.index(base + "[Amp]")

        print(
            f"{r:7d} "
            f"{d[iframe,iphi]:12.3f} "
            f"{d[iframe,itheta]:12.3f} "
            f"{d[iframe,iamp]:10.4f}"
        )


# ============================================================
# CATALYTIC DISTANCES
# ============================================================

h, d = read_cpptraj(DFILE)

print("\n" + "=" * 86)
print("CATALYTIC DISTANCES / A")
print("=" * 86)

labels = [
    "acid_HA",
    "acid_DA",
    "scissile",
    "relay1_HA",
    "relay2_HA",
    "relay3_HA",
    "relay1_DA",
    "relay2_DA",
    "relay3_DA",
]

print(f"{'Observable':20s} {'20 ns':>12s} {'45 ns':>12s} {'Delta':>12s}")
print("-" * 60)

for name in labels:
    i = h.index(name)
    a = d[0,i]
    b = d[1,i]
    print(f"{name:20s} {a:12.4f} {b:12.4f} {b-a:+12.4f}")


# ============================================================
# ANGLES
# ============================================================

h, d = read_cpptraj(AFILE)

print("\n" + "=" * 86)
print("CATALYTIC ANGLES / degrees")
print("=" * 86)

for name in ["acid_angle","relay1_angle","relay2_angle","relay3_angle"]:
    i = h.index(name)
    print(f"{name:20s} 20 ns={d[0,i]:8.2f}   45 ns={d[1,i]:8.2f}")


# ============================================================
# ASH346 SYN DIHEDRAL
# ============================================================

h, d = read_cpptraj(TFILE)
i = h.index("ash346_syn")

print("\nASH346 OD1-CG-OD2-HD2")
print(f"20 ns = {d[0,i]:8.2f} deg")
print(f"45 ns = {d[1,i]:8.2f} deg")
