#!/usr/bin/env python3

import numpy as np

BLOCK = 500       # 500 frames x 2 ps = 1 ns

def read(fn):
    x = np.loadtxt(fn, comments="#")
    if x.ndim == 1:
        x = x.reshape(1,-1)
    return x[:,1]

DA  = read("analysis/npt50_acid_DA.dat")
HA  = read("analysis/npt50_acid_HA.dat")
ANG = read("analysis/npt50_acid_angle.dat")

n = min(len(DA),len(HA),len(ANG))
nb = n // BLOCK

print("="*86)
print("NPT50 ASH346 -> O2(501) CATALYTIC H-BOND")
print("="*86)

for b in range(nb):
    s = slice(b*BLOCK,(b+1)*BLOCK)

    d  = DA[s]
    h  = HA[s]
    a  = ANG[s]

    free = np.mean((d >= 2.5) & (d <= 3.4))*100

    wall = np.mean(
        ((d >= 2.2) & (d < 2.5)) |
        ((d > 3.4) & (d <= 3.8))
    )*100

    outside = np.mean((d < 2.2) | (d > 3.8))*100

    hb = np.mean((h < 2.5) & (a > 135))*100
    hb_strict = np.mean((h < 2.3) & (a > 145))*100

    print(
        f"{b:2d}-{b+1:2d} ns  "
        f"OD2-O2={d.mean():5.3f}+/-{d.std():5.3f}  "
        f"HD2-O2={h.mean():5.3f}  "
        f"angle={a.mean():6.1f}  "
        f"free={free:5.1f}%  "
        f"wall={wall:5.1f}%  "
        f"outside={outside:5.1f}%  "
        f"HB={hb:5.1f}%  "
        f"HBstrict={hb_strict:5.1f}%"
    )

print("\nOVERALL")
print(f"OD2-O2       = {DA.mean():.3f} +/- {DA.std():.3f} A")
print(f"HD2-O2       = {HA.mean():.3f} +/- {HA.std():.3f} A")
print(f"angle        = {ANG.mean():.1f} +/- {ANG.std():.1f} deg")
print(f"HB occupancy = {100*np.mean((HA<2.5)&(ANG>135)):.1f}%")
