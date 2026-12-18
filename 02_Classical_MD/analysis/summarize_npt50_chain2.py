#!/usr/bin/env python3

import numpy as np
from pathlib import Path

A = Path("analysis")
BLOCK = 500                  # 500 frames * 2 ps = 1 ns
NBASE = 20 * BLOCK           # first 20 ns as reference state

RES = list(range(523,530))
LINKS = [
    "524_525",
    "525_526",
    "526_527",
    "527_528",
    "528_529",
]


def read_table(fname):
    with open(fname) as f:
        header = next(x for x in f if x.startswith("#"))
    h = header[1:].split()
    d = np.loadtxt(fname, comments="#")
    if d.ndim == 1:
        d = d.reshape(1,-1)
    return h,d


def circmean(x):
    r = np.deg2rad(x)
    return np.rad2deg(
        np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r)))
    )


def circdiff(a,b):
    return ((a-b+180.0) % 360.0) - 180.0


def circstd(x):
    r = np.deg2rad(x)
    R = np.sqrt(np.mean(np.cos(r))**2 +
                np.mean(np.sin(r))**2)
    R = np.clip(R,1e-12,1.0)
    return np.rad2deg(np.sqrt(-2*np.log(R)))


# ----------------------------------------------------------------------
# Read datasets
# ----------------------------------------------------------------------

hr, dr = read_table(A/"npt50_chain2_res_relative.dat")
hg, dg = read_table(A/"npt50_chain2_glyco.dat")
hc, dc = read_table(A/"npt50_chain2_to_catalytic.dat")

contacts = {}
for r in RES:
    h,d = read_table(A/f"npt50_chain2_contact_{r}.dat")
    mind = [i for i,x in enumerate(h) if "mindist" in x.lower()]
    if not mind:
        raise RuntimeError(f"Could not find mindist column for residue {r}")
    contacts[r] = d[:,mind[0]]

n = min(len(dr),len(dg),len(dc),
        *[len(x) for x in contacts.values()])

nb = n // BLOCK

# catalytic distance column
icat = [i for i,x in enumerate(hc) if "mindist" in x.lower()][0]
catdist = dc[:n,icat]

print("="*108)
print("PeOpgD NPT50 — CHAIN 2 DIAGNOSTIC")
print("="*108)
print(f"Frames       : {n}")
print(f"Time         : {n*0.002:.3f} ns")
print(f"1-ns blocks  : {nb}")
print()


# ----------------------------------------------------------------------
# 1. Distance chain 2 -> catalytic region
# ----------------------------------------------------------------------

print("="*108)
print("1. CHAIN 2 -> CATALYTIC REGION")
print("="*108)
print("block      mean(A)   min(A)   <8A     <10A    <12A")
print("-"*65)

for b in range(nb):
    x = catdist[b*BLOCK:(b+1)*BLOCK]

    print(
        f"{b:2d}-{b+1:2d} ns   "
        f"{x.mean():7.3f}  "
        f"{x.min():7.3f}  "
        f"{100*np.mean(x<8):6.1f}% "
        f"{100*np.mean(x<10):6.1f}% "
        f"{100*np.mean(x<12):6.1f}%"
    )

print("\nOverall:")
print(f" mean = {catdist.mean():.3f} A")
print(f" min  = {catdist.min():.3f} A")
print(f" <8 A  = {100*np.mean(catdist<8):.2f}%")
print(f" <10 A = {100*np.mean(catdist<10):.2f}%")
print(f" <12 A = {100*np.mean(catdist<12):.2f}%")
print()


# ----------------------------------------------------------------------
# 2. Individual residue RMSD
# ----------------------------------------------------------------------

print("="*108)
print("2. INDIVIDUAL CHAIN-2 RESIDUE RMSD RELATIVE TO PROTEIN")
print("="*108)

idx_r = {r:hr.index(f"C2_{r}_rel") for r in RES}

print("block      " + " ".join(f"{r:>7d}" for r in RES))
print("-"*108)

for b in range(nb):
    s = slice(b*BLOCK,(b+1)*BLOCK)
    vals = [dr[s,idx_r[r]].mean() for r in RES]

    print(
        f"{b:2d}-{b+1:2d} ns  " +
        " ".join(f"{v:7.3f}" for v in vals)
    )

print("\nMean RMSD by residue:")
for r in RES:
    x = dr[:n,idx_r[r]]
    print(f"  {r}: {x.mean():.3f} +/- {x.std():.3f} A")


# ----------------------------------------------------------------------
# 3. Protein contacts
# ----------------------------------------------------------------------

print("\n"+"="*108)
print("3. CHAIN-2 / PROTEIN CONTACTS")
print("="*108)

for r in RES:

    x = contacts[r][:n]

    print(f"\nResidue {r}")
    print(
        f"overall: dmin={x.mean():.3f} A   "
        f"<4A={100*np.mean(x<4):.1f}%   "
        f"<5A={100*np.mean(x<5):.1f}%"
    )

    for b in range(nb):
        y=x[b*BLOCK:(b+1)*BLOCK]

        print(
            f" {b:2d}-{b+1:2d} ns "
            f"dmin={y.mean():6.3f} "
            f"<4A={100*np.mean(y<4):6.1f}% "
            f"<5A={100*np.mean(y<5):6.1f}%"
        )


# ----------------------------------------------------------------------
# 4. Glycosidic torsions
# ----------------------------------------------------------------------

print("\n"+"="*108)
print("4. CHAIN-2 GLYCOSIDIC TORSIONS")
print("="*108)

for link in LINKS:

    iphi = hg.index(f"phi_{link}")
    ipsi = hg.index(f"psi_{link}")

    phi = dg[:n,iphi]
    psi = dg[:n,ipsi]

    base_phi = circmean(phi[:NBASE])
    base_psi = circmean(psi[:NBASE])

    print(f"\nLink {link}")
    print(
        f"0-20 ns reference: "
        f"phi={base_phi:7.1f}  psi={base_psi:7.1f}"
    )
    print(
        "block       phi +/-cSD    dphi     "
        "psi +/-cSD    dpsi     diagnostic"
    )
    print("-"*86)

    for b in range(nb):

        s=slice(b*BLOCK,(b+1)*BLOCK)

        p = circmean(phi[s])
        q = circmean(psi[s])

        psd = circstd(phi[s])
        qsd = circstd(psi[s])

        dp = circdiff(p,base_phi)
        dq = circdiff(q,base_psi)

        maxchange=max(abs(dp),abs(dq))

        if maxchange >= 60:
            flag="*** BASIN CHANGE"
        elif maxchange >= 30:
            flag="** large shift"
        elif maxchange >= 20:
            flag="* shift"
        else:
            flag=""

        print(
            f"{b:2d}-{b+1:2d} ns  "
            f"{p:7.1f}+/-{psd:5.1f} "
            f"{dp:+7.1f}   "
            f"{q:7.1f}+/-{qsd:5.1f} "
            f"{dq:+7.1f}   "
            f"{flag}"
        )


# ----------------------------------------------------------------------
# 5. Compact before/after summary
# ----------------------------------------------------------------------

print("\n"+"="*108)
print("5. STATE SUMMARY")
print("="*108)

windows = [
    ("0-20",0,20),
    ("20-29",20,29),
    ("29-36",29,36),
    ("36-42",36,42),
    ("42-49",42,49),
    ("49-50",49,50),
]

for name,a,b in windows:

    s=slice(a*BLOCK,b*BLOCK)

    print(f"\n{name} ns")
    print(
        f" catalytic dmin = "
        f"{catdist[s].mean():.2f} A "
        f"(min {catdist[s].min():.2f})"
    )

    for r in RES:
        x=dr[s,idx_r[r]]
        print(f"  RMSD {r}: {x.mean():.2f} A", end="")
    print()

    for link in LINKS:
        iphi=hg.index(f"phi_{link}")
        ipsi=hg.index(f"psi_{link}")

        print(
            f"  {link}: "
            f"phi={circmean(dg[s,iphi]):7.1f} "
            f"psi={circmean(dg[s,ipsi]):7.1f}"
        )
