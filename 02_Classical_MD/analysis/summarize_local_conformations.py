#!/usr/bin/env python3
import numpy as np
import re
from pathlib import Path

A = Path("analysis")

STAGES = [
    ("HEAT01b",    0,  500),
    ("NPT01",    500, 1000),
    ("NPT03",   1000, 2000),
    ("NPT04",   2000, 3000),
]

def read_dat(name):
    path = A / name
    header = None
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                header = line[1:].split()
                break
    d = np.loadtxt(path, comments="#")
    if d.ndim == 1:
        d = d.reshape(1,-1)
    if header is None:
        header = ["Frame"] + [f"col{i}" for i in range(1,d.shape[1])]
    return header, d

def circ_stats_deg(x):
    r = np.deg2rad(x)
    s = np.mean(np.sin(r))
    c = np.mean(np.cos(r))
    mean = np.rad2deg(np.arctan2(s,c))
    R = np.sqrt(s*s+c*c)
    if R > 0:
        sd = np.rad2deg(np.sqrt(max(0.0,-2.0*np.log(R))))
    else:
        sd = 180.0
    return mean, sd

def linear_stats(x):
    return np.mean(x), np.std(x), np.min(x), np.max(x), x[-1]

print("="*100)
print("LOCAL GLUCAN CONFORMATION ANALYSIS")
print("="*100)

# ----------------------------------------------------------------------
# Ring RMSD
# ----------------------------------------------------------------------
for fname, title in [
    ("rmsd_ring_498_503_protfit.dat",
     "RING RMSD relative to protein"),
    ("rmsd_ring_498_503_self.dat",
     "RING self-fit RMSD"),
]:
    h,d = read_dat(fname)
    print("\n" + "="*100)
    print(title)
    print("="*100)

    for col in range(1,d.shape[1]):
        name = h[col]
        print(f"\n{name}")
        for stage,i,j in STAGES:
            x=d[i:j,col]
            m,s,mi,ma,fin=linear_stats(x)
            print(
                f"  {stage:8s} mean={m:6.3f}  std={s:6.3f}  "
                f"min={mi:6.3f}  max={ma:6.3f}  final={fin:6.3f}"
            )

# ----------------------------------------------------------------------
# Glycosidic phi/psi
# ----------------------------------------------------------------------
h,d = read_dat("glyco_phi_psi_498_503.dat")

print("\n" + "="*100)
print("GLYCOSIDIC PHI / PSI")
print("="*100)

for col in range(1,d.shape[1]):
    name=h[col]
    print(f"\n{name}")
    for stage,i,j in STAGES:
        x=d[i:j,col]
        mean,sd=circ_stats_deg(x)
        print(
            f"  {stage:8s} circ.mean={mean:8.2f} deg   "
            f"circ.sd={sd:7.2f} deg"
        )

# ----------------------------------------------------------------------
# Hydroxymethyl omega6
# ----------------------------------------------------------------------
h,d = read_dat("omega6_498_503.dat")

print("\n" + "="*100)
print("C5-C6 / O6 ROTAMERS")
print("="*100)

for col in range(1,d.shape[1]):
    name=h[col]
    print(f"\n{name}")
    for stage,i,j in STAGES:
        x=d[i:j,col]
        mean,sd=circ_stats_deg(x)

        # broad rotamer populations around -60, +60, 180
        xm=((x+180.0)%360.0)-180.0
        gm=np.mean((xm>=-120)&(xm<0))*100
        gp=np.mean((xm>=0)&(xm<120))*100
        t=np.mean((xm>=120)|(xm<-120))*100

        print(
            f"  {stage:8s} mean={mean:8.2f} sd={sd:7.2f}   "
            f"(-120..0)={gm:5.1f}%  (0..120)={gp:5.1f}%  trans={t:5.1f}%"
        )

# ----------------------------------------------------------------------
# Puckering
# ----------------------------------------------------------------------
h,d = read_dat("pucker_498_503.dat")

print("\n" + "="*100)
print("CREMER-POPLE PUCKERING")
print("="*100)
print("Columns found:")
print("  " + " | ".join(h))

for col in range(1,d.shape[1]):
    name=h[col]
    lname=name.lower()

    print(f"\n{name}")

    for stage,i,j in STAGES:
        x=d[i:j,col]

        if "theta" in lname:
            m,s,mi,ma,fin=linear_stats(x)
            chair4=np.mean(x < 30.0)*100
            middle=np.mean((x>=30.0)&(x<=150.0))*100
            chair1=np.mean(x > 150.0)*100

            print(
                f"  {stage:8s} theta={m:7.2f}+/-{s:6.2f} "
                f"range={mi:6.1f}-{ma:6.1f} "
                f"4C1-like={chair4:5.1f}% middle={middle:5.1f}% "
                f"1C4-like={chair1:5.1f}%"
            )

        elif "amp" in lname or "q" in lname:
            m,s,mi,ma,fin=linear_stats(x)
            print(
                f"  {stage:8s} mean={m:7.3f} std={s:7.3f} "
                f"min={mi:7.3f} max={ma:7.3f}"
            )

        else:
            mean,sd=circ_stats_deg(x)
            print(
                f"  {stage:8s} circ.mean={mean:8.2f} "
                f"circ.sd={sd:7.2f}"
            )

# ----------------------------------------------------------------------
# Final NPT04 RMSF
# ----------------------------------------------------------------------
print("\n" + "="*100)
print("NPT04-ONLY RMSF")
print("="*100)

for fname,title in [
    ("rmsf_npt04_sugars.dat","Sugars"),
    ("rmsf_npt04_relay_waters.dat","Relay waters"),
    ("rmsf_npt04_Ca.dat","Ca2+"),
]:
    print(f"\n--- {title} ---")
    try:
        with open(A/fname) as f:
            print(f.read().strip())
    except FileNotFoundError:
        print("FILE NOT FOUND")

# protein top 20 NPT04 RMSF
try:
    h,d=read_dat("rmsf_npt04_protein.dat")
    order=np.argsort(d[:,1])[::-1][:20]

    print("\n--- 20 most flexible protein residues in NPT04 ---")
    for i in order:
        print(f"{int(d[i,0]):5d}  {d[i,1]:8.3f}")
except Exception as e:
    print("\nProtein RMSF parse error:",e)
