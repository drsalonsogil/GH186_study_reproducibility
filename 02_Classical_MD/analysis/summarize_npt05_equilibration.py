#!/usr/bin/env python3

import numpy as np
from pathlib import Path

A = Path("analysis")
BLOCK = 400          # 400 frames x 0.5 ps = 200 ps
DT_NS = 0.0005

def read(name):
    with open(A/name) as f:
        header = None
        for line in f:
            if line.startswith("#"):
                header=line[1:].split()
                break
    d=np.loadtxt(A/name,comments="#")
    if d.ndim==1:
        d=d.reshape(1,-1)
    return header,d

def linear(label,x):
    print(f"\n{label}")
    t=np.arange(len(x))*DT_NS
    slope=np.polyfit(t,x,1)[0]

    print(f"  ALL mean={np.mean(x):7.3f} std={np.std(x):7.3f} slope={slope:+8.3f} A/ns")

    means=[]
    stds=[]

    for b in range(5):
        y=x[b*BLOCK:(b+1)*BLOCK]
        m=np.mean(y); s=np.std(y)
        means.append(m); stds.append(s)

        print(
            f"  {b*200:4d}-{(b+1)*200:4d} ps "
            f"mean={m:7.3f} std={s:7.3f}"
        )

    print(
        f"  first->last block delta = {means[-1]-means[0]:+.3f}"
    )
    print(
        f"  block mean range        = {max(means)-min(means):.3f}"
    )

def circular(label,x):
    print(f"\n{label}")
    for b in range(5):
        y=np.deg2rad(x[b*BLOCK:(b+1)*BLOCK])
        s=np.mean(np.sin(y))
        c=np.mean(np.cos(y))
        mean=np.rad2deg(np.arctan2(s,c))
        R=np.sqrt(s*s+c*c)
        sd=np.rad2deg(np.sqrt(max(0,-2*np.log(max(R,1e-12)))))

        print(
            f"  {b*200:4d}-{(b+1)*200:4d} ps "
            f"mean={mean:8.2f} sd={sd:6.2f}"
        )

print("="*90)
print("NPT05 1-ns EQUILIBRATION / STATIONARITY ANALYSIS")
print("="*90)

# Protein
h,d=read("npt05_protein_bb.dat")
linear("Protein backbone",d[:,1])

h,d=read("npt05_protein_heavy.dat")
linear("Protein heavy atoms",d[:,1])

# Chains
h,d=read("npt05_chains_rel.dat")
linear("Glucan chain 1 relative to protein",d[:,1])
linear("Glucan chain 2 relative to protein",d[:,2])

h,d=read("npt05_chains_self.dat")
linear("Glucan chain 1 internal",d[:,1])
linear("Glucan chain 2 internal",d[:,2])

# Sugars
h,d=read("npt05_sugars_rel.dat")
for i,res in enumerate(range(498,504),start=1):
    linear(f"Sugar {res} relative to protein",d[:,i])

h,d=read("npt05_sugars_self.dat")
for i,res in enumerate(range(498,504),start=1):
    linear(f"Sugar {res} internal",d[:,i])

# Catalytic geometry
for fname,label in [
    ("npt05_acid_HA.dat","ASH346 HD2...O2(501)"),
    ("npt05_acid_DA.dat","ASH346 OD2...O2(501)"),
    ("npt05_glyco_CO.dat","Scissile O2(501)-C1(502)"),
    ("npt05_r1_HA.dat","Relay 1 H...A"),
    ("npt05_r2_HA.dat","Relay 2 H...A"),
    ("npt05_r3_HA.dat","Relay 3 H...A"),
]:
    h,d=read(fname)
    linear(label,d[:,1])

for fname,label in [
    ("npt05_acid_ang.dat","ASH346 donor angle"),
    ("npt05_ash_OCOH.dat","ASH346 O-C-O-H"),
    ("npt05_r1_ang.dat","Relay 1 angle"),
    ("npt05_r2_ang.dat","Relay 2 angle"),
    ("npt05_r3_ang.dat","Relay 3 angle"),
]:
    h,d=read(fname)
    circular(label,d[:,1])

# Glycosidic torsions
h,d=read("npt05_glyco_torsions.dat")
for i in range(1,d.shape[1]):
    circular(h[i],d[:,i])

# O6 rotamers
h,d=read("npt05_omega6.dat")
for i in range(1,d.shape[1]):
    circular(h[i],d[:,i])

# Pucker 502
h,d=read("npt05_pucker502.dat")
print("\n502 = -1 sugar Cremer-Pople")
print("  columns:", " | ".join(h))
for i in range(1,d.shape[1]):
    x=d[:,i]
    if "Theta" in h[i]:
        print(f"\n{h[i]}")
        for b in range(5):
            y=x[b*BLOCK:(b+1)*BLOCK]
            print(
                f"  {b*200:4d}-{(b+1)*200:4d} ps "
                f"mean={np.mean(y):7.2f} std={np.std(y):6.2f} "
                f"min={np.min(y):6.1f} max={np.max(y):6.1f}"
            )

print("\n" + "="*90)
print("NPT05 RMSF")
print("="*90)

for fname in [
    "npt05_rmsf_sugars.dat",
    "npt05_rmsf_relay.dat",
    "npt05_rmsf_Ca.dat",
]:
    print(f"\n--- {fname} ---")
    print((A/fname).read_text().strip())

h,d=read("npt05_rmsf_protein.dat")
idx=np.argsort(d[:,1])[::-1][:20]

print("\n20 most flexible protein residues during NPT05:")
for i in idx:
    print(f"  {int(d[i,0]):4d}  {d[i,1]:7.3f}")
