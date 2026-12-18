#!/usr/bin/env python3

import numpy as np
from pathlib import Path

A = Path("analysis")

DT_NS = 0.002
BLOCK = 500               # 1 ns

def read(name):
    header = None
    with open(A/name) as fh:
        for line in fh:
            if line.startswith("#"):
                header = line[1:].split()
                break

    d = np.loadtxt(A/name, comments="#")
    if d.ndim == 1:
        d = d.reshape(1,-1)

    return header,d

def circular_mean_sd(x):
    r=np.deg2rad(x)
    ss=np.mean(np.sin(r))
    cc=np.mean(np.cos(r))
    m=np.rad2deg(np.arctan2(ss,cc))
    R=np.sqrt(ss*ss+cc*cc)
    sd=np.rad2deg(np.sqrt(max(0,-2*np.log(max(R,1e-12)))))
    return m,sd

# Determine number of frames
_, test = read("npt07_protein_bb.dat")
N=len(test)
nfull=N//BLOCK
total_ns=N*DT_NS

print("="*96)
print("PeOpgD NPT07 RUNNING EQUILIBRATION ANALYSIS")
print("="*96)
print(f"Frames read       : {N}")
print(f"Time represented  : {total_ns:.3f} ns")
print(f"Complete 1-ns blocks: {nfull}")

def linear_blocks(label,x,unit="A"):
    print("\n"+label)

    t=np.arange(len(x))*DT_NS
    slope=np.polyfit(t,x,1)[0] if len(x)>1 else np.nan

    print(
        f"  ALL: mean={np.mean(x):8.3f} "
        f"std={np.std(x):7.3f} "
        f"slope={slope:+8.4f} {unit}/ns"
    )

    means=[]

    for b in range(nfull):
        y=x[b*BLOCK:(b+1)*BLOCK]
        m=np.mean(y)
        means.append(m)

        print(
            f"  {b:2d}-{b+1:2d} ns  "
            f"{m:8.3f} +/- {np.std(y):7.3f}"
        )

    if means:
        print(
            f"  block-range={max(means)-min(means):.3f} {unit}   "
            f"first->last={means[-1]-means[0]:+.3f} {unit}"
        )

def circular_blocks(label,x):
    print("\n"+label)

    for b in range(nfull):
        y=x[b*BLOCK:(b+1)*BLOCK]
        m,s=circular_mean_sd(y)

        print(
            f"  {b:2d}-{b+1:2d} ns  "
            f"{m:8.2f} +/- {s:6.2f} deg"
        )

# ============================================================
# RMSD
# ============================================================

print("\n"+"="*96)
print("1. RMSD / STATIONARITY")
print("="*96)

for fname,label in [
    ("npt07_protein_bb.dat","Protein backbone"),
    ("npt07_protein_heavy.dat","Protein heavy atoms"),
]:
    h,d=read(fname)
    linear_blocks(label,d[:,1])

h,d=read("npt07_interface_rmsd.dat")
linear_blocks("Glucan interface 494-509 relative to protein",d[:,1])
linear_blocks("Glucan interface 494-509 internal",d[:,2])

h,d=read("npt07_catalytic_region_rmsd.dat")
linear_blocks("Catalytic glucan 498-503 relative to protein",d[:,1])
linear_blocks("Catalytic glucan 498-503 internal",d[:,2])

h,d=read("npt07_chains_rel.dat")
linear_blocks("Whole chain 1 494-522 relative [secondary]",d[:,1])
linear_blocks("Whole chain 2 523-529 relative [secondary]",d[:,2])

h,d=read("npt07_chains_self.dat")
linear_blocks("Whole chain 1 internal [secondary]",d[:,1])
linear_blocks("Whole chain 2 internal [secondary]",d[:,2])

h,d=read("npt07_sugars_rel.dat")
for i,res in enumerate(range(498,504),1):
    linear_blocks(f"Sugar {res} relative",d[:,i])

h,d=read("npt07_sugars_self.dat")
for i,res in enumerate(range(498,504),1):
    linear_blocks(f"Sugar {res} internal",d[:,i])

# ============================================================
# ASH346
# ============================================================

print("\n"+"="*96)
print("2. ASH346 CATALYTIC ACID")
print("="*96)

h,phi=read("npt07_ash_dihedral.dat")
x=((phi[:,1]+180)%360)-180

circular_blocks("ASH346 OD1-CG-OD2-HD2",x)

print("\nASH346 syn-wall occupancy:")
for b in range(nfull):
    y=np.abs(x[b*BLOCK:(b+1)*BLOCK])

    free=100*np.mean(y<=40)
    wall=100*np.mean((y>40)&(y<=80))
    escape=100*np.mean(y>80)

    print(
        f"  {b:2d}-{b+1:2d} ns  "
        f"|phi|<=40: {free:6.2f}%   "
        f"wall: {wall:6.2f}%   "
        f"|phi|>80: {escape:6.2f}%"
    )

for fname,label in [
    ("npt07_acid_HA.dat","HD2...O2(501)"),
    ("npt07_acid_DA.dat","OD2...O2(501)"),
    ("npt07_scissile.dat","O2(501)-C1(502)"),
]:
    h,d=read(fname)
    linear_blocks(label,d[:,1])

h,d=read("npt07_acid_angle.dat")
linear_blocks("OD2-HD2...O2(501) angle",d[:,1],"deg")

# Joint catalytic acid geometry
_,dha=read("npt07_acid_HA.dat")
_,daa=read("npt07_acid_angle.dat")

print("\nCatalytically oriented ASH346 occupancy (H-A <2.5 A AND angle >135 deg):")
for b in range(nfull):
    r=dha[b*BLOCK:(b+1)*BLOCK,1]
    a=daa[b*BLOCK:(b+1)*BLOCK,1]

    good=100*np.mean((r<2.5)&(a>135))

    print(f"  {b:2d}-{b+1:2d} ns  {good:6.2f}%")

# ============================================================
# Proton wire
# ============================================================

print("\n"+"="*96)
print("3. PROTON WIRE")
print("="*96)

for k in (1,2,3):
    _,dd=read(f"npt07_R{k}_HA.dat")
    _,aa=read(f"npt07_R{k}_ang.dat")

    linear_blocks(f"Relay {k} H...A",dd[:,1])

    print(f"\nRelay {k} joint H-bond occupancy:")
    for b in range(nfull):
        r=dd[b*BLOCK:(b+1)*BLOCK,1]
        a=aa[b*BLOCK:(b+1)*BLOCK,1]

        loose=100*np.mean((r<2.5)&(a>135))
        strict=100*np.mean((r<2.3)&(a>135))

        print(
            f"  {b:2d}-{b+1:2d} ns  "
            f"<2.5A/>135 = {loose:6.2f}%   "
            f"<2.3A/>135 = {strict:6.2f}%"
        )

# ============================================================
# Glycosidic torsions
# ============================================================

print("\n"+"="*96)
print("4. GLYCOSIDIC TORSIONS")
print("="*96)

h,d=read("npt07_glyco_torsions.dat")

for i in range(1,d.shape[1]):
    circular_blocks(h[i],d[:,i])

# ============================================================
# O6 rotamers
# ============================================================

print("\n"+"="*96)
print("5. O6 ROTAMERS")
print("="*96)

h,d=read("npt07_omega6.dat")

for i in range(1,d.shape[1]):
    circular_blocks(h[i],d[:,i])

# ============================================================
# 502 puckering
# ============================================================

print("\n"+"="*96)
print("6. RESIDUE 502 (-1) PUCKERING / 1S3")
print("="*96)

h,d=read("npt07_pucker502.dat")

for i,name in enumerate(h):
    if "Theta" in name:
        print("\nTheta:")
        for b in range(nfull):
            y=d[b*BLOCK:(b+1)*BLOCK,i]
            print(
                f"  {b:2d}-{b+1:2d} ns "
                f"{np.mean(y):7.2f} +/- {np.std(y):6.2f} "
                f"range={np.min(y):6.1f}-{np.max(y):6.1f}"
            )

# ============================================================
# Contacts
# ============================================================

print("\n"+"="*96)
print("7. PROTEIN-GLUCAN CONTACTS")
print("="*96)

for res in list(range(498,504))+list(range(510,519)):

    h,d=read(f"npt07_contact_{res}.dat")

    idx=[
        i for i,n in enumerate(h)
        if "mindist" in n.lower()
    ][0]

    x=d[:,idx]

    print(f"\nResidue {res}:")
    print(
        f"  overall <dmin>={np.mean(x):.3f} A   "
        f"<4A={100*np.mean(x<4):.1f}%   "
        f"<5A={100*np.mean(x<5):.1f}%"
    )

    for b in range(nfull):
        y=x[b*BLOCK:(b+1)*BLOCK]

        print(
            f"  {b:2d}-{b+1:2d} ns "
            f"<dmin>={np.mean(y):5.2f} "
            f"<4A={100*np.mean(y<4):5.1f}% "
            f"<5A={100*np.mean(y<5):5.1f}%"
        )

# ============================================================
# RMSF
# ============================================================

print("\n"+"="*96)
print("8. RMSF")
print("="*96)

h,d=read("npt07_rmsf_sugars.dat")

print("\nSugar RMSF:")
for row in d:
    print(f"  {int(row[0]):3d}  {row[1]:7.3f} A")

h,d=read("npt07_rmsf_relay.dat")
print("\nRelay-water RMSF:")
for row in d:
    print(f"  WAT{int(row[0])}  {row[1]:7.3f} A")

h,d=read("npt07_rmsf_Ca.dat")
print("\nCa RMSF:")
for row in d:
    print(f"  {row[1]:7.3f} A")

h,d=read("npt07_rmsf_protein.dat")
idx=np.argsort(d[:,1])[::-1][:20]

print("\n20 most flexible protein residues:")
for i in idx:
    print(
        f"  {int(d[i,0]):4d}  "
        f"{d[i,1]:7.3f} A"
    )
