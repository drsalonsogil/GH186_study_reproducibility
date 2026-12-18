#!/usr/bin/env python3
import numpy as np
from pathlib import Path

A = Path("analysis")

# Full canonical trajectory had 3000 frames.
# Last 1000 frames = NPT04, dt = 0.2 ps
START = 2000
DT_PS = 0.2
BLOCK = 250       # 50 ps

def read(fname):
    with open(A/fname) as f:
        header = None
        for line in f:
            if line.startswith("#"):
                header = line[1:].split()
                break
    d = np.loadtxt(A/fname, comments="#")
    if d.ndim == 1:
        d = d.reshape(1,-1)
    return header, d

def analyse(label, x):
    x = x[START:]
    t_ns = np.arange(len(x))*DT_PS/1000.0

    slope = np.polyfit(t_ns, x, 1)[0]

    print(f"\n{label}")
    print(f"  total mean = {np.mean(x):7.3f} A")
    print(f"  total std  = {np.std(x):7.3f} A")
    print(f"  slope      = {slope:7.3f} A/ns")

    means = []

    for b in range(4):
        y=x[b*BLOCK:(b+1)*BLOCK]
        m=np.mean(y)
        means.append(m)
        print(
            f"  {b*50:3d}-{(b+1)*50:3d} ps:"
            f" mean={m:7.3f} std={np.std(y):7.3f}"
        )

    print(
        f"  delta(last-first 50 ps) = "
        f"{means[-1]-means[0]:+.3f} A"
    )

print("="*78)
print("NPT04 RMSD PLATEAU ANALYSIS")
print("="*78)

for fname,label,col in [
    ("rmsd_protein_backbone_vs_min.dat","Protein backbone",1),
    ("rmsd_protein_heavy_vs_min.dat","Protein heavy atoms",1),
]:
    h,d=read(fname)
    analyse(label,d[:,col])

h,d=read("rmsd_glucan_chains_protfit.dat")
analyse("Glucan chain 1 relative to protein",d[:,1])
analyse("Glucan chain 2 relative to protein",d[:,2])

h,d=read("rmsd_glucan_chains_self.dat")
analyse("Glucan chain 1 internal",d[:,1])
analyse("Glucan chain 2 internal",d[:,2])

# Individual reactive sugars
h,d=read("rmsd_sugar_subunits_protfit.dat")
for res in range(498,504):
    key=f"G{res}_rel"
    if key in h:
        analyse(f"Sugar {res} relative to protein",
                d[:,h.index(key)])

h,d=read("rmsd_sugar_subunits_self.dat")
for res in range(498,504):
    key=f"G{res}_self"
    if key in h:
        analyse(f"Sugar {res} internal",
                d[:,h.index(key)])
