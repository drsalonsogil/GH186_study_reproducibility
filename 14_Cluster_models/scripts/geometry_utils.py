"""XYZ and ORCA parsing utilities for the selected path. No legacy TS assignment code."""
import re
import numpy as np
N=1144
PAIRS=((531,541),(224,531),(216,224),(541,766))
HARTREE=627.509474

def read_frames(path):
    """Read XYZ/extxyz (including concatenated frames); check extxyz columns."""
    with path.open() as f:
        index = 0
        while True:
            line = f.readline()
            if not line:
                break
            if not line.strip():
                continue
            n = int(line)
            if n <= 0:
                raise ValueError(f"Invalid atom count: {n}")
            comment = f.readline()
            if not comment:
                raise ValueError("Missing XYZ comment")
            species, pos = 0, 1
            prop = re.search(r'\bProperties="?([^"\s]+)', comment)
            if prop:
                tokens = prop.group(1).split(":")
                if len(tokens) % 3:
                    raise ValueError("Invalid extxyz Properties")
                offsets = {}
                col = 0
                for k, kind, width in zip(tokens[::3], tokens[1::3], tokens[2::3]):
                    offsets[k] = (col, int(width))
                    col += int(width)
                if "species" not in offsets or "pos" not in offsets:
                    raise ValueError("extxyz missing species or pos")
                species, sw = offsets["species"]
                pos, pw = offsets["pos"]
                if sw != 1 or pw != 3:
                    raise ValueError("Unexpected species/pos dimensions")
            els, xyz = [], []
            for _ in range(n):
                row = f.readline().split()
                if not row:
                    raise ValueError("Truncated XYZ")
                if n == N:
                    els.append(row[species])
                    xyz.append([float(v) for v in row[pos:pos+3]])
            if n == N:
                coords = np.array(xyz)
                if coords.shape != (N,3) or not np.isfinite(coords).all():
                    raise ValueError("Invalid coordinates")
                yield index, tuple(els), coords
            index += 1

def cv(x):
    return np.array([np.linalg.norm(x[i]-x[j]) for i,j in PAIRS])

def compare(x, y):
    """Proper-rotation Kabsch RMSD, maximum aligned displacement, and CV RMSD."""
    p = x-x.mean(axis=0)
    q = y-y.mean(axis=0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.eye(3)
    d[-1,-1] = -1 if np.linalg.det(u @ vt) < 0 else 1
    displacement = np.linalg.norm(p @ u @ d @ vt-q, axis=1)
    return (float(np.sqrt(np.mean(displacement**2))),
            float(displacement.max()),
            float(np.sqrt(np.mean((cv(x)-cv(y))**2))))

def get_energy(path):
    e, normal = None, False
    if path.exists():
        with path.open(errors="replace") as f:
            for line in f:
                if "FINAL SINGLE POINT ENERGY" in line:
                    e = float(line.split()[-1])
                if "ORCA TERMINATED NORMALLY" in line:
                    normal = True
    return e, normal

