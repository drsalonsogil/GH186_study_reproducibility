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

# ------------------------------------------------------------
# Basic readers
# ------------------------------------------------------------

def read_cpptraj(fname):
    path = A / fname
    header = None

    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                header = line[1:].split()
                break

    data = np.loadtxt(path, comments="#")

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if header is None:
        header = [f"col{i}" for i in range(data.shape[1])]

    return header, data


def stats(x):
    return (
        np.mean(x),
        np.std(x),
        np.min(x),
        np.max(x),
        x[-1],
    )


def fmt(x):
    m, s, mi, ma, fin = stats(x)
    return (
        f"mean={m:7.3f} std={s:7.3f} "
        f"min={mi:7.3f} max={ma:7.3f} final={fin:7.3f}"
    )


def residue_dataset_map(header, data):
    """
    Map residue number -> trajectory array using CPPTRAJ dataset names
    such as G494_rel, G501_self, etc.
    """
    result = {}

    for col in range(1, min(len(header), data.shape[1])):
        name = header[col]

        # Prefer G### pattern
        m = re.search(r'G(\d+)', name)

        # Generic fallback: any 3-digit residue number
        if not m:
            m = re.search(r'(\d{3,4})', name)

        if m:
            result[int(m.group(1))] = data[:, col]

    return result


# ------------------------------------------------------------
# Residue names from topology-derived resinfo
# ------------------------------------------------------------

resnames = {}

info = A / "glucan_resinfo.txt"
if info.exists():
    with open(info) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 2 and p[0].isdigit():
                r = int(p[0])
                if 494 <= r <= 529:
                    resnames[r] = p[1]

# ------------------------------------------------------------
# Start report
# ------------------------------------------------------------

out = []

out.append("=" * 92)
out.append("PeOpgD STRUCTURAL ANALYSIS")
out.append("=" * 92)
out.append("Reference: minimized min06 structure")
out.append("Trajectory: heat01b + NPT01 + NPT03 + NPT04")
out.append("NPT02 excluded")
out.append("")

# ============================================================
# 1. Protein RMSD
# ============================================================

out.append("=" * 92)
out.append("1. PROTEIN RMSD VS MINIMIZED STRUCTURE")
out.append("=" * 92)

for fname, label in [
    ("rmsd_protein_backbone_vs_min.dat", "Protein backbone"),
    ("rmsd_protein_heavy_vs_min.dat", "Protein heavy atoms"),
]:
    h, d = read_cpptraj(fname)
    x = d[:, 1]

    out.append(f"\n{label}")
    out.append("  ALL      " + fmt(x))

    for stage, i, j in STAGES:
        if len(x) >= j:
            out.append(f"  {stage:8s} " + fmt(x[i:j]))

# ============================================================
# 2. Whole glucan chains
# ============================================================

out.append("")
out.append("=" * 92)
out.append("2. GLUCAN-CHAIN RMSD")
out.append("=" * 92)

for fname, title in [
    (
        "rmsd_glucan_chains_protfit.dat",
        "Protein-fit: movement/reorientation relative to enzyme",
    ),
    (
        "rmsd_glucan_chains_self.dat",
        "Self-fit: internal deformation of each glucan chain",
    ),
]:
    h, d = read_cpptraj(fname)

    out.append(f"\n{title}")
    out.append("Columns: " + " | ".join(h))

    for col in range(1, d.shape[1]):
        name = h[col] if col < len(h) else f"chain{col}"
        x = d[:, col]

        out.append(f"\n  {name}")
        out.append("    ALL      " + fmt(x))

        for stage, i, j in STAGES:
            if len(x) >= j:
                out.append(f"    {stage:8s} " + fmt(x[i:j]))

# ============================================================
# 3. Individual carbohydrate residues
# ============================================================

hp, dp = read_cpptraj("rmsd_sugar_subunits_protfit.dat")
hs, ds = read_cpptraj("rmsd_sugar_subunits_self.dat")

prot_map = residue_dataset_map(hp, dp)
self_map = residue_dataset_map(hs, ds)

out.append("")
out.append("=" * 92)
out.append("3. INDIVIDUAL CARBOHYDRATE RMSD")
out.append("=" * 92)
out.append(
    "prot-fit = position/orientation relative to protein; "
    "self-fit = internal residue deformation"
)
out.append(
    "ROH terminal residues may have no meaningful self-fit RMSD "
    "and are therefore reported as N/A."
)
out.append("")

out.append(
    f"{'Res':>5s} {'Type':>5s} "
    f"{'ProtMean':>9s} {'ProtMax':>9s} {'ProtFinal':>10s} "
    f"{'SelfMean':>9s} {'SelfMax':>9s} {'SelfFinal':>10s}"
)

sugar_rows = []

for res in range(494, 530):

    xp = prot_map.get(res)
    xs = self_map.get(res)

    pmean = pmax = pfinal = np.nan
    smean = smax = sfinal = np.nan

    if xp is not None:
        pmean = np.mean(xp)
        pmax = np.max(xp)
        pfinal = xp[-1]

    if xs is not None:
        smean = np.mean(xs)
        smax = np.max(xs)
        sfinal = xs[-1]

    sugar_rows.append({
        "res": res,
        "name": resnames.get(res, "?"),
        "prot_mean": pmean,
        "prot_max": pmax,
        "prot_final": pfinal,
        "self_mean": smean,
        "self_max": smax,
        "self_final": sfinal,
    })

    def v(x):
        return f"{x:9.3f}" if np.isfinite(x) else f"{'N/A':>9s}"

    out.append(
        f"{res:5d} {resnames.get(res,'?'):>5s} "
        f"{v(pmean)} {v(pmax)} {v(pfinal)} "
        f"{v(smean)} {v(smax)} {v(sfinal)}"
    )

# ------------------------------------------------------------
# Reactive region by stage
# ------------------------------------------------------------

out.append("")
out.append("Reactive-region carbohydrate residues 498-503, by stage:")

for res in range(498, 504):

    xp = prot_map.get(res)
    xs = self_map.get(res)

    out.append(f"\nResidue {res} {resnames.get(res,'?')}")

    for stage, i, j in STAGES:

        pp = (
            f"{np.mean(xp[i:j]):6.3f} +/- {np.std(xp[i:j]):6.3f}"
            if xp is not None and len(xp) >= j
            else "N/A"
        )

        ss = (
            f"{np.mean(xs[i:j]):6.3f} +/- {np.std(xs[i:j]):6.3f}"
            if xs is not None and len(xs) >= j
            else "N/A"
        )

        out.append(
            f"  {stage:8s} prot-fit={pp:>17s}   self-fit={ss:>17s}"
        )

# ------------------------------------------------------------
# Rankings
# ------------------------------------------------------------

valid_p = [
    r for r in sugar_rows
    if np.isfinite(r["prot_mean"])
]

valid_s = [
    r for r in sugar_rows
    if np.isfinite(r["self_mean"])
]

out.append("")
out.append("Largest mean protein-relative carbohydrate RMSD:")

for r in sorted(
    valid_p,
    key=lambda z: z["prot_mean"],
    reverse=True
)[:10]:
    extra = (
        f"{r['self_mean']:.3f}"
        if np.isfinite(r["self_mean"])
        else "N/A"
    )
    out.append(
        f"  {r['res']:3d} {r['name']:>4s}: "
        f"mean={r['prot_mean']:.3f} "
        f"max={r['prot_max']:.3f} "
        f"self-mean={extra}"
    )

out.append("")
out.append("Largest mean internal carbohydrate deformation:")

for r in sorted(
    valid_s,
    key=lambda z: z["self_mean"],
    reverse=True
)[:10]:
    out.append(
        f"  {r['res']:3d} {r['name']:>4s}: "
        f"self-mean={r['self_mean']:.3f} "
        f"self-max={r['self_max']:.3f} "
        f"prot-mean={r['prot_mean']:.3f}"
    )

# ============================================================
# 4. RMSF
# ============================================================

out.append("")
out.append("=" * 92)
out.append("4. RMSF")
out.append("=" * 92)

# Protein
h, d = read_cpptraj("rmsf_protein_heavy_byres.dat")

res = d[:, 0].astype(int)
val = d[:, 1]

out.append(
    f"\nProtein RMSF: mean={np.mean(val):.3f} A  "
    f"median={np.median(val):.3f} A  "
    f"max={np.max(val):.3f} A"
)

idx = np.argsort(val)[::-1][:20]

out.append("20 most flexible protein residues:")

for i in idx:
    out.append(
        f"  {res[i]:4d}  RMSF={val[i]:7.3f}"
    )

# Sugars
h, d = read_cpptraj("rmsf_sugars_heavy_byres.dat")

out.append("")
out.append("Carbohydrate RMSF by residue:")
out.append(f"{'Res':>5s} {'Type':>5s} {'RMSF':>9s}")

for row in d:
    r = int(row[0])
    out.append(
        f"{r:5d} {resnames.get(r,'?'):>5s} {row[1]:9.3f}"
    )

# Crystal waters
h, d = read_cpptraj("rmsf_crystal_waters_O_byres.dat")

wres = d[:, 0].astype(int)
wrmsf = d[:, 1]

out.append("")
out.append(
    f"Crystal-water O RMSF: mean={np.mean(wrmsf):.3f} A  "
    f"median={np.median(wrmsf):.3f} A  "
    f"max={np.max(wrmsf):.3f} A"
)

for target in [715, 786]:
    q = np.where(wres == target)[0]
    if len(q):
        out.append(
            f"  Relay WAT{target}: RMSF={wrmsf[q[0]]:.3f} A"
        )

idx = np.argsort(wrmsf)[::-1][:20]

out.append("20 most mobile crystallographic waters:")

for i in idx:
    out.append(
        f"  WAT{wres[i]:4d}  RMSF={wrmsf[i]:7.3f}"
    )

# Ca / Na
for fname, title in [
    ("rmsf_Ca.dat", "Ca2+"),
    ("rmsf_Na.dat", "Na+"),
]:
    try:
        h, d = read_cpptraj(fname)

        out.append(f"\n{title} RMSF:")
        for row in d:
            out.append(
                "  " + " ".join(
                    f"{x:10.4f}" for x in row
                )
            )

    except Exception as e:
        out.append(
            f"\n{title}: could not parse ({e})"
        )

# ============================================================
# 5. Per-residue RMSD vs minimized structure
# ============================================================

try:
    h, d = read_cpptraj(
        "rmsd_perres_vs_min_average.dat"
    )

    rcol = d[:, 0].astype(int)
    vcol = d[:, -1]

    out.append("")
    out.append("=" * 92)
    out.append("5. MEAN PER-RESIDUE RMSD VS MINIMIZED STRUCTURE")
    out.append("=" * 92)

    idx = np.argsort(vcol)[::-1][:25]

    out.append("25 largest residue deviations:")

    for i in idx:
        out.append(
            f"  residue {rcol[i]:4d}: "
            f"RMSD={vcol[i]:7.3f}"
        )

    out.append("")
    out.append("Carbohydrate residues 494-529:")

    for i in range(len(rcol)):
        if 494 <= rcol[i] <= 529:
            out.append(
                f"  residue {rcol[i]:4d}: "
                f"RMSD={vcol[i]:7.3f}"
            )

except Exception as e:
    out.append("")
    out.append(
        "Per-residue RMSD could not be parsed automatically: "
        + str(e)
    )

# ============================================================
# CSV
# ============================================================

with open(A / "sugar_rmsd_summary.csv", "w") as fh:

    fh.write(
        "residue,type,prot_mean,prot_max,prot_final,"
        "self_mean,self_max,self_final\n"
    )

    for r in sugar_rows:

        def csvv(x):
            return (
                f"{x:.6f}"
                if np.isfinite(x)
                else ""
            )

        fh.write(
            f"{r['res']},{r['name']},"
            f"{csvv(r['prot_mean'])},"
            f"{csvv(r['prot_max'])},"
            f"{csvv(r['prot_final'])},"
            f"{csvv(r['self_mean'])},"
            f"{csvv(r['self_max'])},"
            f"{csvv(r['self_final'])}\n"
        )

# ------------------------------------------------------------
# Output
# ------------------------------------------------------------

text = "\n".join(out)
print(text)
