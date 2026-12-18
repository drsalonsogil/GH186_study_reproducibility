from pathlib import Path
import numpy as np

DRY  = Path("minimization/loop/min04_final.pdb")
SOLV = Path("coordinates/PeOpgD_min04_TIP3P_oct10.pdb")

TOL = 0.02   # Å


def read_atoms(path):
    atoms = []

    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        atoms.append({
            "name": line[12:16].strip(),
            "resname": line[17:20].strip(),
            "xyz": np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ], dtype=float),
        })

    return atoms


def extract_waters(atoms):
    waters = []
    current = None

    for a in atoms:

        if a["resname"] != "WAT":
            continue

        if a["name"] == "O":
            if current is not None:
                waters.append(current)

            current = {"O": a["xyz"]}

        elif current is not None and a["name"] in ("H1", "H2"):
            current[a["name"]] = a["xyz"]

    if current is not None:
        waters.append(current)

    return waters


dry = read_atoms(DRY)
solv = read_atoms(SOLV)

dry_wat = extract_waters(dry)
solv_wat = extract_waters(solv)

print("=" * 72)
print("FAST CRYSTAL-WATER PRESERVATION CHECK")
print("=" * 72)
print()
print("Dry waters :", len(dry_wat))
print("Final waters:", len(solv_wat))

if len(dry_wat) != 268:
    raise RuntimeError(
        f"Expected 268 dry waters, found {len(dry_wat)}"
    )


# ------------------------------------------------------------------
# Determine whether solvateOct translated the whole original system.
#
# Compare non-water/non-ion atoms in their original order.
# ------------------------------------------------------------------

ion_names = {
    "Na+", "NA", "Cl-", "CL",
}

dry_core = [
    a for a in dry
    if a["resname"] != "WAT"
]

solv_core = [
    a for a in solv
    if a["resname"] != "WAT"
    and a["resname"] not in ion_names
]

if len(dry_core) != len(solv_core):
    print(
        "WARNING: core atom counts differ:",
        len(dry_core), len(solv_core)
    )

n = min(len(dry_core), len(solv_core))

deltas = []

for i in range(n):

    a = dry_core[i]
    b = solv_core[i]

    if (
        a["name"] != b["name"]
        or a["resname"] != b["resname"]
    ):
        raise RuntimeError(
            f"Core atom order mismatch at {i}: "
            f"{a['resname']}:{a['name']} vs "
            f"{b['resname']}:{b['name']}"
        )

    deltas.append(
        b["xyz"] - a["xyz"]
    )

deltas = np.asarray(deltas)

shift = np.median(deltas, axis=0)

residual = deltas - shift

print()
print("Global solute translation:")
print(
    f"  dx={shift[0]:9.4f} "
    f"dy={shift[1]:9.4f} "
    f"dz={shift[2]:9.4f} Å"
)

print(
    "Core RMS after removing translation:",
    f"{np.sqrt(np.mean(np.sum(residual**2, axis=1))):.6f} Å"
)


# ------------------------------------------------------------------
# Match every dry crystal-water oxygen to all final water oxygens.
# ------------------------------------------------------------------

final_O = np.asarray([
    w["O"] for w in solv_wat
])

matches = []
missing = []

for i, w in enumerate(dry_wat):

    target = w["O"] + shift

    d = np.linalg.norm(
        final_O - target,
        axis=1
    )

    j = int(np.argmin(d))
    dmin = float(d[j])

    if dmin <= TOL:
        matches.append((i, j, dmin))
    else:
        missing.append((i, dmin))


# Make sure two crystal waters did not map to the same final water.
indices = [j for _, j, _ in matches]

duplicates = len(indices) - len(set(indices))

print()
print("Crystal-water matching:")
print("  matched   :", len(matches))
print("  missing   :", len(missing))
print("  duplicates:", duplicates)

if matches:
    print(
        "  max O displacement:",
        f"{max(x[2] for x in matches):.6f} Å"
    )


# ------------------------------------------------------------------
# Check H1/H2 too.
# ------------------------------------------------------------------

max_all = 0.0
worst = None

for i, j, _ in matches:

    w0 = dry_wat[i]
    w1 = solv_wat[j]

    for name in ("O", "H1", "H2"):

        if name not in w0 or name not in w1:
            raise RuntimeError(
                f"Missing {name} in water match {i}->{j}"
            )

        d = np.linalg.norm(
            (w0[name] + shift) - w1[name]
        )

        if d > max_all:
            max_all = float(d)
            worst = (i+1, j+1, name)


print(
    "  max O/H displacement:",
    f"{max_all:.6f} Å"
)

if worst:
    print(
        "  worst match:",
        f"dry crystal water #{worst[0]} -> "
        f"final water #{worst[1]} atom {worst[2]}"
    )


print()
if (
    len(matches) == 268
    and len(missing) == 0
    and duplicates == 0
):
    print("PASS: all 268 crystallographic waters are preserved.")
else:
    print("FAIL: one or more crystallographic waters were replaced.")

    if missing:
        print()
        print("Missing crystal waters:")
        for i, d in missing:
            print(
                f"  crystal water #{i+1:3d}: "
                f"nearest final O = {d:.3f} Å"
            )

print("=" * 72)
