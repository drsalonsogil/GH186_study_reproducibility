from pathlib import Path
import numpy as np

DRY  = Path("minimization/loop/min04_final.pdb")
SOLV = Path("coordinates/PeOpgD_min04_TIP3P_oct10.pdb")

TOL = 0.02  # Å


def read_atoms(path):
    atoms = []

    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        atoms.append({
            "name": line[12:16].strip(),
            "resname": line[17:20].strip(),
            "resid": int(line[22:26]),
            "xyz": np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ], dtype=float),
        })

    return atoms


def extract_waters(atoms):
    """
    Reconstruct waters simply from sequential O/H1/H2 records.
    Does NOT use residue numbers.
    """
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

print("=" * 76)
print("PeOpgD CRYSTAL-WATER PRESERVATION CHECK v2")
print("=" * 76)


# ======================================================================
# 1. CHECK THAT THE ORIGINAL NON-WATER SYSTEM HAS NOT MOVED
#
# Original completed system:
#   protein       1-493
#   carbohydrates 494-529
#   Ca2+          530
#
# These residue IDs are safely below the PDB numbering limit.
# ======================================================================

dry_core = {}

for a in dry:

    if a["resid"] <= 530 and a["resname"] != "WAT":
        key = (a["resid"], a["resname"], a["name"])

        if key in dry_core:
            raise RuntimeError(f"Duplicate dry core key: {key}")

        dry_core[key] = a["xyz"]


solv_core = {}

for a in solv:

    if a["resid"] <= 530 and a["resname"] not in ("WAT", "Na+", "NA"):

        key = (a["resid"], a["resname"], a["name"])

        if key in dry_core:
            solv_core[key] = a["xyz"]


common = sorted(set(dry_core) & set(solv_core))

print()
print("Core-coordinate sanity check")
print("-" * 76)
print("Dry core atoms :", len(dry_core))
print("Matched core   :", len(common))

if len(common) != len(dry_core):
    print(
        "WARNING: not all core atoms matched by identity:",
        len(dry_core) - len(common)
    )


core_shifts = np.array([
    np.linalg.norm(
        dry_core[k] - solv_core[k]
    )
    for k in common
])

if len(core_shifts):
    print(
        f"Core RMS displacement : "
        f"{np.sqrt(np.mean(core_shifts**2)):.6f} Å"
    )
    print(
        f"Core MAX displacement : "
        f"{np.max(core_shifts):.6f} Å"
    )


# ======================================================================
# 2. EXTRACT ALL WATERS WITHOUT USING RESIDUE IDs
# ======================================================================

dry_wat = extract_waters(dry)
solv_wat = extract_waters(solv)

print()
print("Water counts")
print("-" * 76)
print("Dry crystallographic waters :", len(dry_wat))
print("Final waters                :", len(solv_wat))

if len(dry_wat) != 268:
    raise RuntimeError(
        f"Expected 268 dry waters, found {len(dry_wat)}"
    )

if len(solv_wat) != 19537:
    print(
        f"WARNING: expected 19537 final waters, "
        f"found {len(solv_wat)}"
    )


# ======================================================================
# 3. MATCH CRYSTAL WATERS BY THEIR O COORDINATES
# ======================================================================

final_O = np.asarray([
    w["O"] for w in solv_wat
])

matches = []
missing = []

for i, w0 in enumerate(dry_wat):

    p = w0["O"]

    d = np.linalg.norm(
        final_O - p[None, :],
        axis=1
    )

    j = int(np.argmin(d))
    dmin = float(d[j])

    if dmin <= TOL:
        matches.append((i, j, dmin))
    else:
        missing.append((i, j, dmin))


final_indices = [j for _, j, _ in matches]

duplicates = (
    len(final_indices)
    - len(set(final_indices))
)


print()
print("Crystal-water matching by O coordinate")
print("-" * 76)
print("Matched    :", len(matches))
print("Missing    :", len(missing))
print("Duplicates :", duplicates)

if matches:
    print(
        "Max matched O displacement:",
        f"{max(x[2] for x in matches):.6f} Å"
    )


# ======================================================================
# 4. CHECK H1/H2 OF MATCHED WATERS
# ======================================================================

max_atom_shift = 0.0
worst = None

for i, j, _ in matches:

    w0 = dry_wat[i]
    w1 = solv_wat[j]

    for name in ("O", "H1", "H2"):

        if name not in w0 or name not in w1:
            raise RuntimeError(
                f"Incomplete water: dry #{i+1}, final #{j+1}"
            )

        d = float(
            np.linalg.norm(
                w0[name] - w1[name]
            )
        )

        if d > max_atom_shift:
            max_atom_shift = d
            worst = (i+1, j+1, name)


print(
    "Max O/H displacement:",
    f"{max_atom_shift:.6f} Å"
)

if worst:
    print(
        f"Worst: dry crystal water #{worst[0]} "
        f"-> final water #{worst[1]} "
        f"atom {worst[2]}"
    )


# ======================================================================
# 5. REPORT ANY LOST CRYSTAL WATERS
# ======================================================================

if missing:

    print()
    print("Missing crystallographic waters")
    print("-" * 76)

    for i, j, d in missing:
        print(
            f"Crystal water #{i+1:3d}: "
            f"nearest final water #{j+1:5d}, "
            f"O distance = {d:7.3f} Å"
        )


print()
print("=" * 76)

if (
    len(matches) == 268
    and len(missing) == 0
    and duplicates == 0
    and max_atom_shift <= TOL
):
    print("PASS: ALL 268 CRYSTALLOGRAPHIC WATERS PRESERVED")
elif len(matches) == 256 and len(missing) == 12:
    print("FAIL: EXACTLY 12 CRYSTALLOGRAPHIC WATERS WERE REPLACED")
else:
    print("CHECK REQUIRED")

print("=" * 76)
