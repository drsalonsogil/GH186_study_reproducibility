import math
import numpy as np
import parmed as pmd

DRY_TOP = "topology/PeOpgD_completed_dry.prmtop"
DRY_RST = "minimization/loop/min04_unrestrained_omega.rst7"

SOLV_TOP = "topology/PeOpgD_min04_TIP3P_oct10.prmtop"
SOLV_RST = "coordinates/PeOpgD_min04_TIP3P_oct10.rst7"

# 1-based Amber residue numbers in the completed dry system
ASH = 346
SUGAR_ACCEPTOR = 502
SUGAR_DONOR = 522
DRY_WAT985 = 715
DRY_WAT1056 = 786

MATCH_TOL = 0.01  # Angstrom


def xyz(struct, atom):
    return np.asarray(struct.coordinates[atom.idx], dtype=float)


def get_res(struct, resid1):
    return struct.residues[resid1 - 1]


def get_atom_from_res(res, name):
    matches = [a for a in res.atoms if a.name == name]
    if len(matches) != 1:
        raise RuntimeError(
            f"{res.name} residue {res.idx+1}: "
            f"expected one atom {name}, found {len(matches)}"
        )
    return matches[0]


def distance(struct, a, b):
    return float(np.linalg.norm(xyz(struct, a) - xyz(struct, b)))


def angle(struct, a, b, c):
    # A-B-C, vertex B
    v1 = xyz(struct, a) - xyz(struct, b)
    v2 = xyz(struct, c) - xyz(struct, b)

    x = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )
    x = np.clip(x, -1.0, 1.0)

    return math.degrees(math.acos(x))


def dihedral(struct, a, b, c, d):
    p0 = xyz(struct, a)
    p1 = xyz(struct, b)
    p2 = xyz(struct, c)
    p3 = xyz(struct, d)

    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    b1 = b1 / np.linalg.norm(b1)

    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1

    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)

    return math.degrees(math.atan2(y, x))


print("Loading structures...")

dry = pmd.load_file(DRY_TOP, xyz=DRY_RST)
solv = pmd.load_file(SOLV_TOP, xyz=SOLV_RST)

print()
print("=" * 78)
print("PeOpgD SOLVATION PRESERVATION CHECK - PRMTOP/RST7")
print("=" * 78)

print()
print("Dry atoms      :", len(dry.atoms))
print("Solvated atoms :", len(solv.atoms))
print("Dry residues   :", len(dry.residues))
print("Final residues :", len(solv.residues))


# ----------------------------------------------------------------------
# Identify waters from topology, NOT from PDB residue numbers
# ----------------------------------------------------------------------

dry_waters = [
    r for r in dry.residues
    if r.name == "WAT"
]

solv_waters = [
    r for r in solv.residues
    if r.name == "WAT"
]

print()
print("Dry crystallographic WAT :", len(dry_waters))
print("Final WAT                :", len(solv_waters))

if len(dry_waters) != 268:
    raise RuntimeError(
        f"Expected 268 dry crystal waters, found {len(dry_waters)}"
    )


# ----------------------------------------------------------------------
# Build final water O-coordinate array
# ----------------------------------------------------------------------

solv_O_xyz = []
solv_O_res = []

for r in solv_waters:
    O = get_atom_from_res(r, "O")
    solv_O_xyz.append(xyz(solv, O))
    solv_O_res.append(r)

solv_O_xyz = np.asarray(solv_O_xyz)


# ----------------------------------------------------------------------
# Match every crystallographic water by O coordinate
#
# This is independent of:
#   - residue renumbering
#   - PDB 4-digit residue overflow
#   - ordering of bulk waters
# ----------------------------------------------------------------------

mapping = {}
distances = []
missing = []

for r0 in dry_waters:

    O0 = get_atom_from_res(r0, "O")
    p0 = xyz(dry, O0)

    d = np.linalg.norm(
        solv_O_xyz - p0[None, :],
        axis=1
    )

    j = int(np.argmin(d))
    dmin = float(d[j])

    if dmin <= MATCH_TOL:
        mapping[r0.idx + 1] = solv_O_res[j]
        distances.append(dmin)
    else:
        missing.append(
            (r0.idx + 1, dmin)
        )


print()
print("Crystallographic-water preservation")
print("-" * 78)
print("Matched :", len(mapping))
print("Missing :", len(missing))

if distances:
    print(
        f"Maximum O displacement : "
        f"{max(distances):.6f} Å"
    )

if missing:
    print()
    print("Missing crystal waters:")
    for resid, d in missing:
        print(
            f"  dry WAT {resid:4d}  "
            f"nearest final WAT O = {d:8.4f} Å"
        )


# ----------------------------------------------------------------------
# Check H coordinates of matched waters too
# ----------------------------------------------------------------------

max_atom_shift = 0.0
max_atom_info = None

for dry_resid, final_res in mapping.items():

    dry_res = get_res(dry, dry_resid)

    for name in ("O", "H1", "H2"):

        a0 = get_atom_from_res(dry_res, name)
        a1 = get_atom_from_res(final_res, name)

        shift = np.linalg.norm(
            xyz(dry, a0) - xyz(solv, a1)
        )

        if shift > max_atom_shift:
            max_atom_shift = float(shift)
            max_atom_info = (
                dry_resid,
                final_res.idx + 1,
                name
            )


print(
    f"Maximum O/H crystal-water displacement: "
    f"{max_atom_shift:.6f} Å"
)

if max_atom_info:
    print(
        "Largest:",
        f"dry WAT{max_atom_info[0]} -> "
        f"final topology WAT{max_atom_info[1]} "
        f"{max_atom_info[2]}"
    )


# ----------------------------------------------------------------------
# Relay-water matching
# ----------------------------------------------------------------------

for resid in (DRY_WAT985, DRY_WAT1056):
    if resid not in mapping:
        raise RuntimeError(
            f"Relay crystal water {resid} was NOT preserved"
        )

wat985_final = mapping[DRY_WAT985]
wat1056_final = mapping[DRY_WAT1056]

print()
print("Relay-water topology mapping")
print("-" * 78)

print(
    f"dry WAT{DRY_WAT985} -> "
    f"final topology WAT{wat985_final.idx+1}"
)

print(
    f"dry WAT{DRY_WAT1056} -> "
    f"final topology WAT{wat1056_final.idx+1}"
)


# ----------------------------------------------------------------------
# Catalytic proton relay
# ----------------------------------------------------------------------

sugar_donor = get_res(solv, SUGAR_DONOR)
sugar_acceptor = get_res(solv, SUGAR_ACCEPTOR)

O6 = get_atom_from_res(sugar_donor, "O6")
H6O = get_atom_from_res(sugar_donor, "H6O")

W1056_O = get_atom_from_res(wat1056_final, "O")
W1056_H1 = get_atom_from_res(wat1056_final, "H1")

W985_O = get_atom_from_res(wat985_final, "O")
W985_H2 = get_atom_from_res(wat985_final, "H2")

O4 = get_atom_from_res(sugar_acceptor, "O4")

print()
print("Catalytic proton relay after solvation")
print("-" * 78)

print(
    f"0GB{SUGAR_DONOR} O6-H6O -> "
    f"WAT{wat1056_final.idx+1} O"
)
print(
    f"  H...A   = "
    f"{distance(solv, H6O, W1056_O):7.3f} Å"
)
print(
    f"  D-H...A = "
    f"{angle(solv, O6, H6O, W1056_O):7.2f} deg"
)

print(
    f"WAT{wat1056_final.idx+1} O-H1 -> "
    f"WAT{wat985_final.idx+1} O"
)
print(
    f"  H...A   = "
    f"{distance(solv, W1056_H1, W985_O):7.3f} Å"
)
print(
    f"  D-H...A = "
    f"{angle(solv, W1056_O, W1056_H1, W985_O):7.2f} deg"
)

print(
    f"WAT{wat985_final.idx+1} O-H2 -> "
    f"2GB{SUGAR_ACCEPTOR} O4"
)
print(
    f"  H...A   = "
    f"{distance(solv, W985_H2, O4):7.3f} Å"
)
print(
    f"  D-H...A = "
    f"{angle(solv, W985_O, W985_H2, O4):7.2f} deg"
)


# ----------------------------------------------------------------------
# ASH proton orientation
# ----------------------------------------------------------------------

ash = get_res(solv, ASH)

ash_dih = dihedral(
    solv,
    get_atom_from_res(ash, "OD1"),
    get_atom_from_res(ash, "CG"),
    get_atom_from_res(ash, "OD2"),
    get_atom_from_res(ash, "HD2"),
)

print()
print("ASH proton orientation")
print("-" * 78)
print(
    f"ASH{ASH} OD1-CG-OD2-HD2 = "
    f"{ash_dih:8.3f} deg"
)


# ----------------------------------------------------------------------
# Ion count and topology charge
# ----------------------------------------------------------------------

na_residues = [
    r for r in solv.residues
    if r.name.upper() in (
        "NA", "NA+", "SOD"
    )
]

charge = sum(
    atom.charge
    for atom in solv.atoms
)

print()
print("Final system")
print("-" * 78)
print("WAT residues :", len(solv_waters))
print("Na+ residues :", len(na_residues))
print("Total charge :", f"{charge:.6f}")


print()
print("=" * 78)

passed = (
    len(mapping) == 268
    and len(missing) == 0
    and len(solv_waters) == 19537
    and len(na_residues) == 12
    and abs(charge) < 1.0e-4
)

if passed:
    print("PASS")
else:
    print("CHECK REQUIRED")

print("=" * 78)
