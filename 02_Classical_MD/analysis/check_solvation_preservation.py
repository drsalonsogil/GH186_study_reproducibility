from pathlib import Path
import numpy as np
import math

DRY = Path("minimization/loop/min04_final.pdb")
SOLV = Path("coordinates/PeOpgD_min04_TIP3P_oct10.pdb")

# Completed-system numbering
ASH = 346
SUGAR_ACCEPTOR = 502
SUGAR_DONOR = 522
DRY_WAT985 = 715
DRY_WAT1056 = 786

TOL = 1.0e-3  # Angstrom


def read_pdb(path):
    atoms = []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        atoms.append({
            "serial": int(line[6:11]),
            "name": line[12:16].strip(),
            "resname": line[17:20].strip(),
            "resid": int(line[22:26]),
            "xyz": np.array([
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ]),
            "element": line[76:78].strip().upper()
                       if len(line) >= 78 else "",
        })
    return atoms


def dist(a, b):
    return np.linalg.norm(a["xyz"] - b["xyz"])


def angle(a, b, c):
    v1 = a["xyz"] - b["xyz"]
    v2 = c["xyz"] - b["xyz"]
    x = np.dot(v1, v2) / (
        np.linalg.norm(v1) * np.linalg.norm(v2)
    )
    x = np.clip(x, -1.0, 1.0)
    return math.degrees(math.acos(x))


def dihedral(a, b, c, d):
    p0, p1, p2, p3 = a["xyz"], b["xyz"], c["xyz"], d["xyz"]

    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    b1 /= np.linalg.norm(b1)

    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1

    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)

    return math.degrees(math.atan2(y, x))


def get(atoms, resid, name):
    m = [
        a for a in atoms
        if a["resid"] == resid and a["name"] == name
    ]
    if len(m) != 1:
        raise RuntimeError(
            f"Expected one atom {resid}:{name}; found {len(m)}"
        )
    return m[0]


def waters(atoms):
    out = {}
    for a in atoms:
        if a["resname"] == "WAT":
            out.setdefault(a["resid"], {})[a["name"]] = a
    return out


dry = read_pdb(DRY)
solv = read_pdb(SOLV)

dry_wat = waters(dry)
solv_wat = waters(solv)

print("=" * 78)
print("PeOpgD SOLVATION PRESERVATION CHECK")
print("=" * 78)

print()
print("Dry crystallographic waters :", len(dry_wat))
print("Final WAT residues          :", len(solv_wat))

if len(dry_wat) != 268:
    raise RuntimeError(
        f"Expected 268 crystallographic waters, found {len(dry_wat)}"
    )


# ----------------------------------------------------------------------
# Match each crystallographic water by its O coordinate.
# This avoids depending on residue renumbering after addIonsRand.
# ----------------------------------------------------------------------

solv_O = [
    (resid, w["O"])
    for resid, w in solv_wat.items()
    if "O" in w
]

mapping = {}
missing = []

for dry_resid, w in dry_wat.items():

    if "O" not in w:
        raise RuntimeError(
            f"Dry water {dry_resid} has no O atom"
        )

    o0 = w["O"]

    matches = []

    for solv_resid, o1 in solv_O:
        d = dist(o0, o1)
        if d < TOL:
            matches.append((d, solv_resid))

    if len(matches) == 1:
        mapping[dry_resid] = matches[0][1]
    else:
        missing.append((dry_resid, len(matches)))


print()
print("Crystallographic-water preservation")
print("-" * 78)
print("Matched exactly :", len(mapping))
print("Missing/ambiguous:", len(missing))

if missing:
    print()
    print("Problem waters:")
    for resid, n in missing:
        print(
            f"  dry WAT {resid}: coordinate matches = {n}"
        )


# ----------------------------------------------------------------------
# Check coordinates of all three atoms for matched crystal waters
# ----------------------------------------------------------------------

max_shift = 0.0
max_item = None

for dry_resid, solv_resid in mapping.items():

    w0 = dry_wat[dry_resid]
    w1 = solv_wat[solv_resid]

    for atom_name in ("O", "H1", "H2"):

        if atom_name not in w0 or atom_name not in w1:
            raise RuntimeError(
                f"Missing {atom_name}: "
                f"dry WAT{dry_resid} -> final WAT{solv_resid}"
            )

        d = dist(w0[atom_name], w1[atom_name])

        if d > max_shift:
            max_shift = d
            max_item = (
                dry_resid,
                solv_resid,
                atom_name,
            )


print(
    f"Maximum crystal-water atom displacement: "
    f"{max_shift:.6f} Å"
)

if max_item:
    print(
        "Largest displacement:",
        f"dry WAT{max_item[0]} -> "
        f"final WAT{max_item[1]} {max_item[2]}"
    )


# ----------------------------------------------------------------------
# Relay water mapping
# ----------------------------------------------------------------------

if DRY_WAT985 not in mapping:
    raise RuntimeError(
        f"Relay WAT {DRY_WAT985} was not preserved"
    )

if DRY_WAT1056 not in mapping:
    raise RuntimeError(
        f"Relay WAT {DRY_WAT1056} was not preserved"
    )

WAT985 = mapping[DRY_WAT985]
WAT1056 = mapping[DRY_WAT1056]

print()
print("Relay-water mapping after solvation")
print("-" * 78)
print(
    f"dry WAT{DRY_WAT985}  -> final WAT{WAT985}"
)
print(
    f"dry WAT{DRY_WAT1056} -> final WAT{WAT1056}"
)


# ----------------------------------------------------------------------
# Catalytic relay in final solvated PDB
# ----------------------------------------------------------------------

print()
print("Catalytic proton relay after solvation")
print("-" * 78)

# O6-H6O -> WAT1056 O
D = get(solv, SUGAR_DONOR, "O6")
H = get(solv, SUGAR_DONOR, "H6O")
A = get(solv, WAT1056, "O")

print(
    f"0GB{SUGAR_DONOR} O6-H6O -> WAT{WAT1056} O"
)
print(
    f"  H...A   = {dist(H,A):7.3f} Å"
)
print(
    f"  D-H...A = {angle(D,H,A):7.2f} deg"
)

# WAT1056 H1 -> WAT985 O
D = get(solv, WAT1056, "O")
H = get(solv, WAT1056, "H1")
A = get(solv, WAT985, "O")

print(
    f"WAT{WAT1056} O-H1 -> WAT{WAT985} O"
)
print(
    f"  H...A   = {dist(H,A):7.3f} Å"
)
print(
    f"  D-H...A = {angle(D,H,A):7.2f} deg"
)

# WAT985 H2 -> sugar O4
D = get(solv, WAT985, "O")
H = get(solv, WAT985, "H2")
A = get(solv, SUGAR_ACCEPTOR, "O4")

print(
    f"WAT{WAT985} O-H2 -> 2GB{SUGAR_ACCEPTOR} O4"
)
print(
    f"  H...A   = {dist(H,A):7.3f} Å"
)
print(
    f"  D-H...A = {angle(D,H,A):7.2f} deg"
)


# ----------------------------------------------------------------------
# ASH syn geometry
# ----------------------------------------------------------------------

ash = dihedral(
    get(solv, ASH, "OD1"),
    get(solv, ASH, "CG"),
    get(solv, ASH, "OD2"),
    get(solv, ASH, "HD2"),
)

print()
print("ASH catalytic proton orientation")
print("-" * 78)
print(
    f"ASH{ASH} OD1-CG-OD2-HD2 = {ash:8.3f} deg"
)


# ----------------------------------------------------------------------
# Sodium count
# ----------------------------------------------------------------------

na = [
    a for a in solv
    if (
        a["element"] == "NA"
        or a["resname"].upper() in {"NA", "NA+"}
    )
]

print()
print("Ion count")
print("-" * 78)
print("Na+ atoms:", len(na))


print()
print("=" * 78)

if len(mapping) == 268 and len(na) == 12:
    print("PASS")
else:
    print("CHECK REQUIRED")

print("=" * 78)
