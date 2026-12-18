from pathlib import Path
import math
import numpy as np

PDB0 = Path("minimization/loop/min01_initial.pdb")
PDB1 = Path("minimization/loop/min05_final.pdb")

LOOP = set(range(106, 113))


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
            "element": (
                line[76:78].strip().upper()
                if len(line) >= 78 else ""
            ),
        })

    return atoms


def is_h(a):
    return (
        a["element"] == "H"
        or a["name"].startswith("H")
    )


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
    p0 = a["xyz"]
    p1 = b["xyz"]
    p2 = c["xyz"]
    p3 = d["xyz"]

    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2

    b1 /= np.linalg.norm(b1)

    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1

    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)

    return math.degrees(math.atan2(y, x))


def get_atom(atoms, resid, name):
    m = [
        a for a in atoms
        if a["resid"] == resid and a["name"] == name
    ]

    if len(m) != 1:
        raise RuntimeError(
            f"Expected one {resid}:{name}, found {len(m)}"
        )

    return m[0]


a0 = read_pdb(PDB0)
a1 = read_pdb(PDB1)

if len(a0) != len(a1):
    raise RuntimeError(
        f"Atom count changed: {len(a0)} -> {len(a1)}"
    )


print("=" * 78)
print("PeOpgD LOOP MIN05 ANALYSIS")
print("=" * 78)
print()
print("Atoms:", len(a1))


# ----------------------------------------------------------------------
# 1. Displacement of restrained atoms
# ----------------------------------------------------------------------

restrained_all = []
restrained_heavy = []
loop_disp = []

for x0, x1 in zip(a0, a1):

    if (
        x0["name"] != x1["name"]
        or x0["resid"] != x1["resid"]
        or x0["resname"] != x1["resname"]
    ):
        raise RuntimeError(
            "Initial/final atom order differs."
        )

    d = dist(x0, x1)

    if x1["resid"] in LOOP:
        loop_disp.append(d)
    else:
        restrained_all.append(d)

        if not is_h(x1):
            restrained_heavy.append(d)


def report_disp(name, values):
    arr = np.asarray(values)

    print(
        f"{name:32s} "
        f"RMS={np.sqrt(np.mean(arr**2)):9.5f} Å   "
        f"MAX={np.max(arr):9.5f} Å"
    )


print()
print("Coordinate displacement from pre-minimization structure")
print("-" * 78)

report_disp("Restrained atoms:", restrained_all)
report_disp("Restrained heavy atoms:", restrained_heavy)
report_disp("Free atoms 106-112:", loop_disp)


# ----------------------------------------------------------------------
# 2. Peptide geometry
# ----------------------------------------------------------------------

print()
print("Peptide-junction geometry")
print("-" * 78)

print(
    " junction       C-N(Å)    CA-C-N     C-N-CA      omega"
)

for i in range(105, 113):

    j = i + 1

    ca_i = get_atom(a1, i, "CA")
    c_i  = get_atom(a1, i, "C")
    n_j  = get_atom(a1, j, "N")
    ca_j = get_atom(a1, j, "CA")

    dcn = dist(c_i, n_j)
    a1v = angle(ca_i, c_i, n_j)
    a2v = angle(c_i, n_j, ca_j)
    omg = dihedral(ca_i, c_i, n_j, ca_j)

    print(
        f" {i:3d}-{j:<3d}      "
        f"{dcn:7.3f}   "
        f"{a1v:8.2f}   "
        f"{a2v:8.2f}   "
        f"{omg:8.2f}"
    )


# ----------------------------------------------------------------------
# 3. Heavy-heavy clashes involving loop
#
# Ignore:
#   - atoms within same residue
#   - normal peptide C(i)-N(i+1) bonds
# ----------------------------------------------------------------------

contacts = []

for i, x in enumerate(a1):

    if is_h(x):
        continue

    for y in a1[i+1:]:

        if is_h(y):
            continue

        # At least one atom must belong to loop.
        if (
            x["resid"] not in LOOP
            and y["resid"] not in LOOP
        ):
            continue

        # Ignore intramolecular distances inside same residue.
        if x["resid"] == y["resid"]:
            continue

        # Ignore peptide C-N covalent bonds.
        peptide = (
            x["name"] == "C"
            and y["name"] == "N"
            and y["resid"] == x["resid"] + 1
        ) or (
            y["name"] == "C"
            and x["name"] == "N"
            and x["resid"] == y["resid"] + 1
        )

        if peptide:
            continue

        d = dist(x, y)

        if d < 2.00:
            contacts.append((d, x, y))


contacts.sort(key=lambda z: z[0])

print()
print("Non-covalent heavy-heavy contacts involving loop < 2.00 Å")
print("-" * 78)

if not contacts:
    print("NONE")
else:
    for d, x, y in contacts:
        print(
            f"{d:6.3f} Å   "
            f"{x['resname']}{x['resid']}:{x['name']:4s} -- "
            f"{y['resname']}{y['resid']}:{y['name']:4s}"
        )


print()
print("Number of contacts < 2.00 Å:", len(contacts))

print()
print("=" * 78)
print("END")
print("=" * 78)
