from pathlib import Path
import math
import numpy as np

INITIAL = Path("minimization/loop/min01_initial.pdb")
FINAL   = Path("minimization/loop/min05_final.pdb")

# Completed-system numbering after insertion of residues 152-158:
#
# Stage-5 339 ASH  -> 346 ASH
# Stage-5 495 2GB  -> 502 2GB
# Stage-5 515 0GB  -> 522 0GB
# Stage-5 708 WAT  -> 715 WAT
# Stage-5 779 WAT  -> 786 WAT

ASH = 346
SUGAR_ACCEPTOR = 502
SUGAR_DONOR = 522
WAT985 = 715
WAT1056 = 786


def read_pdb(path):
    atoms = {}

    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue

        serial = int(line[6:11])
        name = line[12:16].strip()
        resname = line[17:20].strip()
        resid = int(line[22:26])

        xyz = np.array([
            float(line[30:38]),
            float(line[38:46]),
            float(line[46:54]),
        ])

        element = (
            line[76:78].strip().upper()
            if len(line) >= 78 else ""
        )

        atoms[(resid, name)] = {
            "serial": serial,
            "name": name,
            "resname": resname,
            "resid": resid,
            "xyz": xyz,
            "element": element,
        }

    return atoms


def atom(atoms, resid, name):
    key = (resid, name)

    if key not in atoms:
        raise RuntimeError(
            f"Atom not found: residue {resid}, atom {name}"
        )

    return atoms[key]


def is_hydrogen(a):
    return (
        a["element"] == "H"
        or a["name"].startswith("H")
    )


def distance(a, b):
    return np.linalg.norm(a["xyz"] - b["xyz"])


def angle(a, b, c):
    # A-B-C angle, vertex B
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


def displacement_stats(initial, final, residue_set,
                       heavy_only=False):

    values = []

    for key, a0 in initial.items():

        resid, name = key

        if resid not in residue_set:
            continue

        if key not in final:
            raise RuntimeError(
                f"Atom disappeared: {key}"
            )

        a1 = final[key]

        if heavy_only and is_hydrogen(a1):
            continue

        values.append(
            distance(a0, a1)
        )

    arr = np.asarray(values)

    return (
        len(arr),
        np.sqrt(np.mean(arr**2)),
        np.max(arr),
    )


def print_disp(label, stats):
    n, rms, mx = stats

    print(
        f"{label:32s}"
        f"N={n:5d}   "
        f"RMS={rms:8.4f} Å   "
        f"MAX={mx:8.4f} Å"
    )


def relay_geometry(atoms):

    # 1:
    # 0GB522 O6-HO6 --> WAT786 O
    d1 = distance(
        atom(atoms, SUGAR_DONOR, "H6O"),
        atom(atoms, WAT1056, "O"),
    )

    a1 = angle(
        atom(atoms, SUGAR_DONOR, "O6"),
        atom(atoms, SUGAR_DONOR, "H6O"),
        atom(atoms, WAT1056, "O"),
    )

    # 2:
    # WAT786 O-H1 --> WAT715 O
    d2 = distance(
        atom(atoms, WAT1056, "H1"),
        atom(atoms, WAT985, "O"),
    )

    a2 = angle(
        atom(atoms, WAT1056, "O"),
        atom(atoms, WAT1056, "H1"),
        atom(atoms, WAT985, "O"),
    )

    # 3:
    # WAT715 O-H2 --> 2GB502 O4
    d3 = distance(
        atom(atoms, WAT985, "H2"),
        atom(atoms, SUGAR_ACCEPTOR, "O4"),
    )

    a3 = angle(
        atom(atoms, WAT985, "O"),
        atom(atoms, WAT985, "H2"),
        atom(atoms, SUGAR_ACCEPTOR, "O4"),
    )

    return [
        (d1, a1),
        (d2, a2),
        (d3, a3),
    ]


initial = read_pdb(INITIAL)
final = read_pdb(FINAL)

print("=" * 78)
print("PeOpgD MIN04 PRESERVATION AUDIT")
print("=" * 78)

print()
print("Anchor displacement relative to crystallographic coordinates")
print("-" * 78)

print_disp(
    "ALA105 heavy:",
    displacement_stats(
        initial, final, {105},
        heavy_only=True
    )
)

print_disp(
    "LEU113 heavy:",
    displacement_stats(
        initial, final, {113},
        heavy_only=True
    )
)

print_disp(
    "Both anchors heavy:",
    displacement_stats(
        initial, final, {105, 113},
        heavy_only=True
    )
)

print_disp(
    "New loop 106-112 heavy:",
    displacement_stats(
        initial, final,
        set(range(106, 113)),
        heavy_only=True
    )
)

# Everything except mobile/modelled region.
all_resids = {
    resid for resid, _ in initial.keys()
}

fixed_resids = (
    all_resids
    - set(range(105, 114))
)

print_disp(
    "All fixed heavy atoms:",
    displacement_stats(
        initial, final,
        fixed_resids,
        heavy_only=True
    )
)


print()
print("Catalytic proton relay")
print("-" * 78)

r0 = relay_geometry(initial)
r1 = relay_geometry(final)

labels = [
    "0GB522 O6-HO6 -> WAT786 O",
    "WAT786 O-H1   -> WAT715 O",
    "WAT715 O-H2   -> 2GB502 O4",
]

for i, label in enumerate(labels):

    d0, a0 = r0[i]
    d1, a1 = r1[i]

    print(label)
    print(
        f"  initial : H...A={d0:7.3f} Å   "
        f"D-H...A={a0:7.2f} deg"
    )
    print(
        f"  min04   : H...A={d1:7.3f} Å   "
        f"D-H...A={a1:7.2f} deg"
    )
    print(
        f"  change  :       {d1-d0:+7.3f} Å   "
        f"        {a1-a0:+7.2f} deg"
    )


print()
print("ASH392 / completed-system ASH346")
print("-" * 78)

ash0 = dihedral(
    atom(initial, ASH, "OD1"),
    atom(initial, ASH, "CG"),
    atom(initial, ASH, "OD2"),
    atom(initial, ASH, "HD2"),
)

ash1 = dihedral(
    atom(final, ASH, "OD1"),
    atom(final, ASH, "CG"),
    atom(final, ASH, "OD2"),
    atom(final, ASH, "HD2"),
)

print(
    f"OD1-CG-OD2-HD2 initial : {ash0:8.3f} deg"
)
print(
    f"OD1-CG-OD2-HD2 min04   : {ash1:8.3f} deg"
)
print(
    f"change                 : {ash1-ash0:+8.3f} deg"
)

print()
print("=" * 78)
print("END")
print("=" * 78)
