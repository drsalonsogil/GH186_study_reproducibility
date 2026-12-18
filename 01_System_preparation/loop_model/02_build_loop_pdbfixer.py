from pathlib import Path
import numpy as np

from pdbfixer import PDBFixer
from openmm.app import PDBFile
from openmm.unit import nanometer


# ======================================================================
# INPUT / OUTPUT
# ======================================================================

INPUT = Path("loop_model/PeOpgD_modeller_template.pdb")
OUTPUT = Path("loop_model/PeOpgD_pdbfixer_loop_raw.pdb")

LOOP_NAMES = [
    "LYS",   # 152
    "GLY",   # 153
    "VAL",   # 154
    "GLU",   # 155
    "GLY",   # 156
    "THR",   # 157
    "GLN",   # 158
]

EXPECTED_LOOP = {
    152: "LYS",
    153: "GLY",
    154: "VAL",
    155: "GLU",
    156: "GLY",
    157: "THR",
    158: "GLN",
}


# ======================================================================
# HELPERS
# ======================================================================

def xyz_nm(position):
    """Return an OpenMM position as a NumPy array in nm."""
    return np.asarray(
        position.value_in_unit(nanometer),
        dtype=float
    )


def distance_angstrom(pos1, pos2):
    """Distance between two OpenMM positions in Angstrom."""
    return np.linalg.norm(
        xyz_nm(pos1) - xyz_nm(pos2)
    ) * 10.0


def atom_key(atom):
    residue = atom.residue
    return (
        residue.chain.id,
        int(residue.id),
        residue.name,
        atom.name,
    )


def get_residue_by_id(topology, resid):
    matches = [
        r for r in topology.residues()
        if int(r.id) == resid
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one residue {resid}, "
            f"found {len(matches)}"
        )

    return matches[0]


def get_atom(residue, atom_name):
    matches = [
        a for a in residue.atoms()
        if a.name == atom_name
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"Residue {residue.name} {residue.id}: "
            f"expected one atom {atom_name}, "
            f"found {len(matches)}"
        )

    return matches[0]


# ======================================================================
# LOAD HEAVY-ATOM PROTEIN TEMPLATE
# ======================================================================

if not INPUT.exists():
    raise FileNotFoundError(INPUT)

fixer = PDBFixer(filename=str(INPUT))

chains = list(fixer.topology.chains())

if len(chains) != 1:
    raise RuntimeError(
        f"Expected one protein chain, found {len(chains)}"
    )

chain = chains[0]
residues_before = list(chain.residues())

print("=" * 76)
print("PDBFIXER PeOpgD LOOP BUILDER")
print("=" * 76)
print()
print("Input :", INPUT)
print("Chain :", repr(chain.id))
print("Resolved residues before insertion :", len(residues_before))


# ======================================================================
# VERIFY THE TEMPLATE BEFORE DOING ANYTHING
# ======================================================================

if len(residues_before) != 486:
    raise RuntimeError(
        f"Expected 486 resolved residues, "
        f"found {len(residues_before)}"
    )

expected_ids = (
    list(range(47, 152))
    + list(range(159, 540))
)

observed_ids = [
    int(r.id)
    for r in residues_before
]

if observed_ids != expected_ids:
    raise RuntimeError(
        "Residue numbering in input template is not the expected "
        "47-151,159-539 pattern."
    )


# Residue list is zero based:
#
# index 104 = residue 151
# index 105 = residue 159
#
left = residues_before[104]
right = residues_before[105]

print()
print(
    f"Left endpoint  : index 104 -> "
    f"{left.name} {left.id}"
)
print(
    f"Right endpoint : index 105 -> "
    f"{right.name} {right.id}"
)

if left.name != "ALA" or int(left.id) != 151:
    raise RuntimeError(
        f"Expected ALA151 at left endpoint, "
        f"found {left.name}{left.id}"
    )

if right.name != "LEU" or int(right.id) != 159:
    raise RuntimeError(
        f"Expected LEU159 at right endpoint, "
        f"found {right.name}{right.id}"
    )


# ======================================================================
# SAVE ALL ORIGINAL COORDINATES
#
# This lets us prove afterwards that PDBFixer has not moved any
# experimentally resolved heavy atom.
# ======================================================================

original_positions = {}

for atom in fixer.topology.atoms():
    key = atom_key(atom)

    if key in original_positions:
        raise RuntimeError(
            f"Duplicate atom key before reconstruction: {key}"
        )

    original_positions[key] = xyz_nm(
        fixer.positions[atom.index]
    )


print()
print(
    "Original heavy atoms recorded :",
    len(original_positions)
)


# ======================================================================
# DEFINE THE GAP MANUALLY
#
# PDBFixer missingResidues keys are:
#
#   (chain_index, residue_index_where_insertion_occurs)
#
# We insert before current residue index 105 = LEU159.
#
# We DO NOT call findMissingResidues().
# We know exactly what is missing.
# ======================================================================

fixer.missingResidues = {
    (chain.index, 105): LOOP_NAMES
}

print()
print("Manual missing-residue definition:")
print(
    f"  chain index {chain.index}, "
    "insert before resolved residue index 105"
)
print(
    "  residues: 152-158 =",
    "-".join(LOOP_NAMES)
)


# ======================================================================
# INITIALIZE PDBFIXER'S MISSING-ATOM DICTIONARIES
#
# findMissingAtoms() is called because addMissingAtoms() expects those
# structures to exist.
#
# We then EMPTY both dictionaries deliberately, so PDBFixer is forbidden
# from adding/changing heavy atoms in any EXISTING crystallographic
# residue.
#
# The only new atoms allowed are those belonging to residues 152-158.
# ======================================================================

fixer.findMissingAtoms()

n_existing_missing_atoms = sum(
    len(v) for v in fixer.missingAtoms.values()
)

n_existing_missing_terminal = sum(
    len(v) for v in fixer.missingTerminals.values()
)

print()
print("PDBFixer diagnostic before suppression:")
print(
    "  missing heavy atoms in existing residues :",
    n_existing_missing_atoms
)
print(
    "  terminal atoms proposed                  :",
    n_existing_missing_terminal
)

# Critical protection:
fixer.missingAtoms = {}
fixer.missingTerminals = {}


# ======================================================================
# BUILD ONLY THE MISSING LOOP
# ======================================================================

print()
print("Building residues 152-158...")

fixer.addMissingAtoms()

print("Loop construction completed.")


# ======================================================================
# VERIFY FINAL RESIDUE COUNT / NUMBERING / IDENTITIES
# ======================================================================

chains_after = list(fixer.topology.chains())

if len(chains_after) != 1:
    raise RuntimeError(
        f"After reconstruction expected one chain, "
        f"found {len(chains_after)}"
    )

chain_after = chains_after[0]
residues_after = list(chain_after.residues())

print()
print(
    "Residues after insertion :",
    len(residues_after)
)

if len(residues_after) != 493:
    raise RuntimeError(
        f"Expected 493 residues after insertion, "
        f"found {len(residues_after)}"
    )

ids_after = [
    int(r.id)
    for r in residues_after
]

expected_after = list(range(47, 540))

if ids_after != expected_after:
    raise RuntimeError(
        "Final numbering is not continuous 47-539."
    )


for resid, expected_name in EXPECTED_LOOP.items():
    residue = get_residue_by_id(
        fixer.topology,
        resid
    )

    if residue.name != expected_name:
        raise RuntimeError(
            f"Residue {resid}: expected {expected_name}, "
            f"found {residue.name}"
        )


print()
print("Inserted loop:")
for resid in range(152, 159):
    r = get_residue_by_id(
        fixer.topology,
        resid
    )

    atom_names = [
        a.name for a in r.atoms()
    ]

    print(
        f"  {resid:3d}  {r.name:3s}  "
        f"{len(atom_names):2d} heavy atoms  "
        + " ".join(atom_names)
    )


# ======================================================================
# VERIFY THAT NO ORIGINAL COORDINATE MOVED
# ======================================================================

after_positions = {}

for atom in fixer.topology.atoms():
    key = atom_key(atom)

    if key in original_positions:
        after_positions[key] = xyz_nm(
            fixer.positions[atom.index]
        )


missing_original_keys = (
    set(original_positions)
    - set(after_positions)
)

if missing_original_keys:
    print()
    print("ERROR: Some original atoms disappeared:")
    for key in sorted(missing_original_keys)[:20]:
        print(" ", key)

    raise RuntimeError(
        f"{len(missing_original_keys)} original atoms disappeared"
    )


max_shift_nm = 0.0
max_shift_key = None

for key, before in original_positions.items():
    after = after_positions[key]

    shift = np.linalg.norm(after - before)

    if shift > max_shift_nm:
        max_shift_nm = shift
        max_shift_key = key


max_shift_angstrom = max_shift_nm * 10.0

print()
print("Original-coordinate preservation:")
print(
    f"  maximum displacement = "
    f"{max_shift_angstrom:.8f} Å"
)

if max_shift_angstrom > 1.0e-5:
    print(
        "WARNING: an existing atom moved by more "
        "than numerical precision."
    )
    print("Largest-shift atom:", max_shift_key)


# ======================================================================
# CHECK PEPTIDE C-N DISTANCES ACROSS THE NEW REGION
# ======================================================================

print()
print("Peptide C-N distances:")
print("-" * 40)

peptide_pairs = [
    (151, 152),
    (152, 153),
    (153, 154),
    (154, 155),
    (155, 156),
    (156, 157),
    (157, 158),
    (158, 159),
]

for r1_id, r2_id in peptide_pairs:

    r1 = get_residue_by_id(
        fixer.topology,
        r1_id
    )

    r2 = get_residue_by_id(
        fixer.topology,
        r2_id
    )

    atom_c = get_atom(r1, "C")
    atom_n = get_atom(r2, "N")

    d = distance_angstrom(
        fixer.positions[atom_c.index],
        fixer.positions[atom_n.index]
    )

    print(
        f"  {r1.name}{r1_id:3d} C -- "
        f"{r2.name}{r2_id:3d} N : "
        f"{d:7.3f} Å"
    )


# ======================================================================
# SCAN NEW LOOP AGAINST THE PRE-EXISTING PROTEIN FOR HARD HEAVY-ATOM
# CONTACTS.
#
# Expected covalent endpoint bonds:
#     ALA151 C -- LYS152 N
#     GLN158 C -- LEU159 N
#
# are excluded from the clash report.
# ======================================================================

loop_atoms = []

for resid in range(152, 159):
    residue = get_residue_by_id(
        fixer.topology,
        resid
    )

    loop_atoms.extend(list(residue.atoms()))


existing_atoms = [
    atom
    for atom in fixer.topology.atoms()
    if int(atom.residue.id) not in range(152, 159)
]


expected_endpoint_bonds = {
    (151, "C", 152, "N"),
    (159, "N", 158, "C"),
}


contacts = []

for loop_atom in loop_atoms:

    lr = int(loop_atom.residue.id)

    for old_atom in existing_atoms:

        rr = int(old_atom.residue.id)

        key1 = (
            rr,
            old_atom.name,
            lr,
            loop_atom.name,
        )

        if key1 in expected_endpoint_bonds:
            continue

        d = distance_angstrom(
            fixer.positions[loop_atom.index],
            fixer.positions[old_atom.index]
        )

        if d < 1.80:
            contacts.append(
                (
                    d,
                    loop_atom.residue.name,
                    lr,
                    loop_atom.name,
                    old_atom.residue.name,
                    rr,
                    old_atom.name,
                )
            )


contacts.sort()


print()
print("New-loop / resolved-protein heavy-atom contacts < 1.80 Å:")
print("-" * 72)

if not contacts:
    print("  none")
else:
    for item in contacts[:50]:
        (
            d,
            lres,
            lid,
            latom,
            ores,
            oid,
            oatom,
        ) = item

        print(
            f"  {d:6.3f} Å   "
            f"{lres}{lid}:{latom:4s}  --  "
            f"{ores}{oid}:{oatom:4s}"
        )

    if len(contacts) > 50:
        print(
            f"  ... plus {len(contacts)-50} more"
        )


# ======================================================================
# WRITE RAW LOOP MODEL
#
# keepIds=True is essential: preserve original residue IDs 47-539.
# ======================================================================

with OUTPUT.open("w") as handle:
    PDBFile.writeFile(
        fixer.topology,
        fixer.positions,
        handle,
        keepIds=True
    )


print()
print("=" * 76)
print("RESULT")
print("=" * 76)
print("Output :", OUTPUT)
print("Protein residues :", len(residues_after))
print("Inserted residues: 152-158 = KGVEGTQ")
print(
    f"Max displacement of original atoms: "
    f"{max_shift_angstrom:.8f} Å"
)
print(
    f"Hard contacts (<1.80 Å): "
    f"{len(contacts)}"
)
print()
print("IMPORTANT:")
print("  This is ONLY a raw loop proposal.")
print("  The canonical Stage-5 PDB has NOT been modified.")
print("  Do NOT use this file for production MD yet.")
print()
print("OK")
