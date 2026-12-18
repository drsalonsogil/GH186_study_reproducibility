from pathlib import Path

CANONICAL = Path("input/PeOpgD_stage5_final.pdb")
LOOP_RAW  = Path("loop_model/PeOpgD_pdbfixer_loop_raw.pdb")
OUTPUT    = Path("loop_model/PeOpgD_stage5_plus_loop_raw.pdb")

# Mapping:
#
# canonical Stage-5:
#   protein 1..105   = original 47..151
#   protein 106..486 = original 159..539
#
# completed system:
#   protein 1..105   unchanged
#   loop    106..112 = original 152..158
#   old 106..486     -> 113..493
#
# Every later residue (glucans, Ca, waters) is shifted by +7.

LOOP_MAP = {
    152: 106,
    153: 107,
    154: 108,
    155: 109,
    156: 110,
    157: 111,
    158: 112,
}

EXPECTED_LOOP = {
    152: "LYS",
    153: "GLY",
    154: "VAL",
    155: "GLU",
    156: "GLY",
    157: "THR",
    158: "GLN",
}


def parse_resid(line):
    return int(line[22:26])


def rewrite_atom_line(line, serial, resid, chain=""):
    """
    Rewrite atom serial, chain ID and residue number,
    preserving atom name, residue name, coordinates,
    occupancy, B factor, element, etc.
    """
    line = line.rstrip("\n")

    # Ensure line is long enough for standard PDB columns.
    line = line.ljust(80)

    return (
        line[:6]
        + f"{serial:5d}"
        + line[11:21]
        + f"{chain:1s}"
        + f"{resid:4d}"
        + line[26:]
    ).rstrip()


# ----------------------------------------------------------------------
# Read loop atoms from PDBFixer output
# ----------------------------------------------------------------------

loop_atoms = {resid: [] for resid in range(152, 159)}

for line in LOOP_RAW.read_text().splitlines():

    if not line.startswith(("ATOM  ", "HETATM")):
        continue

    resid = parse_resid(line)

    if resid not in loop_atoms:
        continue

    resname = line[17:20].strip()

    expected = EXPECTED_LOOP[resid]

    if resname != expected:
        raise RuntimeError(
            f"Loop residue {resid}: expected {expected}, "
            f"found {resname}"
        )

    atomname = line[12:16].strip()

    # PDBFixer loop file should contain heavy atoms only.
    element = line[76:78].strip().upper() if len(line) >= 78 else ""

    if element == "H" or atomname.upper().startswith("H"):
        raise RuntimeError(
            f"Unexpected hydrogen in raw loop: "
            f"{resname}{resid} {atomname}"
        )

    loop_atoms[resid].append(line)


# Validate loop atom counts.
expected_counts = {
    152: 9,   # LYS
    153: 4,   # GLY
    154: 7,   # VAL
    155: 9,   # GLU
    156: 4,   # GLY
    157: 7,   # THR
    158: 9,   # GLN
}

for resid in range(152, 159):

    found = len(loop_atoms[resid])
    expected = expected_counts[resid]

    if found != expected:
        raise RuntimeError(
            f"Residue {resid}: expected {expected} heavy atoms, "
            f"found {found}"
        )


print("=" * 76)
print("MERGING PDBFIXER LOOP INTO CANONICAL STAGE-5 SYSTEM")
print("=" * 76)
print()
print("Canonical :", CANONICAL)
print("Loop      :", LOOP_RAW)
print("Output    :", OUTPUT)
print()
print("Loop heavy atoms:", sum(len(v) for v in loop_atoms.values()))


# ----------------------------------------------------------------------
# Build merged PDB
# ----------------------------------------------------------------------

canonical_lines = CANONICAL.read_text().splitlines()

output_lines = []

serial = 1
inserted = False

original_atoms = 0
shifted_atoms = 0

for line in canonical_lines:

    if line.startswith(("ATOM  ", "HETATM")):

        old_resid = parse_resid(line)

        # --------------------------------------------------------------
        # Insert loop immediately before old Stage-5 residue 106.
        # --------------------------------------------------------------

        if old_resid >= 106 and not inserted:

            print()
            print(
                "Inserting KGVEGTQ before canonical residue 106 "
                "(LEU159)..."
            )

            for original_resid in range(152, 159):

                new_resid = LOOP_MAP[original_resid]

                for loop_line in loop_atoms[original_resid]:

                    newline = rewrite_atom_line(
                        loop_line,
                        serial=serial,
                        resid=new_resid,
                        chain=""
                    )

                    output_lines.append(newline)
                    serial += 1

            inserted = True

        # --------------------------------------------------------------
        # Existing residue numbering
        # --------------------------------------------------------------

        if old_resid <= 105:
            new_resid = old_resid
        else:
            new_resid = old_resid + 7

        newline = rewrite_atom_line(
            line,
            serial=serial,
            resid=new_resid,
            chain=""
        )

        output_lines.append(newline)

        original_atoms += 1

        if new_resid != old_resid:
            shifted_atoms += 1

        serial += 1

    elif line.startswith("TER"):

        # Keep chain/component boundaries.
        output_lines.append("TER")

    elif line.startswith("END"):

        # Write our own END later.
        continue


if not inserted:
    raise RuntimeError(
        "Loop was never inserted. "
        "Canonical residue 106 was not encountered."
    )


output_lines.append("END")

OUTPUT.write_text(
    "\n".join(output_lines) + "\n"
)


# ----------------------------------------------------------------------
# Validate output
# ----------------------------------------------------------------------

atoms_total = 0
residue_names = {}

for line in OUTPUT.read_text().splitlines():

    if not line.startswith(("ATOM  ", "HETATM")):
        continue

    atoms_total += 1

    resid = parse_resid(line)
    resname = line[17:20].strip()

    residue_names.setdefault(resid, resname)


expected_atoms = 9263 + 49

if atoms_total != expected_atoms:
    raise RuntimeError(
        f"Expected {expected_atoms} atoms before LEaP, "
        f"found {atoms_total}"
    )


# Verify newly inserted loop in completed-system numbering.
completed_expected = {
    106: "LYS",
    107: "GLY",
    108: "VAL",
    109: "GLU",
    110: "GLY",
    111: "THR",
    112: "GLN",
}

for resid, expected in completed_expected.items():

    found = residue_names.get(resid)

    if found != expected:
        raise RuntimeError(
            f"Completed residue {resid}: "
            f"expected {expected}, found {found}"
        )


# Original LEU106 should now be LEU113.
if residue_names.get(113) != "LEU":
    raise RuntimeError(
        f"Expected original LEU106 -> LEU113, "
        f"found {residue_names.get(113)}"
    )


# Original ROH487 should now be ROH494.
if residue_names.get(494) != "ROH":
    raise RuntimeError(
        f"Expected original ROH487 -> ROH494, "
        f"found {residue_names.get(494)}"
    )


# Original Ca residue 523 -> 530.
if residue_names.get(530) != "CA":
    raise RuntimeError(
        f"Expected original Ca523 -> Ca530, "
        f"found {residue_names.get(530)}"
    )


print()
print("=" * 76)
print("VALIDATION")
print("=" * 76)
print()
print("Original canonical atoms :", original_atoms)
print("Inserted loop heavy atoms:", 49)
print("Merged atoms             :", atoms_total)
print("Expected merged atoms    :", expected_atoms)
print()
print("Completed protein:")
print("  Stage-5 1-105       -> completed 1-105")
print("  new KGVEGTQ          -> completed 106-112")
print("  old Stage-5 106-486 -> completed 113-493")
print()
print("Downstream components:")
print("  first ROH : 487 -> 494")
print("  Ca2+      : 523 -> 530")
print("  waters    : shifted by +7")
print()
print("Canonical coordinates:")
print("  unchanged; only residue IDs/atom serials downstream were rewritten")
print()
print("Output:", OUTPUT)
print()
print("OK")
