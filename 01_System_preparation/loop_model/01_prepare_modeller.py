from pathlib import Path

PDB = Path("input/PeOpgD_stage5_final.pdb")
FASTA = Path("input/ASM51527.1.fasta")

OUTPDB = Path("loop_model/PeOpgD_modeller_template.pdb")
OUTALI = Path("loop_model/PeOpgD_loop.ali")


# -------------------------------------------------------------------------
# Residue-name normalization ONLY for the temporary MODELLER template.
#
# The canonical Amber structure is NOT modified:
#   HID/HIE/HIP -> HIS
#   ASH         -> ASP
#
# In particular, catalytic ASH392 remains protonated in the real Stage-5 PDB.
# -------------------------------------------------------------------------

rename = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "ASH": "ASP",
}


aa3to1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}


# -------------------------------------------------------------------------
# Read authoritative PeOpgD sequence
# -------------------------------------------------------------------------

flines = FASTA.read_text().splitlines()

fullseq = "".join(
    line.strip()
    for line in flines
    if line.strip() and not line.startswith(">")
)

assert len(fullseq) == 539, (
    f"Expected sequence length 539, found {len(fullseq)}"
)

assert fullseq[151:158] == "KGVEGTQ", (
    f"Expected residues 152-158 = KGVEGTQ, "
    f"found {fullseq[151:158]}"
)

# Catalytic residue 392 is naturally ASP in ASM51527.1.
assert fullseq[391] == "D", (
    f"Expected ASP at sequence position 392, "
    f"found {fullseq[391]}"
)

canonical = fullseq


# -------------------------------------------------------------------------
# Extract protein only from the canonical Stage-5 Amber PDB.
#
# Stage-5 LEaP residue numbering:
#
#   1-105    -> original PeOpgD residues 47-151
#   106-486  -> original PeOpgD residues 159-539
#
# Therefore original residues 152-158 are the seven unresolved residues.
# -------------------------------------------------------------------------

out = []

seen = []
seen_set = set()

for line in PDB.read_text().splitlines():

    if not line.startswith(("ATOM  ", "HETATM")):
        continue

    try:
        curres = int(line[22:26])
    except ValueError:
        continue

    # Protein occupies residues 1..486 in the canonical Stage-5 PDB.
    # Everything after that is carbohydrate/Ca/water.
    if not (1 <= curres <= 486):
        continue

    resname = line[17:20].strip()
    resname_std = rename.get(resname, resname)

    if resname_std not in aa3to1:
        raise RuntimeError(
            f"Unknown protein residue '{resname}' "
            f"(normalized as '{resname_std}') "
            f"at Stage-5 residue {curres}"
        )

    # Restore original PeOpgD residue numbering.
    if curres <= 105:
        # Stage-5 1 -> original 47
        # Stage-5 105 -> original 151
        origres = curres + 46
    else:
        # Stage-5 106 -> original 159
        # Stage-5 486 -> original 539
        origres = curres + 53

    # Record each protein residue once for sequence validation.
    if curres not in seen_set:
        seen_set.add(curres)
        seen.append(
            (curres, origres, resname, resname_std)
        )

    # ---------------------------------------------------------------------
    # MODELLER gets a heavy-atom-only protein template.
    #
    # Existing optimized hydrogens are NOT being discarded from the
    # canonical system; they are merely omitted from this temporary file.
    # ---------------------------------------------------------------------

    atomname = line[12:16].strip()

    if len(line) >= 78:
        element = line[76:78].strip().upper()
    else:
        element = ""

    is_hydrogen = (
        element == "H"
        or atomname.upper().startswith("H")
    )

    if is_hydrogen:
        continue

    # Rewrite:
    #   residue name -> MODELLER-compatible standard name
    #   chain        -> A
    #   residue ID   -> original PeOpgD numbering
    #
    # Coordinates and all other atom information are retained.
    newline = (
        line[:17]
        + f"{resname_std:>3s}"
        + line[20:21]
        + "A"
        + f"{origres:4d}"
        + line[26:]
    )

    out.append(newline)


# -------------------------------------------------------------------------
# Validate residue count and numbering
# -------------------------------------------------------------------------

assert len(seen) == 486, (
    f"Expected 486 resolved protein residues, found {len(seen)}"
)

expected_numbers = (
    list(range(47, 152))
    + list(range(159, 540))
)

observed_numbers = [
    origres
    for _, origres, _, _ in seen
]

assert observed_numbers == expected_numbers, (
    "Unexpected residue numbering after Stage-5 -> original-ID remapping"
)


# -------------------------------------------------------------------------
# Verify EVERY resolved residue against ASM51527.1
# -------------------------------------------------------------------------

mismatches = []

for curres, origres, original_name, resname_std in seen:

    observed = aa3to1[resname_std]
    expected = canonical[origres - 1]

    if observed != expected:
        mismatches.append(
            {
                "stage5_resid": curres,
                "original_resid": origres,
                "pdb_resname": original_name,
                "modeller_resname": resname_std,
                "observed": observed,
                "expected": expected,
            }
        )


if mismatches:

    print()
    print("=" * 72)
    print("SEQUENCE MISMATCHES")
    print("=" * 72)

    for x in mismatches:
        print(
            f"Stage5 {x['stage5_resid']:4d}  "
            f"original {x['original_resid']:4d}  "
            f"PDB={x['pdb_resname']:>3s}  "
            f"MODELLER={x['modeller_resname']:>3s}  "
            f"observed={x['observed']}  "
            f"expected={x['expected']}"
        )

    raise RuntimeError(
        f"Found {len(mismatches)} sequence mismatch(es). "
        "Template generation aborted."
    )


# -------------------------------------------------------------------------
# Write temporary MODELLER template
# -------------------------------------------------------------------------

OUTPDB.parent.mkdir(parents=True, exist_ok=True)

OUTPDB.write_text(
    "\n".join(out)
    + "\nTER\nEND\n"
)


# -------------------------------------------------------------------------
# Prepare MODELLER alignment.
#
# The modelled region spans original residues 47-539.
#
# Target:
#     complete sequence 47..539
#
# Template:
#     same sequence but residues 152..158 replaced by -------
# -------------------------------------------------------------------------

target = canonical[46:539]

templ = list(target)

for absolute_resid in range(152, 159):

    # target starts at original residue 47,
    # therefore array index = residue_number - 47
    templ[absolute_resid - 47] = "-"

templ = "".join(templ)


# Sanity checks
assert len(target) == 493, len(target)
assert len(templ) == 493, len(templ)

# Within sequence 47..539:
# original 152 corresponds to index 105.
assert target[105:112] == "KGVEGTQ", target[105:112]
assert templ[105:112] == "-------", templ[105:112]


def wrap_sequence(sequence, width=75):
    return "\n".join(
        sequence[i:i + width]
        for i in range(0, len(sequence), width)
    )


ali = f""">P1;PeOpgD_modeller_template
structureX:PeOpgD_modeller_template:47:A:539:A::::
{wrap_sequence(templ)}*
>P1;PeOpgD_complete
sequence:PeOpgD_complete:47:A:539:A::::
{wrap_sequence(target)}*
"""


OUTALI.write_text(ali)


# -------------------------------------------------------------------------
# Final report
# -------------------------------------------------------------------------

print()
print("=" * 72)
print("PeOpgD MODELLER TEMPLATE PREPARATION")
print("=" * 72)

print(f"Canonical Stage-5 protein residues : {len(seen)}")
print(f"MODELLER target residues          : {len(target)}")
print("Template range                    : A47-A539")
print("Resolved ranges                   : A47-A151, A159-A539")
print("Missing segment                   : A152-A158 = KGVEGTQ")
print("Catalytic residue                 : A392 = ASP in MODELLER template")
print("Canonical Amber residue           : A392 = ASH, unchanged")
print("Sequence mismatches               : 0")
print()
print(f"Template PDB                      : {OUTPDB}")
print(f"Alignment                         : {OUTALI}")
print()
print("OK")
