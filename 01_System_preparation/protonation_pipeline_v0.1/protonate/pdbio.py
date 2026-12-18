from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math


@dataclass(frozen=True, order=True)
class ResidueID:
    chain: str
    resseq: int
    icode: str
    resname: str
    instance: int = 1

    def label(self) -> str:
        chain = self.chain if self.chain else "_"
        suffix = self.icode if self.icode else ""
        occurrence = f"#{self.instance}" if self.instance > 1 else ""
        return f"{chain}:{self.resname}{self.resseq}{suffix}{occurrence}"


@dataclass
class Atom:
    record: str
    serial: int
    name: str
    altloc: str
    residue: ResidueID
    x: float
    y: float
    z: float
    occupancy: float | None
    bfactor: float | None
    element: str
    raw_line: str

    @property
    def xyz(self):
        return (self.x, self.y, self.z)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _float_or_none(text: str):
    try:
        return float(text.strip())
    except ValueError:
        return None


def infer_element(atom_name: str) -> str:
    name = atom_name.strip()
    while name and name[0].isdigit():
        name = name[1:]
    if not name:
        return ""
    return name[0].upper()


def parse_pdb(path: Path) -> list[Atom]:
    atoms: list[Atom] = []

    occurrence_count = defaultdict(int)
    previous_base_key = None
    current_residue = None

    with path.open() as fh:
        for lineno, line in enumerate(fh, 1):

            record = line[:6].strip()

            if record not in {"ATOM", "HETATM"}:
                # TER breaks residue continuity. This matters if a later
                # residue reuses the same PDB residue number.
                if record == "TER":
                    previous_base_key = None
                    current_residue = None
                continue

            try:
                serial = int(line[6:11])
                name = line[12:16].strip()
                altloc = line[16:17].strip()
                resname = line[17:20].strip()
                chain = line[21:22].strip()
                resseq = int(line[22:26])
                icode = line[26:27].strip()

                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])

            except Exception as exc:
                raise ValueError(
                    f"Cannot parse PDB line {lineno}:\n{line.rstrip()}"
                ) from exc

            element = (
                line[76:78].strip().upper()
                if len(line) >= 78
                else ""
            )
            if not element:
                element = infer_element(name)

            base_key = (chain, resseq, icode, resname)

            if base_key != previous_base_key:
                occurrence_count[base_key] += 1
                current_residue = ResidueID(
                    chain=chain,
                    resseq=resseq,
                    icode=icode,
                    resname=resname,
                    instance=occurrence_count[base_key],
                )
                previous_base_key = base_key

            atoms.append(
                Atom(
                    record=record,
                    serial=serial,
                    name=name,
                    altloc=altloc,
                    residue=current_residue,
                    x=x,
                    y=y,
                    z=z,
                    occupancy=_float_or_none(line[54:60]),
                    bfactor=_float_or_none(line[60:66]),
                    element=element,
                    raw_line=line.rstrip("\n"),
                )
            )

    return atoms


def group_residues(atoms: list[Atom]) -> dict[ResidueID, list[Atom]]:
    groups = defaultdict(list)
    for atom in atoms:
        groups[atom.residue].append(atom)
    return dict(groups)


def is_hydrogen(atom: Atom) -> bool:
    if atom.element.upper() in {"H", "D"}:
        return True
    name = atom.name.strip()
    while name and name[0].isdigit():
        name = name[1:]
    return name.startswith("H")


def distance(a: Atom, b: Atom) -> float:
    return math.sqrt(
        (a.x - b.x) ** 2
        + (a.y - b.y) ** 2
        + (a.z - b.z) ** 2
    )


def resolve_residue(
    residues: dict[ResidueID, list[Atom]],
    spec: dict,
) -> ResidueID:

    chain = spec.get("chain", "")
    resseq = int(spec["resseq"])
    icode = spec.get("icode", "")
    requested_name = spec.get("resname")
    requested_instance = spec.get("instance")

    matches = [
        residue
        for residue in residues
        if residue.chain == chain
        and residue.resseq == resseq
        and residue.icode == icode
    ]

    if requested_name is not None:
        matches = [
            residue for residue in matches
            if residue.resname == requested_name
        ]

    if requested_instance is not None:
        matches = [
            residue for residue in matches
            if residue.instance == int(requested_instance)
        ]

    if len(matches) != 1:
        raise ValueError(
            "Cannot uniquely resolve residue specification "
            f"{spec}. Matches: {[r.label() for r in matches]}"
        )

    return matches[0]


def find_atom(
    residue_atoms: list[Atom],
    atom_name: str,
) -> Atom:

    matches = [
        atom for atom in residue_atoms
        if atom.name == atom_name
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected one atom {atom_name}; found {len(matches)}."
        )

    return matches[0]


def find_atom_by_serial(
    atoms: list[Atom],
    serial: int,
) -> Atom:

    matches = [
        atom for atom in atoms
        if atom.serial == serial
    ]

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one atom with serial {serial}; "
            f"found {len(matches)}."
        )

    return matches[0]
