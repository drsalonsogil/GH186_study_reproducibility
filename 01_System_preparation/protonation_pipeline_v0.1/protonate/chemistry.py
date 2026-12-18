from __future__ import annotations

from dataclasses import dataclass


CANONICAL = {
    "ASH": "ASP",
    "GLH": "GLU",
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "LYN": "LYS",
    "CYM": "CYS",
    "CYX": "CYS",
}


@dataclass(frozen=True)
class State:
    name: str
    base_residue: str
    formal_charge: int
    amber_supported: bool = True


STATES = {
    "ASP": State("ASP", "ASP", -1),
    "ASH": State("ASH", "ASP", 0),

    "GLU": State("GLU", "GLU", -1),
    "GLH": State("GLH", "GLU", 0),

    "LYS": State("LYS", "LYS", +1),
    "LYN": State("LYN", "LYS", 0),

    "ARG": State("ARG", "ARG", +1),

    # Internal state only until a custom neutral-Arg template exists.
    "ARG0": State(
        "ARG0",
        "ARG",
        0,
        amber_supported=False,
    ),

    "HID": State("HID", "HIS", 0),
    "HIE": State("HIE", "HIS", 0),
    "HIP": State("HIP", "HIS", +1),

    "CYS": State("CYS", "CYS", 0),
    "CYX": State("CYX", "CYS", 0),
    "CYM": State("CYM", "CYS", -1),

    "TYR": State("TYR", "TYR", 0),
}


def canonical_residue(resname: str) -> str:
    return CANONICAL.get(resname, resname)


def possible_states(base: str) -> list[str]:
    return {
        "ASP": ["ASP", "ASH"],
        "GLU": ["GLU", "GLH"],
        "LYS": ["LYS", "LYN"],
        "ARG": ["ARG", "ARG0"],
        "HIS": ["HID", "HIE", "HIP"],
        "CYS": ["CYS", "CYM"],
        "TYR": ["TYR"],
    }.get(base, [])
