from __future__ import annotations

from pathlib import Path
import os
import shutil
import subprocess


PROTEIN_LEAPRC = {
    "ff19SB": "leaprc.protein.ff19SB",
}

CARBOHYDRATE_LEAPRC = {
    "GLYCAM06j-1": "leaprc.GLYCAM_06j-1",
    "GLYCAM_06j-1": "leaprc.GLYCAM_06j-1",
}

WATER_LEAPRC = {
    "tip3p": "leaprc.water.tip3p",
    "TIP3P": "leaprc.water.tip3p",
}


def resolve_tleap() -> Path:
    amberhome = os.environ.get("AMBERHOME")

    candidates = []

    if amberhome:
        candidates.append(Path(amberhome) / "bin" / "tleap")

    which = shutil.which("tleap")
    if which:
        candidates.append(Path(which))

    for candidate in candidates:
        if candidate.exists() and os.access(candidate, os.X_OK):
            return candidate.resolve()

    raise RuntimeError(
        "Could not find tleap. Source the Amber environment before "
        "running this stage."
    )


def leaprc_for_forcefields(forcefield: dict) -> tuple[str, ...]:
    protein = forcefield.get("protein")
    carbohydrate = forcefield.get("carbohydrate")
    water = forcefield.get("water")

    if protein not in PROTEIN_LEAPRC:
        raise ValueError(
            f"Unsupported protein force field '{protein}'. "
            f"Known: {sorted(PROTEIN_LEAPRC)}"
        )

    if carbohydrate not in CARBOHYDRATE_LEAPRC:
        raise ValueError(
            f"Unsupported carbohydrate force field '{carbohydrate}'. "
            f"Known: {sorted(CARBOHYDRATE_LEAPRC)}"
        )

    leaprcs = [
        PROTEIN_LEAPRC[protein],
        CARBOHYDRATE_LEAPRC[carbohydrate],
    ]

    if water is not None:
        if water not in WATER_LEAPRC:
            raise ValueError(
                f"Unsupported water force field '{water}'. "
                f"Known: {sorted(WATER_LEAPRC)}"
            )
        leaprcs.append(WATER_LEAPRC[water])

    return tuple(leaprcs)


def validate_leaprc_files(*leaprc_names: str) -> None:
    amberhome = os.environ.get("AMBERHOME")

    if not amberhome:
        raise RuntimeError(
            "AMBERHOME is not defined. Source the Amber environment."
        )

    cmd_dir = Path(amberhome) / "dat" / "leap" / "cmd"

    missing = []

    for name in leaprc_names:
        if not (cmd_dir / name).exists():
            missing.append(str(cmd_dir / name))

    if missing:
        raise RuntimeError(
            "Missing LEaP command file(s):\n  "
            + "\n  ".join(missing)
        )


def run_tleap(
    leap_input: Path,
    log_path: Path,
) -> str:

    tleap = resolve_tleap()

    proc = subprocess.run(
        [str(tleap), "-f", str(leap_input)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(proc.stdout, encoding="utf-8")

    upper = proc.stdout.upper()

    if proc.returncode != 0:
        raise RuntimeError(
            f"tleap exited with code {proc.returncode}. "
            f"See {log_path}"
        )

    if "FATAL:" in upper or "FATAL ERROR" in upper:
        raise RuntimeError(
            f"tleap reported a fatal error. See {log_path}"
        )

    return proc.stdout
