#!/usr/bin/env python3
"""
Relaxed scan of the reaction coordinate

    CV = d(531,541) - d(224,531) - d(541,766)

using a LOCAL MACE-MH-0 checkpoint through ASE.

This version generalizes the original two-distance bond-combination scan to a
three-distance combination enforced through ASE FixInternals.

Constraint used at each window:
    +1.0 * d(531,541) - 1.0 * d(224,531) - 1.0 * d(541,766) = CV_target

Typical usage on Windows
------------------------
python scan_cv3_local_mh0_rgd1.py ^
    --input enzyme_mace_input.extxyz ^
    --start -2.50 --stop 0.50 --nsteps 31 ^
    --scan-type relaxed ^
    --carry-forward ^
    --device cpu

Typical usage on Linux/macOS
----------------------------
python scan_cv3_local_mh0_rgd1.py \
    --input enzyme_mace_input.extxyz \
    --start -2.50 --stop 0.50 --nsteps 31 \
    --scan-type relaxed \
    --carry-forward \
    --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from ase.constraints import FixAtoms, FixInternals
from ase.io import read, write
from ase.optimize import FIRE, LBFGS
from mace.calculators import mace_mp

FROZEN_INDICES_0BASED: List[int] = [
    0, 8, 13, 20, 27, 28, 34, 35, 41, 45, 53, 60, 68, 72, 77, 80, 88, 96, 103,
    108, 113, 117, 126, 130, 138, 141, 145, 150, 154, 159, 166, 171, 177, 185,
    188, 190, 200, 982, 1133, 1138, 1140,
]

DEFAULT_MODEL_PATH = r"mace-mh-0.model"


def detect_device(user_device: str) -> str:
    if user_device != "auto":
        return user_device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def maybe_list_heads(model_path: str) -> None:
    exe = shutil.which("mace_select_head")
    if exe is None:
        print("mace_select_head not found in PATH; skipping explicit head listing.")
        return

    try:
        result = subprocess.run(
            [exe, "--list_heads", model_path],
            check=False,
            capture_output=True,
            text=True,
        )
        print("\n=== mace_select_head --list_heads output ===")
        if result.stdout:
            print(result.stdout.strip())
        if result.stderr:
            print(result.stderr.strip())
        print("=== end head listing ===\n")
    except Exception as exc:
        print(f"Could not inspect heads with mace_select_head: {exc}")


def parse_index_text(text: str) -> List[int]:
    text = text.replace(",", " ").replace(";", " ")
    out: List[int] = []
    for token in text.split():
        token = token.strip()
        if not token:
            continue
        out.append(int(token))
    return out


def parse_index_source(source: str | None) -> List[int] | None:
    if source is None:
        return None
    path = Path(source)
    if path.exists():
        values: List[int] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values.extend(parse_index_text(line))
        return values
    return parse_index_text(source)


def get_frozen_indices(atoms, frozen_file: str | None) -> List[int]:
    if "frozen" in atoms.arrays:
        return np.where(np.asarray(atoms.arrays["frozen"]).astype(int) == 1)[0].tolist()
    if "move_flag" in atoms.arrays:
        return np.where(np.asarray(atoms.arrays["move_flag"]).astype(int) == 0)[0].tolist()
    parsed = parse_index_source(frozen_file)
    if parsed is not None:
        return parsed
    return FROZEN_INDICES_0BASED.copy()


def build_calculator(model_path: str, head: str, device: str, default_dtype: str):
    checkpoint = Path(model_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Local model file not found: {checkpoint}")

    maybe_list_heads(str(checkpoint))

    try:
        calc = mace_mp(
            model=str(checkpoint),
            head=head,
            device=device,
            default_dtype=default_dtype,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize local MACE-MH-0 checkpoint '{checkpoint}' "
            f"with head='{head}'."
        ) from exc

    actual_head = getattr(calc, "head", None)
    if actual_head is not None and actual_head != head:
        raise RuntimeError(
            f"Requested head='{head}' but the calculator reports head={actual_head!r}. "
            "Aborting so the job does not run with the wrong model."
        )

    print(f"Loaded local MACE checkpoint: {checkpoint}")
    print(f"Requested head: {head}")
    return calc


def build_terms_from_args(args: argparse.Namespace) -> List[Tuple[int, int, float]]:
    return [
        (args.pair1_a, args.pair1_b, args.coeff1),
        (args.pair2_a, args.pair2_b, args.coeff2),
        (args.pair3_a, args.pair3_b, args.coeff3),
    ]


def distance_value(atoms, i: int, j: int) -> float:
    return float(atoms.get_distance(i, j))


def current_cv(atoms, terms: Sequence[Tuple[int, int, float]]) -> float:
    return float(sum(coeff * distance_value(atoms, i, j) for i, j, coeff in terms))


def current_distances(atoms, terms: Sequence[Tuple[int, int, float]]) -> List[float]:
    return [distance_value(atoms, i, j) for i, j, _ in terms]


def prepare_structure_for_target_cv(
    atoms,
    terms: Sequence[Tuple[int, int, float]],
    target_cv: float,
    prepare_mode: str,
):
    cv_now = current_cv(atoms, terms)
    delta = float(target_cv - cv_now)

    if abs(delta) < 1e-12 or prepare_mode == "none":
        return

    if prepare_mode in {"first", "second", "third"}:
        idx = {"first": 0, "second": 1, "third": 2}[prepare_mode]
        i, j, coeff = terms[idx]
        if abs(coeff) < 1e-12:
            raise ValueError(f"Cannot use prepare_mode='{prepare_mode}' with zero coefficient.")
        new_d = distance_value(atoms, i, j) + delta / coeff
        atoms.set_distance(i, j, new_d, fix=0.5)
        return

    if prepare_mode == "split":
        nonzero = [(i, j, coeff) for i, j, coeff in terms if abs(coeff) > 1e-12]
        if not nonzero:
            return
        share = delta / float(len(nonzero))
        for i, j, coeff in nonzero:
            new_d = distance_value(atoms, i, j) + share / coeff
            atoms.set_distance(i, j, new_d, fix=0.5)
        return

    raise ValueError(f"Unknown prepare_mode: {prepare_mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Relaxed scan of CV = c1*d(pair1) + c2*d(pair2) + c3*d(pair3) with local MACE-MH-0 + ASE"
    )
    parser.add_argument("--input", default="enzyme_mace_input.extxyz", help="Input structure file.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to local mace-mh-0.model.")
    parser.add_argument("--head", default="rgd1_b3lyp", help="Requested head from the local checkpoint.")
    parser.add_argument("--frozen-indices", default=None, help="Optional 0-based frozen indices file or comma-separated list.")

    # Default CV requested by the user:
    # CV = d(531,541) - d(224,531) - d(541,766)
    parser.add_argument("--pair1-a", type=int, default=531, help="First atom of distance 1.")
    parser.add_argument("--pair1-b", type=int, default=541, help="Second atom of distance 1.")
    parser.add_argument("--coeff1", type=float, default=1.0, help="Coefficient for distance 1.")
    parser.add_argument("--pair2-a", type=int, default=224, help="First atom of distance 2.")
    parser.add_argument("--pair2-b", type=int, default=531, help="Second atom of distance 2.")
    parser.add_argument("--coeff2", type=float, default=-1.0, help="Coefficient for distance 2.")
    parser.add_argument("--pair3-a", type=int, default=541, help="First atom of distance 3.")
    parser.add_argument("--pair3-b", type=int, default=766, help="Second atom of distance 3.")
    parser.add_argument("--coeff3", type=float, default=-1.0, help="Coefficient for distance 3.")

    parser.add_argument("--start", type=float, required=True, help="Start CV value in Angstrom.")
    parser.add_argument("--stop", type=float, required=True, help="Stop CV value in Angstrom.")
    parser.add_argument("--nsteps", type=int, required=True, help="Number of scan points.")
    parser.add_argument("--scan-type", choices=["rigid", "relaxed"], default="relaxed", help="Scan mode.")
    parser.add_argument(
        "--prepare-mode",
        choices=["none", "first", "second", "third", "split"],
        default="split",
        help=(
            "How to pre-adjust the geometry before each constrained window: "
            "none = no pre-adjustment, first/second/third = only one distance, "
            "split = distribute mismatch over all non-zero terms."
        ),
    )
    parser.add_argument(
        "--carry-forward",
        action="store_true",
        help="For relaxed scans, start each point from the previous optimized geometry instead of the original structure.",
    )
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"], help="Numerical precision.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Execution device.")
    parser.add_argument("--charge", type=float, default=0.0, help="Total system charge.")
    parser.add_argument("--spin", type=float, default=1.0, help="Spin multiplicity.")
    parser.add_argument("--fire-steps", type=int, default=150, help="Max FIRE steps per relaxed-scan point.")
    parser.add_argument("--fire-fmax", type=float, default=0.08, help="FIRE convergence threshold (eV/Ang).")
    parser.add_argument("--max-steps", type=int, default=800, help="Max LBFGS steps per relaxed-scan point.")
    parser.add_argument("--fmax", type=float, default=0.02, help="LBFGS convergence threshold (eV/Ang).")
    parser.add_argument(
        "--constraint-epsilon",
        type=float,
        default=1e-7,
        help="ASE FixInternals epsilon for satisfying the bond-combo constraint.",
    )
    parser.add_argument("--basename", default="enzyme_local_mh0_rgd1_cv3scan", help="Prefix for all outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = detect_device(args.device)

    original = read(args.input)
    original.pbc = False
    original.info["charge"] = float(args.charge)
    original.info["spin"] = float(args.spin)

    n = len(original)
    terms = build_terms_from_args(args)
    all_indices = [idx for pair in terms for idx in pair[:2]]
    if any(i < 0 or i >= n for i in all_indices):
        raise IndexError("One or more atom indices are outside the atom index range.")

    frozen_indices = get_frozen_indices(original, args.frozen_indices)

    calc = build_calculator(
        model_path=args.model_path,
        head=args.head,
        device=device,
        default_dtype=args.dtype,
    )

    targets = np.linspace(args.start, args.stop, args.nsteps)
    base = Path(args.basename)
    csv_path = base.with_name(base.name + "_energies.csv")
    traj_path = base.with_name(base.name + "_scan.extxyz")
    summary_path = base.with_name(base.name + "_summary.json")

    if traj_path.exists():
        traj_path.unlink()

    rows = []
    seed_atoms = original.copy()

    cv0 = current_cv(original, terms)

    def term_text(i: int, j: int, coeff: float) -> str:
        sign = "+" if coeff >= 0 else "-"
        return f" {sign} {abs(coeff):.3f}*d({i},{j})"

    cv_definition = "".join(term_text(i, j, coeff) for i, j, coeff in terms).strip()
    if cv_definition.startswith("+ "):
        cv_definition = cv_definition[2:]

    print(f"Loaded {len(original)} atoms from {args.input}")
    print(f"Frozen atoms: {len(frozen_indices)}")
    print(f"Scan type: {args.scan_type}")
    print(f"CV = {cv_definition}")
    print(f"Initial CV: {cv0:.6f} A")
    print(f"Target CV values: {args.start:.4f} -> {args.stop:.4f} A in {args.nsteps} points")
    print(f"Device: {device}")
    print(f"Dtype: {args.dtype}")
    print(f"Charge: {original.info['charge']}")
    print(f"Spin multiplicity: {original.info['spin']}")
    print(f"Prepare mode: {args.prepare_mode}")

    for istep, target in enumerate(targets):
        atoms = seed_atoms.copy()
        atoms.pbc = False
        atoms.info["charge"] = float(args.charge)
        atoms.info["spin"] = float(args.spin)
        atoms.calc = calc

        prepare_structure_for_target_cv(
            atoms=atoms,
            terms=terms,
            target_cv=float(target),
            prepare_mode=args.prepare_mode,
        )

        constraints = []
        if frozen_indices:
            constraints.append(FixAtoms(indices=frozen_indices))
        if args.scan_type == "relaxed":
            constraints.append(
                FixInternals(
                    bondcombos=[
                        [float(target), [[i, j, float(coeff)] for i, j, coeff in terms]]
                    ],
                    epsilon=args.constraint_epsilon,
                )
            )
        atoms.set_constraint(constraints if constraints else None)

        if args.scan_type == "relaxed":
            fire = FIRE(
                atoms,
                logfile=str(base.with_name(f"{base.name}_step{istep:03d}_fire.log")),
                trajectory=None,
            )
            fire.run(fmax=args.fire_fmax, steps=args.fire_steps)

            opt = LBFGS(
                atoms,
                logfile=str(base.with_name(f"{base.name}_step{istep:03d}_lbfgs.log")),
                trajectory=None,
            )
            opt.run(fmax=args.fmax, steps=args.max_steps)

        energy = float(atoms.get_potential_energy())
        distances = current_distances(atoms, terms)
        cv_actual = sum(coeff * d for d, (_, _, coeff) in zip(distances, terms))

        atoms.info["scan_step"] = int(istep)
        atoms.info["target_cv_A"] = float(target)
        atoms.info["actual_cv_A"] = float(cv_actual)
        atoms.info["energy_eV"] = energy
        atoms.info["scan_type"] = args.scan_type
        atoms.info["model_path"] = str(Path(args.model_path))
        atoms.info["head"] = args.head
        for k, (dval, (i, j, coeff)) in enumerate(zip(distances, terms), start=1):
            atoms.info[f"d{k}_A"] = float(dval)
            atoms.info[f"pair{k}"] = f"{i},{j}"
            atoms.info[f"coeff{k}"] = float(coeff)

        write(traj_path, atoms, format="extxyz", append=True)

        row = {
            "step": istep,
            "target_cv_A": float(target),
            "actual_cv_A": float(cv_actual),
            "energy_eV": energy,
        }
        for k, dval in enumerate(distances, start=1):
            row[f"d{k}_A"] = float(dval)
        rows.append(row)

        dist_text = " | ".join(
            f"d{k}({i},{j}) = {dval:8.4f} A"
            for k, (dval, (i, j, _)) in enumerate(zip(distances, terms), start=1)
        )
        print(
            f"step {istep:03d} | target CV = {target:8.4f} A | actual CV = {cv_actual:8.4f} A | "
            f"{dist_text} | energy = {energy:14.6f} eV"
        )

        if args.scan_type == "relaxed" and args.carry_forward:
            seed_atoms = atoms.copy()

    fieldnames = ["step", "target_cv_A", "actual_cv_A", "d1_A", "d2_A", "d3_A", "energy_eV"]
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "input": args.input,
        "n_atoms": len(original),
        "n_frozen": len(frozen_indices),
        "scan_type": args.scan_type,
        "cv_definition": cv_definition,
        "terms": [
            {"pair": [i, j], "coefficient": coeff}
            for i, j, coeff in terms
        ],
        "initial_cv_A": cv0,
        "start_cv_A": args.start,
        "stop_cv_A": args.stop,
        "nsteps": args.nsteps,
        "prepare_mode": args.prepare_mode,
        "carry_forward": bool(args.carry_forward),
        "model_path": args.model_path,
        "head_requested": args.head,
        "device": device,
        "dtype": args.dtype,
        "charge": args.charge,
        "spin": args.spin,
        "fire_fmax_eV_per_A": args.fire_fmax,
        "fire_steps_per_point": args.fire_steps,
        "lbfgs_fmax_eV_per_A": args.fmax,
        "lbfgs_max_steps_per_point": args.max_steps,
        "constraint_epsilon": args.constraint_epsilon,
        "energies_csv": str(csv_path),
        "scan_traj_extxyz": str(traj_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nFinished CV scan.")
    print(f"CSV energies:  {csv_path}")
    print(f"Scan extxyz:   {traj_path}")
    print(f"Summary JSON:  {summary_path}")


if __name__ == "__main__":
    main()
