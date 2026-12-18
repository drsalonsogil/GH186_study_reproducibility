#!/usr/bin/env python3
"""
Greedy minimum-energy-path search with a local 3-CV relaxed scan.

At each MEP macro-step, the code starts from the currently selected structure
and builds 9 candidate constrained optimizations:

    d1_target = d1_reference + delta
    d2_target = d2_reference - x,   x in {0, delta/2, delta}
    d3_target = d3_reference - y,   y in {0, delta/2, delta}

Each candidate is relaxed with the same MACE/FIRE/LBFGS settings as the original
scan script, using ASE FixInternals to enforce the three individual distances.
The lowest-energy candidate is selected as the next MEP point and carried
forward to the next macro-step.

Default distances, matching the original script:
    d1 = d(531,541)
    d2 = d(224,531)
    d3 = d(541,766)

Typical Linux/macOS usage
-------------------------
python mep_3cv_greedy_scan_local_mh0_rgd1.py \
    --input enzyme_local_mh0_rgd1_cv3scan_step043.extxyz \
    --nsteps 20 \
    --delta 0.025 \
    --model-path mace-mh-0.model \
    --head rgd1_b3lyp \
    --device cpu

Typical Windows usage
---------------------
python mep_3cv_greedy_scan_local_mh0_rgd1.py ^
    --input enzyme_local_mh0_rgd1_cv3scan_step043.extxyz ^
    --nsteps 20 ^
    --delta 0.025 ^
    --model-path mace-mh-0.model ^
    --head rgd1_b3lyp ^
    --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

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

DistanceTerm = Tuple[int, int]


@dataclass
class CandidateResult:
    mep_step: int
    candidate_index: int
    x_decrement_A: float
    y_decrement_A: float
    target_d1_A: float
    target_d2_A: float
    target_d3_A: float
    actual_d1_A: float | None
    actual_d2_A: float | None
    actual_d3_A: float | None
    energy_eV: float | None
    status: str
    candidate_dir: str
    candidate_extxyz: str | None
    error: str | None = None

    def as_row(self, selected: bool = False) -> Dict[str, object]:
        return {
            "mep_step": self.mep_step,
            "candidate_index": self.candidate_index,
            "selected": int(selected),
            "x_decrement_A": self.x_decrement_A,
            "y_decrement_A": self.y_decrement_A,
            "target_d1_A": self.target_d1_A,
            "target_d2_A": self.target_d2_A,
            "target_d3_A": self.target_d3_A,
            "actual_d1_A": self.actual_d1_A,
            "actual_d2_A": self.actual_d2_A,
            "actual_d3_A": self.actual_d3_A,
            "energy_eV": self.energy_eV,
            "status": self.status,
            "candidate_dir": self.candidate_dir,
            "candidate_extxyz": self.candidate_extxyz,
            "error": self.error,
        }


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
        if token:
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


def distance_value(atoms, pair: DistanceTerm) -> float:
    i, j = pair
    return float(atoms.get_distance(i, j))


def current_distances(atoms, pairs: Sequence[DistanceTerm]) -> List[float]:
    return [distance_value(atoms, pair) for pair in pairs]


def build_pairs_from_args(args: argparse.Namespace) -> List[DistanceTerm]:
    return [
        (args.pair1_a, args.pair1_b),
        (args.pair2_a, args.pair2_b),
        (args.pair3_a, args.pair3_b),
    ]


def format_distance_value(value: float) -> str:
    """Return a filesystem-safe distance label in Angstrom."""
    return f"{value:.5f}A".replace("-", "m").replace(".", "p")


def prepare_structure_for_target_distances(
    atoms,
    pairs: Sequence[DistanceTerm],
    targets: Sequence[float],
    cycles: int,
) -> None:
    """
    Geometrically pre-adjust distances before applying FixInternals.

    Because the three distances share atoms, changing one distance can slightly
    perturb another. A small number of cycles improves the initial guess.
    """
    if cycles <= 0:
        return
    for _ in range(cycles):
        for (i, j), target in zip(pairs, targets):
            if target <= 0.0:
                raise ValueError(f"Non-positive target distance requested: {target:.8f} A")
            atoms.set_distance(i, j, float(target), fix=0.5)


def make_constraints(
    frozen_indices: Sequence[int],
    pairs: Sequence[DistanceTerm],
    targets: Sequence[float],
    epsilon: float,
):
    constraints = []
    if frozen_indices:
        constraints.append(FixAtoms(indices=list(frozen_indices)))
    constraints.append(
        FixInternals(
            bonds=[
                [float(target), [int(i), int(j)]]
                for (i, j), target in zip(pairs, targets)
            ],
            epsilon=float(epsilon),
        )
    )
    return constraints


def parse_float_list(text: str | None) -> List[float] | None:
    if text is None:
        return None
    values: List[float] = []
    for token in text.replace(",", " ").replace(";", " ").split():
        if token.strip():
            values.append(float(token))
    if not values:
        raise ValueError("Expected at least one float value.")
    return values


def candidate_grid(delta: float, x_values: str | None, y_values: str | None) -> List[Tuple[float, float]]:
    xs = parse_float_list(x_values)
    ys = parse_float_list(y_values)
    if xs is None:
        xs = [0.0, 0.5 * delta, delta]
    if ys is None:
        ys = [0.0, 0.5 * delta, delta]
    return [(float(x), float(y)) for x in xs for y in ys]


def optimize_candidate(
    seed_atoms,
    calc,
    frozen_indices: Sequence[int],
    pairs: Sequence[DistanceTerm],
    targets: Sequence[float],
    mep_step: int,
    candidate_index: int,
    x_decrement: float,
    y_decrement: float,
    candidate_dir: Path,
    args: argparse.Namespace,
):
    candidate_dir.mkdir(parents=True, exist_ok=True)
    atoms = seed_atoms.copy()
    atoms.pbc = False
    atoms.info["charge"] = float(args.charge)
    atoms.info["spin"] = float(args.spin)
    atoms.calc = calc

    prepare_structure_for_target_distances(
        atoms=atoms,
        pairs=pairs,
        targets=targets,
        cycles=args.prepare_cycles,
    )

    atoms.set_constraint(
        make_constraints(
            frozen_indices=frozen_indices,
            pairs=pairs,
            targets=targets,
            epsilon=args.constraint_epsilon,
        )
    )

    fire = FIRE(
        atoms,
        logfile=str(candidate_dir / "fire.log"),
        trajectory=None,
    )
    fire.run(fmax=args.fire_fmax, steps=args.fire_steps)

    opt = LBFGS(
        atoms,
        logfile=str(candidate_dir / "lbfgs.log"),
        trajectory=None,
    )
    opt.run(fmax=args.fmax, steps=args.max_steps)

    energy = float(atoms.get_potential_energy())
    actual = current_distances(atoms, pairs)

    atoms.info["mep_step"] = int(mep_step)
    atoms.info["candidate_index"] = int(candidate_index)
    atoms.info["x_decrement_A"] = float(x_decrement)
    atoms.info["y_decrement_A"] = float(y_decrement)
    atoms.info["target_d1_A"] = float(targets[0])
    atoms.info["target_d2_A"] = float(targets[1])
    atoms.info["target_d3_A"] = float(targets[2])
    atoms.info["actual_d1_A"] = float(actual[0])
    atoms.info["actual_d2_A"] = float(actual[1])
    atoms.info["actual_d3_A"] = float(actual[2])
    atoms.info["energy_eV"] = float(energy)
    atoms.info["model_path"] = str(Path(args.model_path))
    atoms.info["head"] = args.head
    atoms.info["scan_type"] = "relaxed_3cv_greedy_mep"
    for k, (i, j) in enumerate(pairs, start=1):
        atoms.info[f"pair{k}"] = f"{i},{j}"

    extxyz_path = candidate_dir / "optimized.extxyz"
    write(extxyz_path, atoms, format="extxyz")

    result = CandidateResult(
        mep_step=mep_step,
        candidate_index=candidate_index,
        x_decrement_A=float(x_decrement),
        y_decrement_A=float(y_decrement),
        target_d1_A=float(targets[0]),
        target_d2_A=float(targets[1]),
        target_d3_A=float(targets[2]),
        actual_d1_A=float(actual[0]),
        actual_d2_A=float(actual[1]),
        actual_d3_A=float(actual[2]),
        energy_eV=energy,
        status="ok",
        candidate_dir=str(candidate_dir),
        candidate_extxyz=str(extxyz_path),
    )
    return atoms, result


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Greedy relaxed 3-CV MEP search: at each step increase d1 by delta, "
            "scan d2-x and d3-y over a 3x3 grid, then carry forward the lowest-energy candidate."
        )
    )
    parser.add_argument("--input", default="enzyme_mace_input.extxyz", help="Input structure file.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to local mace-mh-0.model.")
    parser.add_argument("--head", default="rgd1_b3lyp", help="Requested head from the local checkpoint.")
    parser.add_argument("--frozen-indices", default=None, help="Optional 0-based frozen indices file or comma-separated list.")

    # Same atom pairs as the original CV3 script. These are ASE/Python indices,
    # so they are 0-based, matching the original code.
    parser.add_argument("--pair1-a", type=int, default=531, help="First atom of d1.")
    parser.add_argument("--pair1-b", type=int, default=541, help="Second atom of d1.")
    parser.add_argument("--pair2-a", type=int, default=224, help="First atom of d2.")
    parser.add_argument("--pair2-b", type=int, default=531, help="Second atom of d2.")
    parser.add_argument("--pair3-a", type=int, default=541, help="First atom of d3.")
    parser.add_argument("--pair3-b", type=int, default=766, help="Second atom of d3.")

    parser.add_argument("--nsteps", type=int, required=True, help="Number of greedy MEP macro-steps to run.")
    parser.add_argument("--delta", type=float, default=0.025, help="Distance increment/decrement in Angstrom.")
    parser.add_argument(
        "--d1-mode",
        choices=["current", "grid"],
        default="current",
        help=(
            "How to define the next d1 target. current: d1_target = d1 of current selected "
            "structure + delta. grid: d1_target = initial d1 + step*delta."
        ),
    )
    parser.add_argument(
        "--x-values",
        default=None,
        help="Optional custom x decrements for d2, e.g. '0 0.0125 0.025'. Default: 0, delta/2, delta.",
    )
    parser.add_argument(
        "--y-values",
        default=None,
        help="Optional custom y decrements for d3, e.g. '0 0.0125 0.025'. Default: 0, delta/2, delta.",
    )

    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"], help="Numerical precision.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Execution device.")
    parser.add_argument("--charge", type=float, default=0.0, help="Total system charge.")
    parser.add_argument("--spin", type=float, default=1.0, help="Spin multiplicity.")
    parser.add_argument("--fire-steps", type=int, default=150, help="Max FIRE steps per candidate.")
    parser.add_argument("--fire-fmax", type=float, default=0.08, help="FIRE convergence threshold (eV/Ang).")
    parser.add_argument("--max-steps", type=int, default=800, help="Max LBFGS steps per candidate.")
    parser.add_argument("--fmax", type=float, default=0.02, help="LBFGS convergence threshold (eV/Ang).")
    parser.add_argument(
        "--constraint-epsilon",
        type=float,
        default=1e-7,
        help="ASE FixInternals epsilon for satisfying distance constraints.",
    )
    parser.add_argument(
        "--prepare-cycles",
        type=int,
        default=5,
        help="Number of geometric pre-adjustment cycles before constrained optimization.",
    )
    parser.add_argument(
        "--basename",
        default="enzyme_local_mh0_rgd1_3cv_mep",
        help="Prefix/root folder for all outputs.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="If a candidate fails, record it and continue with the remaining candidates.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.nsteps < 1:
        raise ValueError("--nsteps must be >= 1")
    if args.delta <= 0.0:
        raise ValueError("--delta must be positive")

    device = detect_device(args.device)
    pairs = build_pairs_from_args(args)

    original = read(args.input)
    original.pbc = False
    original.info["charge"] = float(args.charge)
    original.info["spin"] = float(args.spin)

    n_atoms = len(original)
    all_indices = [idx for pair in pairs for idx in pair]
    if any(i < 0 or i >= n_atoms for i in all_indices):
        raise IndexError(
            "One or more atom indices are outside the atom index range. "
            "This script uses ASE/Python 0-based indices, matching the original code."
        )

    frozen_indices = get_frozen_indices(original, args.frozen_indices)
    calc = build_calculator(
        model_path=args.model_path,
        head=args.head,
        device=device,
        default_dtype=args.dtype,
    )

    base = Path(args.basename)
    base.mkdir(parents=True, exist_ok=True)

    selected_traj_path = base / f"{base.name}_selected_path.extxyz"
    all_candidates_traj_path = base / f"{base.name}_all_candidates.extxyz"
    global_csv_path = base / f"{base.name}_all_candidates.csv"
    selected_csv_path = base / f"{base.name}_selected_path.csv"
    summary_path = base / f"{base.name}_summary.json"

    for path in (selected_traj_path, all_candidates_traj_path):
        if path.exists():
            path.unlink()

    grid = candidate_grid(args.delta, args.x_values, args.y_values)
    if len(grid) != 9:
        print(f"Custom candidate grid has {len(grid)} candidates, not 9.")

    initial_distances = current_distances(original, pairs)
    seed_atoms = original.copy()

    print(f"Loaded {n_atoms} atoms from {args.input}")
    print(f"Frozen atoms: {len(frozen_indices)}")
    print("Distances:")
    print(f"  d1 = d({pairs[0][0]},{pairs[0][1]})")
    print(f"  d2 = d({pairs[1][0]},{pairs[1][1]})")
    print(f"  d3 = d({pairs[2][0]},{pairs[2][1]})")
    print(f"Initial distances: d1={initial_distances[0]:.6f} A, d2={initial_distances[1]:.6f} A, d3={initial_distances[2]:.6f} A")
    print(f"Delta: {args.delta:.6f} A")
    print(f"MEP macro-steps: {args.nsteps}")
    print(f"Candidate decrements: {grid}")
    print(f"d1 mode: {args.d1_mode}")
    print(f"Device: {device}")
    print(f"Dtype: {args.dtype}")
    print(f"Charge: {original.info['charge']}")
    print(f"Spin multiplicity: {original.info['spin']}")
    print(f"Output folder: {base}")

    all_rows: List[Dict[str, object]] = []
    selected_rows: List[Dict[str, object]] = []

    for mep_step in range(1, args.nsteps + 1):
        reference_distances = current_distances(seed_atoms, pairs)
        if args.d1_mode == "grid":
            target_d1 = initial_distances[0] + float(mep_step) * args.delta
        else:
            target_d1 = reference_distances[0] + args.delta

        d1_label = format_distance_value(target_d1)
        step_dir = base / f"step{mep_step:03d}_d1_{d1_label}"
        step_dir.mkdir(parents=True, exist_ok=True)

        print("\n" + "=" * 90)
        print(f"MEP step {mep_step:03d}")
        print(f"Reference distances: d1={reference_distances[0]:.6f} A, d2={reference_distances[1]:.6f} A, d3={reference_distances[2]:.6f} A")
        print(f"Target d1: {target_d1:.6f} A")
        print(f"Step folder: {step_dir}")

        candidate_results: List[Tuple[object, CandidateResult]] = []
        candidate_rows: List[Dict[str, object]] = []

        for candidate_index, (x_dec, y_dec) in enumerate(grid):
            target_d2 = reference_distances[1] - x_dec
            target_d3 = reference_distances[2] - y_dec
            targets = [target_d1, target_d2, target_d3]

            cand_dir = step_dir / (
                f"cand{candidate_index:02d}_x_{format_distance_value(x_dec)}_"
                f"y_{format_distance_value(y_dec)}"
            )

            print(
                f"  cand {candidate_index:02d}: "
                f"x={x_dec:.6f} A, y={y_dec:.6f} A | "
                f"targets d1={target_d1:.6f}, d2={target_d2:.6f}, d3={target_d3:.6f} A"
            )

            try:
                atoms, result = optimize_candidate(
                    seed_atoms=seed_atoms,
                    calc=calc,
                    frozen_indices=frozen_indices,
                    pairs=pairs,
                    targets=targets,
                    mep_step=mep_step,
                    candidate_index=candidate_index,
                    x_decrement=x_dec,
                    y_decrement=y_dec,
                    candidate_dir=cand_dir,
                    args=args,
                )
                candidate_results.append((atoms, result))
                write(all_candidates_traj_path, atoms, format="extxyz", append=True)
                print(
                    f"       OK energy={result.energy_eV:.8f} eV | "
                    f"actual d1={result.actual_d1_A:.6f}, d2={result.actual_d2_A:.6f}, d3={result.actual_d3_A:.6f} A"
                )
            except Exception as exc:
                if not args.keep_going:
                    raise
                error_text = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                result = CandidateResult(
                    mep_step=mep_step,
                    candidate_index=candidate_index,
                    x_decrement_A=float(x_dec),
                    y_decrement_A=float(y_dec),
                    target_d1_A=float(target_d1),
                    target_d2_A=float(target_d2),
                    target_d3_A=float(target_d3),
                    actual_d1_A=None,
                    actual_d2_A=None,
                    actual_d3_A=None,
                    energy_eV=None,
                    status="failed",
                    candidate_dir=str(cand_dir),
                    candidate_extxyz=None,
                    error=error_text,
                )
                print(f"       FAILED: {error_text}")

            candidate_rows.append(result.as_row(selected=False))

        successful = [
            (atoms, result)
            for atoms, result in candidate_results
            if result.status == "ok" and result.energy_eV is not None and math.isfinite(result.energy_eV)
        ]
        if not successful:
            write_csv(step_dir / "candidates.csv", candidate_rows)
            raise RuntimeError(f"All candidates failed at MEP step {mep_step}.")

        selected_atoms, selected_result = min(successful, key=lambda item: item[1].energy_eV)  # type: ignore[arg-type]
        selected_atoms.info["selected_for_mep"] = 1
        selected_atoms.info["selected_energy_eV"] = float(selected_result.energy_eV)

        selected_extxyz_path = step_dir / "selected.extxyz"
        write(selected_extxyz_path, selected_atoms, format="extxyz")
        write(selected_traj_path, selected_atoms, format="extxyz", append=True)

        candidate_rows = [
            row if int(row["candidate_index"]) != selected_result.candidate_index
            else {**row, "selected": 1}
            for row in candidate_rows
        ]
        write_csv(step_dir / "candidates.csv", candidate_rows)
        all_rows.extend(candidate_rows)

        selected_row = selected_result.as_row(selected=True)
        selected_row["selected_extxyz"] = str(selected_extxyz_path)
        selected_rows.append(selected_row)

        seed_atoms = selected_atoms.copy()
        print(
            f"Selected cand {selected_result.candidate_index:02d}: "
            f"x={selected_result.x_decrement_A:.6f}, y={selected_result.y_decrement_A:.6f} A | "
            f"energy={selected_result.energy_eV:.8f} eV"
        )

    write_csv(global_csv_path, all_rows)
    write_csv(selected_csv_path, selected_rows)

    summary = {
        "input": args.input,
        "n_atoms": n_atoms,
        "n_frozen": len(frozen_indices),
        "pairs_0based": {
            "d1": list(pairs[0]),
            "d2": list(pairs[1]),
            "d3": list(pairs[2]),
        },
        "initial_distances_A": {
            "d1": initial_distances[0],
            "d2": initial_distances[1],
            "d3": initial_distances[2],
        },
        "delta_A": args.delta,
        "candidate_decrements_A": [{"x": x, "y": y} for x, y in grid],
        "nsteps": args.nsteps,
        "d1_mode": args.d1_mode,
        "model_path": args.model_path,
        "head_requested": args.head,
        "device": device,
        "dtype": args.dtype,
        "charge": args.charge,
        "spin": args.spin,
        "fire_fmax_eV_per_A": args.fire_fmax,
        "fire_steps_per_candidate": args.fire_steps,
        "lbfgs_fmax_eV_per_A": args.fmax,
        "lbfgs_max_steps_per_candidate": args.max_steps,
        "constraint_epsilon": args.constraint_epsilon,
        "prepare_cycles": args.prepare_cycles,
        "selected_path_csv": str(selected_csv_path),
        "all_candidates_csv": str(global_csv_path),
        "selected_path_extxyz": str(selected_traj_path),
        "all_candidates_extxyz": str(all_candidates_traj_path),
        "output_root": str(base),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nFinished greedy 3-CV MEP search.")
    print(f"Selected path CSV:      {selected_csv_path}")
    print(f"All candidates CSV:     {global_csv_path}")
    print(f"Selected path extxyz:   {selected_traj_path}")
    print(f"All candidates extxyz:  {all_candidates_traj_path}")
    print(f"Summary JSON:           {summary_path}")


if __name__ == "__main__":
    main()
