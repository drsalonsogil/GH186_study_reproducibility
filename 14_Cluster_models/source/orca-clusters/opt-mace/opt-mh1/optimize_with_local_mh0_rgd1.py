#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import List

import numpy as np
from ase.constraints import FixAtoms
from ase.io import read, write
from ase.optimize import FIRE, LBFGS
from mace.calculators import mace_mp

# Índices congelados en base 0 (ASE)
FROZEN_INDICES_0BASED: List[int] = [
    0, 8, 13, 20, 27, 28, 34, 35, 41, 45, 53, 60, 68, 72, 77, 80, 88, 96, 103,
    108, 113, 117, 126, 130, 138, 141, 145, 150, 154, 159, 166, 171, 177, 185,
    188, 190, 200, 982, 1133, 1138, 1140,
]

# Cambia esta ruta si hace falta
DEFAULT_MODEL_PATH = r"C:\Users\santi\OneDrive\Escritorio\CbGas_260406\opt-mace\opt-mh1\mace-mh-0.model"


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
        print("mace_select_head no está en PATH; no se listan heads.")
        return

    try:
        result = subprocess.run(
            [exe, "--list_heads", model_path],
            check=False,
            capture_output=True,
            text=True,
        )
        print("\n=== mace_select_head --list_heads ===")
        if result.stdout:
            print(result.stdout.strip())
        if result.stderr:
            print(result.stderr.strip())
        print("=== fin listado heads ===\n")
    except Exception as exc:
        print(f"No se pudieron listar las heads: {exc}")


def get_frozen_indices(atoms, frozen_file: str | None) -> List[int]:
    if "frozen" in atoms.arrays:
        return np.where(np.asarray(atoms.arrays["frozen"]).astype(int) == 1)[0].tolist()

    if "move_flag" in atoms.arrays:
        return np.where(np.asarray(atoms.arrays["move_flag"]).astype(int) == 0)[0].tolist()

    if frozen_file:
        idx = []
        with open(frozen_file, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                idx.append(int(line))
        return idx

    return FROZEN_INDICES_0BASED.copy()


def build_calculator(model_path: str, head: str, device: str, default_dtype: str):
    checkpoint = Path(model_path)
    if not checkpoint.exists():
        raise FileNotFoundError(f"No existe el modelo local: {checkpoint}")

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
            f"No se pudo inicializar el modelo '{checkpoint}' con head='{head}'."
        ) from exc

    # Comprobación defensiva: abortar si cae en otra head
    actual_head = getattr(calc, "head", None)
    if actual_head is not None and actual_head != head:
        raise RuntimeError(
            f"Pediste head='{head}', pero el calculador reporta head={actual_head!r}."
        )

    print(f"Modelo cargado: {checkpoint}")
    print(f"Head pedida: {head}")
    return calc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimización ASE con checkpoint local MACE-MH-0 y head rgd1_b3lyp."
    )
    parser.add_argument("--input", default="enzyme_mace_input.extxyz", help="Archivo de coordenadas.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Ruta al mace-mh-0.model local.")
    parser.add_argument("--head", default="rgd1_b3lyp", help="Head a usar.")
    parser.add_argument(
        "--frozen-indices",
        default=None,
        help="Archivo opcional con índices congelados (0-based), uno por línea.",
    )
    parser.add_argument(
        "--dtype",
        default="float64",
        choices=["float32", "float64"],
        help="Precisión numérica.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Dispositivo de cálculo.",
    )
    parser.add_argument("--charge", type=float, default=0.0, help="Carga total.")
    parser.add_argument("--spin", type=float, default=1.0, help="Multiplicidad de spin.")
    parser.add_argument("--fire-steps", type=int, default=150, help="Pasos FIRE iniciales.")
    parser.add_argument("--fire-fmax", type=float, default=0.10, help="Criterio FIRE.")
    parser.add_argument("--max-steps", type=int, default=1200, help="Pasos máximos LBFGS.")
    parser.add_argument("--fmax", type=float, default=0.03, help="Criterio final de convergencia.")
    parser.add_argument("--basename", default="enzyme_local_mh0_rgd1_opt", help="Prefijo de salida.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = detect_device(args.device)

    atoms = read(args.input)
    atoms.pbc = False

    # Importante para modelos moleculares/reactivos
    atoms.info["charge"] = float(args.charge)
    atoms.info["spin"] = float(args.spin)

    frozen_indices = get_frozen_indices(atoms, args.frozen_indices)
    atoms.set_constraint(FixAtoms(indices=frozen_indices))

    print(f"Loaded {len(atoms)} atoms from {args.input}")
    print(f"Frozen atoms: {len(frozen_indices)}")
    print(f"Moving atoms: {len(atoms) - len(frozen_indices)}")
    print(f"Device: {device}")
    print(f"Dtype: {args.dtype}")
    print(f"Charge: {atoms.info['charge']}")
    print(f"Spin multiplicity: {atoms.info['spin']}")

    atoms.calc = build_calculator(
        model_path=args.model_path,
        head=args.head,
        device=device,
        default_dtype=args.dtype,
    )

    base = Path(args.basename)

    fire = FIRE(
        atoms,
        trajectory=str(base.with_name(base.name + "_fire.traj")),
        logfile=str(base.with_name(base.name + "_fire.log")),
    )
    fire.run(fmax=args.fire_fmax, steps=args.fire_steps)

    opt = LBFGS(
        atoms,
        trajectory=str(base.with_name(base.name + "_lbfgs.traj")),
        restart=str(base.with_name(base.name + "_lbfgs.pkl")),
        logfile=str(base.with_name(base.name + "_lbfgs.log")),
    )
    opt.run(fmax=args.fmax, steps=args.max_steps)

    final_xyz = base.with_name(base.name + "_optimized.xyz")
    final_extxyz = base.with_name(base.name + "_optimized.extxyz")
    info_json = base.with_name(base.name + "_summary.json")

    write(final_xyz, atoms)
    write(final_extxyz, atoms, format="extxyz")

    summary = {
        "n_atoms": len(atoms),
        "n_frozen": len(frozen_indices),
        "n_moving": len(atoms) - len(frozen_indices),
        "model_path": args.model_path,
        "head_requested": args.head,
        "device": device,
        "dtype": args.dtype,
        "charge": atoms.info["charge"],
        "spin": atoms.info["spin"],
        "fmax_target_eV_per_A": args.fmax,
        "fire_steps": args.fire_steps,
        "max_steps": args.max_steps,
        "final_energy_eV": float(atoms.get_potential_energy()),
        "frozen_indices_0based": frozen_indices,
        "final_xyz": str(final_xyz),
        "final_extxyz": str(final_extxyz),
    }
    info_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nOptimization finished.")
    print(f"Final XYZ:     {final_xyz}")
    print(f"Final EXTXYZ:  {final_extxyz}")
    print(f"Summary JSON:  {info_json}")


if __name__ == "__main__":
    main()