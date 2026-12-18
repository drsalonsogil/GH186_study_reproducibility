# MACE optimization package for the uploaded enzymatic system

- Atoms: 1144
- Charge: 0
- Elements: {'C': 309, 'O': 194, 'N': 26, 'S': 1, 'H': 614}
- Frozen atoms: 41
- Moving atoms: 1103

Files:
- `enzyme_mace_input.xyz`: plain XYZ coordinates
- `enzyme_mace_input.extxyz`: extended XYZ with `move_flag` and `frozen` per-atom fields
- `enzyme_atom_flags.csv`: coordinates plus freeze/move flags
- `frozen_atoms_0based.txt`: ASE-style frozen atom indices
- `frozen_atoms_1based.txt`: human-friendly frozen atom indices
- `optimize_with_mace_off.py`: ASE + MACE optimization script
