# Replay and inspection

## Recover original files

Use Python 3.9+ (standard library). From the repository root:

```bash
SECT="$PWD/16_XccOpgD"
python "$SECT/scripts/prepare_xcc.py" restore --section "$SECT" --label methionine --prefix us-pm6/pm6-normal/ --out "$HOME/xcc_pm6_normal_replay"
python "$SECT/scripts/prepare_xcc.py" restore --section "$SECT" --label laptop --prefix new/ --out "$HOME/xcc_pbe_normal_replay"
```

Omit --prefix to restore all selected files for that dataset. Original path,
byte count and SHA256 are preserved. Restoration writes only to a new directory.
The restored tree is a selected archive, not a complete historical scratch tree.
Review job scripts for original coordinates, topology, executable, dependencies
and environment (AMBER with PLUMED; TeraChem for EXTERN). Absolute paths and
historical checkpoint references are not rewritten. Exact continuation and
bitwise replay are not guaranteed.

## FES reconstruction

Inspect provenance/windows.tsv and each original plumed.dat for centers,
definitions and KAPPA. Read full per-window US series (#! FIELDS time cv1 cv2 cv3);
do not treat the number of printed lines as independent sample size. Inspect
nonincreasing times and duplicated segments; record equilibration cuts, stride,
overlap, correlations, temperature, grid limits/resolution and reference basin.
For a window i the applied harmonic bias is
V_i(x)=1/2 sum_j K_ij (x_j-c_ij)^2 in kcal/mol. Under a common unbiased
Hamiltonian, MBAR can use beta*V_i(x_n) as reduced energies up to a shared
sample-dependent offset. Do not mix PBE small/normal or PM6 normal/big.
Check connectivity, overlap, effective counts and uncertainty before deriving
PMFs; pairwise projections must marginalize the third CV with the same weights.
PBE-normal has only 16 known full-input windows; historical US-rinv and US-new
must not be merged without confirming exact source and Hamiltonian. No
historical equilibration cutoff, original numeric reactive grid, uncertainty or
TS-coordinate path was recovered. Numeric reconstruction is a separate
analysis; do not silently replace the archived slide values.

For pucker, restore methionine with --prefix pucker/ and inspect HILLS, HILLS_conv,
PUCK and fes.dat for each stage. PLUMED sum_hills can reconstruct a WT-MetaD FES
from the appropriate continuous HILLS history; inspect restart and duplicate
records first, and confirm periodicity, units and exact grid before comparing.
Original grids are already archived; do not recompute by default.

No full trajectory has been deposited; scalar data support statistical
reanalysis, not new atomistic observables. A separate TS-region extract can
be added after identifying the CV-space transition region and verifying the
corresponding original trajectory frame/time mapping.
