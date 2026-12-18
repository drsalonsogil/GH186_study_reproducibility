# PeOpgD — wall-free catalytic preorganization pilot

## Setup on methionine

Copy this package to MTD_WT (or another directory). From the MTD_WT root:
```bash
cd /home/santi/PeOpgD/newqmmm/OPES_1D/MTD_WT
unzip PeOpgD_PREORG.zip
python PeOpgD_PREORG/test_prepare.py
python -u PeOpgD_PREORG/prepare_preorg.py --root "$PWD" --out PREORGANIZATION
```

Requires Python NumPy/SciPy. Does not use ParmEd (avoids the previous AMBER
Python import problem). Reads the actual US/04 topology, restart, exact seed
metadata, input and launcher; no jobs are submitted. Checks the known atom
labels and seed distances, and refuses to overwrite a pre-existing directory.
No coordinates, topology or GPU execution were available locally for complete
integration testing.

The new run retains the original start.rst7 byte-for-byte, system.prmtop,
qmmask, PBE/def2-SVP, charge -1, spin 1, all AMBER production controls except
nstlim=20000 (20 ps), and the working US/04 SLURM launcher. Fresh velocities
are drawn as in US/04. No original HILLS files, old electronic checkpoints,
umbrella restraints, distance walls or path walls are copied. spath, path.z,
d1-d12, q6/qasp, alternative-water distances and puckering are recorded only
as diagnostics.

## Two CVs

- rmsd_rc: optimal local alignment on N/CA/C of the 12 closest non-QM protein
  residues, displacement on real heavy atoms of the QM region excluding the
  waters. PDB serials equal original AMBER indices. Occupancy weights alignment
  and beta weights displacement. The reference is the exact US/04 initial
  snapshot (not time-averaged).
- q_rc: smooth score of attack, acid, proton relay and auxiliary contacts with
  weights 0.25, 0.20, 0.35, 0.20. Attack distance is centered on the measured
  reference d4 (Gaussian width 0.55 A) and angle is switched around 135 deg.
  H-bonds use donor–acceptor distance (3.3 A midpoint, 0.15 A width), D-H-A
  angle (135 deg midpoint, 10 deg width) and a soft donor-H ownership gate
  (1.25 A midpoint, 0.08 A width). The gate is a CV component, NOT a wall.
  Both H atoms of a water are treated as alternatives; both Asp258 carboxylate
  oxygens are accepted. Four relay edges are combined by a regularized
  geometric mean. Both whole-water assignments are evaluated, including
  auxiliary contacts (smooth maximum over the two resulting Q values).
- Auxiliary contacts are enumerated from the actual US/04 reference. Include
  O/N donors with bonded H and oxygen acceptors, reference D-A <=3.5 A,
  H-A <=2.6 A, D-H-A >=120 deg, distinct residues, no direct/one-intermediate
  covalent contacts; at least one partner belongs to a QM-containing residue.
  Bulk MM waters are excluded; the two catalytic QM waters are included.
  Essential edges are excluded from the auxiliary list to avoid extra weighting.
  Protein auxiliary partners need not be QM. This is a snapshot-derived list,
  not a persistence analysis; inspect auxiliary_contacts.csv.
- The reference US/04 seed is a pre-reactive configuration, not necessarily
  perfectly organized, so Q need not be 1 at the starting point. In particular
  seed.json reports qasp=+0.0805 A, a potentially shared proton at the base
  end of the relay. The topology-based donor assignment reflects the nominal
  reactant covalent network. This is a diagnostic rather than a restraint.

## Validate before submitting

```bash
cd PREORGANIZATION
cat preorg_settings.json
column -s, -t < auxiliary_contacts.csv | head -40
cat run.sbatch
grep -E 'METAD|WALLS|RESTRAINT' plumed.dat
grep -E 'nstlim|dt=|qmmask|qmcharge|spin|method|basis' qmmm.in
sinfo -N -n tryptophane -o '%N %G %t'
# If plumed is not on PATH, load the launcher environment or supply --plumed /path/to/plumed.
python ../PeOpgD_PREORG/check_preorg.py "$PWD"
bash submit_preorg.sh --dry-run
```

The driver check runs only one structure in a private temp directory; verifies
initial d1-d4 against seed.json, RMSD near zero and contact scores. It does
not leave HILLS or COLVAR files in the production directory. If PLUMED driver
is unavailable, inspect the input and validate first with the actual linked
AMBER/PLUMED executable. Check copied run.sbatch uses local qmmm.in,
system.prmtop and start.rst7 and no absolute output or old HILLS references.
Copy any required additional static launcher files if needed; do not copy old
history or input from another calculation. The job submit wrapper rejects
obvious hard-coded source paths/old history and duplicate submissions.

## Production

```bash
bash submit_preorg.sh --submit
squeue -u "$USER" -o '%.18i %.15j %.8T %.10M %.16N %b'
```

The wrapper uses --partition=gpu --nodelist=tryptophane
--gres=gpu:nvidia_h200_nvl:1 (one GPU of the requested model, assigned by
Slurm), 48 h requested walltime (override PREORG_WALLTIME if site limit
differs), and inherits other launcher resources. It does not select a fixed
physical GPU ordinal. No grid limits have been imposed on the METAD CVs.
20,000 steps, dt 1 fs, PACE=200 steps (0.2 ps), HEIGHT=0.20 kcal/mol,
BIASFACTOR=10 (dimensionless), TEMP=300, SIGMA=0.10 A and 0.04 respectively.
The first 20 ps are an exploratory run, not a converged preorganization FES.

Monitor:
```bash
tail -f COLVAR_PREORG
tail -f HILLS_PREORG
```
If HILLS and COLVAR have not appeared yet, inspect preorg.*.out and .err.
No walls means chemically altered configurations, substrate excursion or
QM/MM water exchange may occur. Monitor the chemistry; do not interpret a
mixed RC/PC FES as the RC-only ensemble. Fixed QM identities cannot describe
exchange of a QM water with MM solvent on an equivalent electronic footing.
Keep the data even if the system leaves the RC; decide later whether to
restrict the accessible region for subsequent independent simulations.

## Package validation

Unit tests passed on synthetic ASCII restart, periodic distances, basic
prmtop parsing and input generation with two coherent water assignments,
no inherited restraints, and correct metadynamics settings. HPC-specific
runtime integration awaits the user-provided US/04 files and PLUMED driver.
