# PeOpgD — 3D umbrella sampling (US)

Run on the HPC, from MTD_WT. Dependencies: Python with NumPy, SciPy and
ParmEd; AMBER cpptraj; working QM/MM GPU SLURM launcher in segment 10.
No new SCF calculations are done during setup.

    python /path/to/PeOpgD_US_v2/prepare_us.py --root "$PWD" --out US_plan --plan-only --keep-path-wall
    python /path/to/PeOpgD_US_v2/prepare_us.py --root "$PWD" --keep-path-wall

The default scans segments 01–10; if a segment contains more than one plausible
NetCDF trajectory, provide --nc 09=/absolute/path/to/desired.nc, etc.
Uses the actual saved coordinates to calculate CV1, d3, d4, spath and path.z.
Validates the path formula against the three printed CV values and path
coordinates in the same COLVAR rows, WITHOUT matching timestamps. The
restart is independently verified against the actual source coordinates.
The CSV time_ps is the NC time; elapsed_from_first_saved_ps is relative to
the first saved frame, not the segment start. Requires matching topology
hashes and path definitions. Use finished or frozen input files.

20 windows, spath target labels 0.10–3.20 A, Gaussian local weighted averages
of (CV1,d3,d4) with sigma 0.12 A (support +/-0.24 A). Not an unbiased
thermodynamic estimate of the path: these are geometry initialization centers.
Exclude saved snapshots outside path.z <=0.20 or with lateral O4-H >1.30 A.
Require at least three candidate frames for each local mean. Select distinct
real frames by minimum total assignment cost: initial umbrella energy plus
2 kcal/mol preference against hydronium-like wire geometries. A hydronium
flag is based on proximity of listed relay H, not an electronic assignment.
The flag is diagnostic and not a strict exclusion.

Independent harmonic restraints, K=60 kcal/mol/A^2 each:
U=0.5*K*((CV1-CV1_i)^2+(d3-d3_i)^2+(d4-d4_i)^2).
No metadynamics or HILLS. Existing chemical guardrails from segment 10 are
retained (including proton corridor and lateral-OH wall if present).
--keep-path-wall also retains the original path walls so that the umbrella
samples the same common restrained Hamiltonian. Without it, the old path
walls are removed. Do not combine runs with different common Hamiltonians
without explicit correction. No new relay restraints.
Fresh velocity draw at 300 K, 10 ps, 1 fs step, positions each 50 fs,
COLVAR_US each 10 fs, restart every 0.5 ps. Same QM/MM method and QM mask
as segment 10. Review actual qmmm.in and PLUMED before submitting.

Files: US/windows.csv (selected frame, center, observed CVs, seed energy,
local support, hydronium flag), US/all_candidates.csv, US/settings.json;
US/01–20: start.rst7, start.cpptraj.log, system.prmtop,
PATH_3CV_REFERENCE.dat, qmmm.in, plumed.dat, seed.json, run.sbatch.

The existing run.sbatch is copied rather than inventing the local QM_eMMa
environment. Check it uses local qmmm.in, local system.prmtop and
start.rst7, writes only inside each window, does not copy old histories,
and has sufficient walltime. If it references extra local files, copy only
required static files. No old HILLS or electronic restart guess files.
The submitter overrides node, GPU count, partition, working directory
and job logs. Other resource settings come from run.sbatch.

    cd US
    cat 01/run.sbatch
    cat 01/plumed.dat
    cat 01/qmmm.in
    bash submit_us.sh --dry-run
    bash submit_us.sh --submit

One GPU per window on tryptophane; Slurm queues the rest. For an isolated
smoke test, submit one window manually with sbatch --partition=gpu
--nodelist=tryptophane --gres=gpu:1 from inside that window, using a separate
test directory if planning to submit the full set without duplicate jobs.
Do not blindly resubmit a partially submitted set; inspect submitted.jobid
and squeue first.

Analysis: discard the first ~2 ps provisionally, compute overlap and
autocorrelation, check time-block stability and relay state mixing.
Use MBAR with all three CVs to evaluate every window's reduced harmonic
potential on samples from every window; reconstruct P(spath) with MBAR
weights, NOT 1D WHAM treating the restraint as dependent on spath alone.
The resulting PMF pertains to the specified common walls. Monitor path.z and
wall energies. Ten ps per window is a first pass, not proof of convergence.
For a meaningful barrier, assess the maximum and downhill side, extend
windows or add replicas if overlap/mixing is poor. No extrapolation into
unsampled bins. Relative RC–PC energy from MTD is a separate estimate.
