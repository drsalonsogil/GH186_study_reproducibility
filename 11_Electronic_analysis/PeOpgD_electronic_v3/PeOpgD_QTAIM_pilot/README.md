# PeOpgD QTAIM pilot

Run in the existing PeOpgD_electronic_v3 directory with PySCF 2.14.0.
Copy the two scripts there. Use a recent Critic2 build with explicit PySCF Molden support (2026 documentation); the old stable 1.1 release is not appropriate.

```
source ~/venvs/gpu4pyscf-cu12/bin/activate
unset PYTHONPATH
python export_qtaim.py results_production_v3
command -v critic2
sbatch --export=ALL,LEBEDEV=302 run_qtaim.sbatch
```

Each task requests 8 CPU cores, 16 GB RAM, and up to 24 h; adjust to local partition limits. These are pilot resource requests, not measured runtimes. After checking output and electron balance, repeat with LEBEDEV=770, then 1202 if necessary. Output files have separate names. Preserve raw outputs and atom maps. The 302 grid is a preliminary screen, not converged QTAIM charges. Critic2 bisection may struggle with complex molecular basin shapes. Check convergence of individual charges, sum of populations, topology, non-nuclear attractors and diagnostics; if needed cross-check with Multiwfn molecular basin integration.

The export uses strictly converged original embedded MO coefficients and checks their reconstruction of the saved density. No SCF is run; MM point charges are not new density-bearing atoms. Critic2 integration and PySCF export have not been executed in the current environment. Python and shell syntax checked only. Delocalization indices are not calculated by these input files.

Return the `.cro` files and atom maps, metadata and SLURM logs (not necessarily the Molden files). For a charge, use nuclear charge minus integrated electronic population, not a population column mislabeled as charge. Do not force normalization to -1 to hide numerical errors.
