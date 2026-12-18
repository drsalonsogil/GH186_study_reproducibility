# Replay instructions

Work from a copy of the archived source directories (or use new output paths).
Do not overwrite historical outputs. Python with NumPy and Matplotlib;
CuPy CUDA12 (V2 archive: 13.4.1) for GPU; RDKit only to regenerate templates.
The original software environment is not fully pinned. CPU and GPU random
streams need not be bitwise identical. The archived model is the reference.

## V1
```bash
cd source/GlucanMC
python glucan_mc.py --backend gpu --device 0 --dp-min 10 --dp-max 25 --samples 10000000 --batch 8192 --trials 24 --seed 20261125 --temperature 300 --out replay_pilot_10M
python plot_results.py replay_pilot_10M
```

## V2
From the section root:
```bash
cd source/GlucanMC_V2/GlucanMC_GPU_v2
python validate_cpu.py
python glucan_mc_v2.py --backend gpu --device 0 --x-min 10 --x-max 29 --y-min 1 --y-max 8 --fixed-n 35 --particles 8192 --replicas 64 --trials 24 --seed 20261126 --temperature 300 --out replay_pilot_v2
python glucan_mc_v2.py --backend gpu --device 0 --pairs 13:4 29:1 29:2 29:3 29:4 29:5 29:6 29:7 29:8 --target-x 29 --particles 8192 --replicas 64 --trials 24 --seed 20261127 --temperature 300 --out replay_guided_X29
python compare_kinetics.py replay_pilot_v2 --y 4
python compare_kinetics.py replay_pilot_v2 --structural
python plot_results_v2.py replay_pilot_v2 --y 4 --fixed-n 35 --kinetics replay_pilot_v2/kinetics_y4.csv
```

These commands reconstruct the recorded settings using the archived code defaults
for common potential, NAC and guide parameters and the local model.npz.
See each metadata.json for the complete resolved parameters. Restart only a new
replay run using its identical arguments and --resume. Archived metadata
contains absolute historical model paths, so do not assume archived checkpoints
can be directly resumed after relocation.

## Regenerate V2 plots without simulation
Copy pilot_v2 to a new directory (e.g. replay_analysis); run the two
compare_kinetics.py commands and plot_results_v2.py on that copy. The archived
CSV data and checkpoints are included, so GPU time is not needed to inspect
the numerical results. The exact original plot command (especially the kinetics
panel selection) was not recorded; verify against the manuscript before claiming
an exact visual reproduction.

## Structural comparison
No original preparation/analysis scripts were found in the inventory.
Use the archived geometry, contacts, torsion, residue mapping and link-audit
tables to inspect the results; the original/prepared coordinates support
independent reanalysis. This is an explicit reproducibility gap.
