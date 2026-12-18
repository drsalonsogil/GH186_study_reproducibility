# PeOpgD Multiwfn AIM pilot

Run in the existing PeOpgD_electronic_v3 directory. The supplied scripts reuse the validated embedded.molden, atom_mapping.csv and metadata.json exported by export_qtaim.py. No SCF, GPU, Critic2 or extra Python packages required. Multiwfn 2026.11.29 was used for the successful interactive reference. The batch sequence is 17,1,1,2,7,2,1,-10,q (medium grid, mixed integration with exact boundary refinement, density, exit). The manual run log did not contain the input keystrokes, so confirm the first batch output matches the interactive protocol. The parser was tested on the actual RC log, combined with the prior grid-generation log, and deliberately corrupted/incomplete copies. The executable and Slurm job have not been tested locally.

## Install scripts

    tar -xzf ~/PeOpgD_Multiwfn_AIM.tar.gz
    cp PeOpgD_Multiwfn_AIM/{run_multiwfn_aim.sbatch,parse_aim.py,merge_aim.py,aim_frames.txt} .

## Submit

    export MULTIWFN_EXE=$(find "$HOME/software/multiwfn" -type f \( -name Multiwfn_noGUI -o -name Multiwfn \) -print -quit)
    test -x "$MULTIWFN_EXE"
    export Multiwfnpath="$(dirname "$MULTIWFN_EXE")"
    sbatch --array=1-3%3 --export=ALL run_multiwfn_aim.sbatch

The manifest lists RC, near-TS and PC, respectively. Use --array=2-3%2 only if you import the validated full RC log separately (see below). Each job requires 8 CPU cores, 32 GB RAM and a 4 h time limit; no GPU. Repeated submissions skip completed results for the same tag. Do not run overlapping jobs for the same frame and tag. Failed attempts remain in separate subdirectories. Standard outputs are aim_selected/<frame>/multiwfn_medium/{aim_charges.csv,aim_quality.json,COMPLETE}; detailed logs and input are in attempt_*/. The completion marker is written only if parsing passes. A REVIEW result remains in its attempt directory, with no COMPLETE. The parser checks 113 distinct atom/attractor mappings, atomic identities, sums, raw and normalized charge consistency, boundary-refinement markers and medium grid spacing. Acceptance requires total electron error <=0.01 e and unassigned integral <=0.01 e. Individual convergence is not yet demonstrated.

## Optional import of existing RC

Only if AIM_medium.out is the COMPLETE original interactive output including the grid spacing and final table, and it used exactly the same medium / exact refinement protocol:

    d=aim_selected/01_001
    python3 parse_aim.py "$d/AIM_medium.out" --mapping "$d/atom_mapping.csv" --metadata "$d/metadata.json" --out "$d/multiwfn_medium" --expect-spacing 0.1 && printf '%s\n' 'Imported interactive run: AIM_medium.out' > "$d/multiwfn_medium/COMPLETE"
    sbatch --array=2-3%2 --export=ALL run_multiwfn_aim.sbatch

The example_RC/ data provided here were parsed from the supplied excerpt. They lack grid-spacing metadata and are not an automatic substitute for a validated complete batch run.

## Merge and export

    python3 merge_aim.py
    tar -czf PeOpgD_AIM_medium_results.tar.gz aim_selected/AIM_ATOMIC_medium.csv aim_selected/AIM_QUALITY_medium.csv aim_selected/*/multiwfn_medium/aim_quality.json aim_selected/*/multiwfn_medium/attempt_*/multiwfn.out

Use --allow-partial only for preliminary inspection. If importing RC, adjust the archive to include its AIM_medium.out instead of a nonexistent attempt log.

## More frames

Use existing exporter with explicit segment:frame pairs, e.g. python export_qtaim.py results_production_v3 --frames 01:1 06:106 07:125 (already exported, do not repeat unnecessarily). For new frames add them to a separate manifest, one directory name per line, then submit with --export=ALL,MANIFEST=aim_frames_extended.txt --array=1-N%3, replacing N with number of entries. Merge with --manifest aim_frames_extended.txt. Select nonconsecutive strictly converged productive structures stratified by spath; wait for reverse-transition sampling before definitive near-TS statistics. Use a distinct AIM_TAG for any change of integration settings. For grid convergence verify high-quality grid option 3 in your actual menu before submitting GRID_OPTION=3,AIM_TAG=high. Compare raw charges, not just charge sums. DI is not implemented in this package.
