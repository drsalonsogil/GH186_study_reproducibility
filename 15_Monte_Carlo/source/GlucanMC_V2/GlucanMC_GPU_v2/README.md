# GlucanMC_GPU V2 — internal cyclization of β-(1→2)-glucans

## Scope

Exploratory equilibrium model for free linear β-D-glucans; not an enzyme simulation or a kinetic calculation. Number residues from the nonreducing end. The nucleophile is O6 of residue 1, the donor is C1 of residue X, and its leaving oxygen is O2 of residue X+1. A chain of N=X+y residues can form a cyclic X-mer with a linear y-mer released. The program measures conformations of the **intact** chain, not cleaved products. For example, PeOpgD2: X=21, y=4, N=25 (user's QM/MM model); XccOpgD: X=16, y=6, N=22 (structural ligand). The other structural tail lengths are not established here. The experimental substrate DP is distinct from the structural ligand DP.

V2 retains the exact V1 `model.npz`, local β-(1→2) linkage transforms, three O6 rotamers on residue 1, provisional torsional wells and ring-center excluded volume (3.4 Å). It does NOT model internal O6 rotamer flexibility, detailed nonlocal atom clashes, solvent, enzyme interactions, proton transfer, puckering or the chemical barrier. The O1 of a donor in the template is geometrically identical to the O2 of the next residue. V2 evaluates that actual bridge using residue X+1 coordinates. The repeated O1/O2 is a geometric representation of the same bridge, not two oxygen atoms in a force field.

## Installation in WSL

Extract the archive into a directory separate from V1. Only NumPy, CuPy (GPU), and Matplotlib (plots) are required. RDKit is needed only if rebuilding the already supplied molecular model.

```bash
cd ~/PeOpgD
tar -xzf ~/GlucanMC_GPU_v2.tar.gz
cd GlucanMC_GPU_v2
conda activate glucose-meta
NVIDIA_LIBS=$(find "$CONDA_PREFIX/lib/python3.12/site-packages/nvidia" -type d -name lib | paste -sd ':' -)
export LD_LIBRARY_PATH="$NVIDIA_LIBS:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
python -c 'import cupy as cp; print(cp.arange(5).sum().item())'
```

No change of CUDA packages is needed if the V1 environment already works. Adapt the library path if using a different Python version. Use `--backend cpu` for NumPy reference execution.

## GPU smoke test and production

```bash
python glucan_mc_v2.py --backend gpu \
  --x-min 10 --x-max 29 --y-min 1 --y-max 8 --fixed-n 35 \
  --particles 1024 --replicas 4 --trials 24 --out smoke_v2

python glucan_mc_v2.py --backend gpu \
  --x-min 10 --x-max 29 --y-min 1 --y-max 8 --fixed-n 35 \
  --particles 8192 --replicas 64 --trials 24 --seed 20261126 \
  --out pilot_v2
```

The second run estimates 177 distinct pairs: 160 pairs in the rectangular design plus 17 additional pairs from N=35. Max total chain length is 37. It includes all five experimental cyclic DP (13,16,18,21,29), Xcc 16:6, and Pe 21:4. It also includes y=4 at every X. The 64 independent islands each start with 8192 particles; 524288 initial particles in total, NOT independent full-chain samples. At each link the population is resampled; offspring are correlated. Runtime and effective sampling must be measured. If VRAM is insufficient, reduce `--particles` and increase `--replicas` in a new run. Monitor with `watch -n 1 nvidia-smi`.

For an isolated long-chain target (using Rp 13:4 as a common reference):

```bash
python glucan_mc_v2.py --backend gpu \
  --pairs 13:4 29:1 29:2 29:3 29:4 29:5 29:6 29:7 29:8 \
  --target-x 29 --particles 8192 --replicas 64 --trials 24 \
  --seed 20261127 --out guided_X29
```

`--target-x` changes the proposal, not the intended physical ensemble. Use it for targets with poor precision. For X=21 replace 29 with 21 and select another seed/output. For each target include a reference pair in the same run when comparing relative energies. In a run guided at one X, other X values can be poorly sampled; inspect diagnostics. Confirm guide-strength/particle-size/seed independence before quantitative use. Independent guide runs should be compared with the plain estimates within uncertainty; do not simply average probability estimates with arbitrary weights.

Checkpointing: every finished island is stored atomically under `checkpoints/`. If interrupted, rerun the **identical** command including `--resume`. The model, code, backend version, seed, and other settings must match the metadata. To change replica count or other settings use a different output directory. Output summaries are written when all requested islands finish. No physical trajectory is saved.

## Algorithm and weights

The local proposal q(phi,psi) is the normalized discretized Boltzmann distribution from the local torsion model, with the same local hard-clash filter as V1. Non-neighbor ring-center overlaps are rejected. At each growth step generate K trials from q. In plain SMC, select the first allowed trial (uniform among allowed trial indices in expectation by exchangeability) and assign incremental weight m/K, where m is the number allowed. Resample systematically from these weights, preserving the full chain and ancestor records. The product of average incremental weights estimates the partition factor Z_N relative to the local proposal measure. P(X,y) is the ratio of pooled unnormalized event estimates and pooled Z_N from **independent islands**, not the unweighted ratio of surviving particles.

Optional guided SMC uses a strictly positive guide h on the final several growth steps before X. It favors distances permitting closure, and at X also favors an inverting angle. Trial selection is proportional to allowed*h_new. The incremental weight is sum(allowed*h_new)/(K*h_old). After X, h is retained along descendants. Each observable uses the correction 1/h_new, including the partition estimate. This telescoping change of measure targets the original model (positive floor preserves support); it is not an additional physical energy. Finite particle ratio estimates can have bias. No umbrella/WHAM or Markov-chain equilibration is implied.

For each pair X,y the event is evaluated only after residue X+1 exists, then retained while the rest of the tail is grown and the full N-chain is sampled. The estimator therefore includes the hard-core effect of the tail. The same growth ensemble measures many X and N; these estimates are correlated. `replicas.csv` preserves paired island statistics.

## Geometry and populations

- Contact: 2.7 <= r <= 4.0 Å.
- Strict NAC: same distance interval and alpha >=145 degrees.
- Loose NAC: 2.7 <= r <=5.0 Å and alpha >=120 degrees.
- r = distance(O6_1, C1_X), alpha = angle(O6_1,C1_X,O2_(X+1)).
- All cutoffs are CLI-configurable; these are provisional NAC definitions, not derived from a Pe QM/MM reference ensemble.
- Relative event energies: -RT ln(P/P_ref); default reference X=13,y=4 (`--reference 13:4`). Zero observed events do not imply P=0 physically; energy and uncertainty are NaN in that case.
- `relative_NAC_same_y_max1`: each y group normalized to its largest sampled P.
- `relative_NAC_same_N_max1`: each N group normalized to its largest sampled P.
- `population_equal_prior_same_N`: P divided by sum of P over only the evaluated X for that N. This is a descriptive equal-prior normalization, NOT actual product selectivity. Competing events can overlap; enzyme specificity and chemical rates are omitted.
- `dG_orientation_vs_ref`: difference of strict NAC and contact free energies, i.e. orientation conditional on the same contact interval.

Uncertainty: delete-one-island jackknife for pooled ratios and paired relative energies. `NAC_islands_with_hits` and `NAC_island_contribution_ESS` diagnose concentration of numerator estimates among independent islands. `raw_NAC_particles` includes clones and is not independent. `mean_NAC_founder_ESS_per_island` is a genealogical diagnostic (weighted original founder count), not an effective number of independent observations. `screen_pass` is only a heuristic (at least 5 and half the islands with hits, island contribution ESS >=5, relative jackknife SE <=25%). Confirm by larger islands, additional independent seeds and guided/plain agreement. `no_hits` and `no_surviving_islands` are sampling warnings. No false precision or zero-event CI is assigned.

## Analysis and plots

```bash
python compare_kinetics.py pilot_v2 --y 4
python compare_kinetics.py pilot_v2 --structural
python plot_results_v2.py pilot_v2 --y 4 --fixed-n 35
column -s, -t < pilot_v2/kinetics_y4.csv
```

`compare_kinetics.py` uses activities supplied in the user's table: Rp=1.27, Xcc=.29, Cs=.11, Rl=.018 U/mg. Only Xcc has reported kcat among cyclizers (.34 s^-1). Pe activity is log-linear interpolation between DP18 and 29 (not reported). Estimated kcat = .34*A/.29 is an exploratory proxy requiring transferable molecular weights, assay definitions and saturation. Eyring apparent barriers assume transmission coefficient 1 and 300 K by default (not verified experimental temperature). Ec hydrolase is excluded. Relative kinetic energies use Rp as reference. The residual is not necessarily chemical. `--structural` uses Xcc y=6 and Pe y=4; other y remain standardized assumptions. No fitting of the MC model to activities. Override kinetic T if known; residuals are withheld if temperatures differ.

Outputs:
- `populations.csv`: one row per (X,y,N), probabilities, jackknife SE, relative populations, conditional orientation contribution, quality flags.
- `replicas.csv`: unnormalized sufficient statistics per independent island and pair.
- `joint_hist.csv`: weighted 2D distance-angle distributions for selected pairs; bins of 1 Å and 5 degrees, plus r>=80 Å overflow. Relative free energy is -RT log(bin probability/max), no radial or angular Jacobian correction. Use `--hist-pairs 21:4 29:4` to change or empty `--hist-pairs` to disable.
- `metadata.json`, `run_summary.json`, `torsional_distribution.csv`, and atomic island checkpoints.
- `kinetics_y4.csv`, `kinetics_structural.csv` with provenance flags, plus plots of probability/relative energy vs X at constant y and constant N, the X-y matrix, selected 2D histograms and kinetics comparison.

## External FES and reproducibility

```bash
python glucan_mc_v2.py --backend gpu --fes sophorose_fes.csv \
  --x-min 10 --x-max 29 --y-min 1 --y-max 8 --fixed-n 35 \
  --particles 8192 --replicas 64 --out glycam_v2
```

FES must be CSV `phi_deg,psi_deg,F_kcal_mol`, covering the exact 5° model grid (-180..175) once. Definitions: phi=O5(i)-C1(i)-O2(i+1)-C2(i+1), psi=C1(i)-O2(i+1)-C2(i+1)-C1(i+1). Check conventions, temperature, coverage and units before using an external map. The V1 local clash filter remains by default; use `--no-local-filter` only if justified (e.g. calibration/sensitivity). An explicit external FES does not automatically validate the independent-link approximation or replace nonlocal hard core.

## Validation and known limitations

`python validate_cpu.py` performs CPU checks of geometric linkage, normalization without hard core, event nesting, histogram integral, and statistical agreement of guided and plain estimates with hard core. `validation_cpu.txt` is the result from the supplied build. A small CPU run covered 177 pairs, and the plotting, kinetics and resume paths were tested. A separate small DP29+y4 CPU pilot (16 islands x1024 particles, 24 trials) found 0 strict hits in plain and 49 particles in guided sampling from 10 islands; neither constitutes a converged probability. Actual CuPy GPU execution of V2 must be checked on WSL; V1 GPU execution was confirmed by the user.

This is a null model of free-chain preorganization; the physical potential is provisional. Reliable inference requires calibrated torsion PMFs, NAC criteria from QM/MM, adequate sampling for long chains, and sensitivity to nonlocal exclusions and tail length. Cross-enzyme activities can differ for other reasons. Do not interpret MC probabilities or interpolated kinetics as experimental PeOpgD2 barriers.
