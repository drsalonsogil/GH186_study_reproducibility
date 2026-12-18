# GlucanMC — exploratory beta-(1→2)-glucan closure model

## Scientific scope
The program estimates **conditional geometric closure populations of a free linear segment**, with DP 10–25 (inclusive). It does not simulate chemical bond formation, product equilibrium, protein binding, kinetics or enzyme activity. The chain runs from the nonreducing glucose (O6 nucleophile) to the reducing glucose (C1 donor). The reducing-end beta O1 is a geometrical proxy for the leaving-group direction of the extended substrate; the actual +1 glucose is absent. All pyranose rings are rigid beta-D-glucose chairs; the terminal O6 samples three discrete hydroxymethyl rotamers with configurable weights. Internal hydroxymethyl motions are omitted. No protein, explicit solvent, long-range attractions, electrostatics or ring puckering is included. Local hard steric screening omits the hydroxymethyl group; non-neighbor exclusion acts only between ring centers. Consequently a contact/NAC can still contain atom-level clashes. Treat this as a baseline, not a force-field simulation.

A glucose template was generated with RDKit ETKDG/MMFF94, selecting an all-equatorial chair. `model.npz` is ready to use. The geometry fixes C1–O–C2 at 115 degrees; bond lengths and the other angles are from the template. Each link is constructed with proper rigid rotations and explicitly validated dihedral geometry. The conventions are phi = O5(i)–C1(i)–O2(i+1)–C2(i+1); psi = C1(i)–O2(i+1)–C2(i+1)–C1(i+1); omega = O5–C5–C6–O6. All angles in degrees, distances in Å, energy in kcal/mol. Grid points from -180 to 175 degrees, 5-degree spacing, periodic.

The default local potential consists of three **illustrative** periodic wells. Their widths, offsets and anti-state energies were deliberately made broad enough to test the sampling algorithm, not fitted to experimental or GLYCAM data. Do not use this potential to claim an experimentally preferred DP. A numerical sophorose PMF can replace it without changing the sampling code. See below.

## WSL installation
Use an existing working CUDA12 CuPy environment (for example glucose-meta) or create an isolated Python environment. Check with `nvidia-smi` and `python -c 'import cupy as cp; print(cp.cuda.runtime.getDeviceCount()); print(cp.arange(5).sum())'`. Avoid installing multiple CuPy variants in one environment. If needed: `python -m pip install numpy matplotlib cupy-cuda12x`. RDKit is only required to regenerate the model: `python -m pip install rdkit`. No AMBER, PySCF or PLUMED required for the pilot.

## Commands
```
python glucan_mc.py --backend gpu --samples 10000 --batch 1024 --out smoke_gpu
python plot_results.py smoke_gpu
python glucan_mc.py --backend gpu --samples 200000 --batch 4096 --trials 24 --out pilot_seed1
python plot_results.py pilot_seed1
# Independent larger run if pilot works:
python glucan_mc.py --backend gpu --samples 2000000 --batch 4096 --trials 24 --seed 20261126 --out long_seed2
python plot_results.py long_seed2
```
`--samples` counts independent growth histories per DP (prefixes reused across DP, so estimates at different DP are correlated). `--trials` is the number of local Boltzmann proposals per growth step; `--batch` controls GPU memory and parallelism, not the statistical model. Reduce batch if GPU memory is insufficient. Run separate output directories. The program currently writes final results only after completion; no restart checkpoint. GPU execution has not been tested in the development environment. NumPy reference execution and plots were tested on CPU.

## Sampling
Each step draws K independent torsions from the discretized Boltzmann distribution (optionally with a fixed local clash filter). If m of K trial placements satisfy the non-neighbor hard core, take the first allowed trial (exchangeable order) and multiply the chain weight by m/K. A dead history retains zero weight. This is Rosenbluth/configurational-bias importance sampling, **not** uniform counting or a Metropolis trajectory. The ratio sum(w I_NAC)/sum(w) estimates the equilibrium probability under this effective model; the finite-sample ratio estimator is not exactly unbiased. Histories are independent within each DP, but across DP the common prefixes correlate estimates. ESS = sum(w)^2/sum(w^2); event ESS is the same expression restricted to hits. Weight degeneracy is expected at large DP. The program warns if global ESS <1000 or NAC-hit ESS <30; these are screening criteria, not proof of convergence. Zero hits do not imply a zero physical probability; free energy is reported NaN in this case. Approximate standard errors use the self-normalized importance-sampling delta method and are unreliable for rare hits or low ESS. Repeat independent seeds and compare before interpreting. If larger sampling still yields poor ESS, add a resampled particle growth method or an umbrella/pivot sampler. No unbiased dynamics or timescale is estimated.

## Closure definitions (all adjustable)
- Contact: 2.7 ≤ C1–O6 ≤ 4.0 Å.
- Strict NAC: contact plus O1–C1–O6 angle ≥145 degrees.
- Loose NAC: 2.7 ≤ C1–O6 ≤ 5.0 Å and angle ≥120 degrees.
These are geometric proxies, not a calibrated PeOpgD reactive basin. The default non-neighbor ring-center hard-core distance is 3.4 Å. Sensitivity testing (3.0–3.8 Å, alternative torsion potentials and NAC definitions) is essential.

## Files
- `populations.csv`: probability estimates, relative probabilities (max=1 for each observable), importance ESS and event ESS, approximate strict NAC SE, relative -RT log P for positive strict NAC hits, and mean/SD distance. `population_equal_DP_prior` normalizes strict NAC probabilities across DP under equal assumed DP abundance; it is not a product distribution.
- `distance_hist.csv`: weighted distance histogram; bins are 0.5 Å, distances >=50 Å are omitted (normalization remains total weight).
- `torsional_distribution.csv`: input FES and actual sampled local probabilities after filtering.
- `metadata.json`: all settings, model hash, external FES hash when supplied.
- `summary.png`, `distances.png`: generated by plot script. Open markers in relative panels are exploratory; filled markers meet the ESS screening criteria. Missing/zero hits are not evidence of inaccessible closure.

## Replace the provisional torsion potential
Supply a complete periodic 5-degree grid (5184 rows, no duplicate +180) in a CSV with exact header `phi_deg,psi_deg,F_kcal_mol`. Use heavy-atom conventions specified above; convert any H-based conventions and PLUMED radians/kJ/mol before use. An externally supplied FES must correspond to the chosen temperature. `inf` may denote inaccessible cells; missing cells or NaN are rejected. Example:
```
python glucan_mc.py --backend gpu --fes sophorose_fes.csv --samples 2000000 --out calibrated
```
The default local clash filter can be disabled with `--no-local-filter` to test sensitivity or avoid additional filtering of an external PMF. Rebuild grid with `python build_model.py --step 5 --out model.npz` if necessary.

## Development tests
CPU tests: 10,000 histories for DP10–25, 24 proposals/step; 1,000 no-core histories verified weights and ESS equal the sample count and strict NAC subset relationships. The illustrative 10k run had very low strict-event ESS, especially at long DP: it is a smoke test, not a population result. GPU backend is not yet validated on a physical GPU.
