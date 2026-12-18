# Presentation evidence — XccOpgD-mechanism (author-supplied)

Not an independent free-energy calculation. Values transcribed from slides; labels
are historical and must be reconciled with inputs. Do not equate PM6 and PBE QM
regions by name alone.

| Slide | Evidence |
|---|---|
| 2 | Classical MD: 80.6 ns mentioned, about 25 ns of stable protein/sugar RMSD before QM/MM; ff19SB and GLYCAM-06j; label 10,000 frames = 50 ns. |
| 3 | Starting QM/MM model: 107 atoms; PBE/def2-SVP; sugars -1, +1, +2 (7 atoms), -2 (10 atoms), -16, -15 (7 atoms); D291 and protonated D379 (CB-link atoms). Exact atom list, link count, charge and mapping require inputs. |
| 5 | Reactant QM/MM MD: O6 approaches C1 to about 3.2 Å, stable over about 1 ps according to slide; no restraint according to slide. Author identifies this system as NRC, not validated RC. |
| 6 | US PBE/def2-SVP small: barrier 32 kcal/mol, reaction free energy 9 kcal/mol. |
| 7 | US PBE/def2-SVP normal: barrier 30 kcal/mol, reaction free energy unspecified (x). |
| 8 | US PM6 normal: barrier 36 kcal/mol, reaction free energy 10 kcal/mol. |

Slides 6–8 show three pairwise projected PMFs (CV1/CV2, CV1/CV3, CV2/CV3).
They do not alone identify a unique 3D TS or a specific umbrella center.
Need exact CV definitions, centers, force constants, native units, temperatures,
equilibration/cutoffs, sampling intervals, overlap and original numeric grids
or analysis code. For conformational FES confirm the puckering variable,
periodicity and actual bias protocol (not necessarily umbrella sampling).

Figure PNG hashes (embedded slide image bytes; useful for exact file matches):
- slide2_2.png: `29a058b8b4e1eadda6ef947835e42287dd23a801ae8ed83444acb7d088820cc5`
- slide4_1.png: `c5dd4c9187fb36b75c34f236b386230d848c7f6d04fd95c10f9230c0e49905a2`
- slide5_1.png: `6e81ff1a61d247d79da6c2303f4a6d423f51d4f5f69cfdb2972225b07575e615`
- slide6_1.png: `59e92a6babbbc2eef959744b100882b34612a909c9d8ddebd16e9aa8704b640f`
- slide7_1.png: `8c8e4a358b6e92c83cd3dd6d4d943940a501399f3edadb42d5e5deff82506987`
- slide8_2.png: `44f842bb27daad9754388d7385013b533f8f3d9392b4d5a64e4d0dcabcd0c890`
