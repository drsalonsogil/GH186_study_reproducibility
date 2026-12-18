#!/usr/bin/env python3
"""One-frame PLUMED driver sanity check in a private temporary directory."""
import argparse, csv, shutil, tempfile, subprocess
from pathlib import Path
import numpy as np
from prepare_preorg import Top, read_rst
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('--plumed',default='plumed');a=p.parse_args()
src=a.directory.resolve();t=Top(src/'system.prmtop');x,B=read_rst(src/'start.rst7',t.n)
if shutil.which(a.plumed) is None:raise SystemExit('PLUMED executable not found. Load the same PLUMED environment as run.sbatch.')
with tempfile.TemporaryDirectory(prefix='check_preorg_') as tmp:
    d=Path(tmp)
    for name in ('plumed.dat','RC_reference.pdb','PATH_3CV_REFERENCE.dat'):shutil.copy2(src/name,d/name)
    with (d/'frame.xyz').open('w') as f:
        f.write(f'{t.n}\nUS04 reference\n')
        for i in range(1,t.n+1):
            f.write('X '+' '.join(f'{v:.8f}' for v in x[i])+'\n')
    # XYZ has no box metadata; pass the three lattice vectors explicitly.
    cmd=[a.plumed,'driver','--plumed','plumed.dat','--ixyz','frame.xyz','--length-units','A','--box',','.join(str(v) for v in B.ravel()),'--timestep','0.001']
    r=subprocess.run(cmd,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (src/'preorg_driver.log').write_text(r.stdout)
    if r.returncode:raise SystemExit('PLUMED driver failed; inspect preorg_driver.log')
    f=d/'COLVAR_PREORG'
    if not f.exists():raise SystemExit('Driver did not print COLVAR_PREORG; inspect log')
    lines=f.read_text().splitlines();fields=next(l for l in lines if l.startswith('#! FIELDS')).split()[2:]
    vals=[l for l in lines if l.strip() and not l.startswith('#')]
    row=dict(zip(fields,map(float,vals[-1].split())))
    print('Initial CVs: ',{k:row[k] for k in ('rmsd_rc','q_rc','q_attack','q_acid','q_relay_a','q_relay_b','q_aux_a','q_aux_b','d1','d2','d3','d4')})
    import json
    seed=json.loads((src/'seed.json').read_text())
    assert max(abs(row[k]-seed[k]) for k in ('d1','d2','d3','d4'))<.002,'Driver box/geometry mismatch'
    assert row['rmsd_rc']<.01,'RMSD of reference nonzero: check PBC/atom serials'
    assert all(0<=row[k]<=1.00001 for k in ('q_rc','q_attack','q_acid','q_relay_a','q_relay_b','q_aux_a','q_aux_b'))
    print('PASS: PLUMED parsed, correct seed geometry, zero reference RMSD, finite contact scores.')
