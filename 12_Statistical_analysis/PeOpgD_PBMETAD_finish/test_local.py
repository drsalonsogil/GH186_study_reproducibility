"""Synthetic filesystem and manifest test. No production files or jobs touched."""
import os, tempfile, subprocess, sys, json, csv
from pathlib import Path
from scipy.io import netcdf_file
HERE=Path(__file__).resolve().parent
SCRIPT=HERE/'pbmetad_finish.py'
with tempfile.TemporaryDirectory() as t:
    b=Path(t); root=b/'PeOpgD_electronic_v3'; root.mkdir()
    def run(*a,check=True):
        return subprocess.run([sys.executable,str(SCRIPT),*a],cwd=root,text=True,capture_output=True,check=check)
    for i in range(1,11):
        seg=f'{i:02}';d=b/seg;d.mkdir()
        with netcdf_file(str(d/'test.nc'),'w') as f:
            f.createDimension('frame',2);f.createDimension('atom',1);f.createDimension('spatial',3)
            f.createVariable('time','f',('frame',))[:]=[.1,.2]
            f.createVariable('coordinates','f',('frame','atom','spatial'))[:]=0
        if i>8:continue
        ch=root/'results_production_v3'/seg/'0000001_0000002'
        (ch/'wavefunctions').mkdir(parents=True)
        for k in (1,2):(ch/'wavefunctions'/f'{k}.npz').touch()
        (ch/'COMPLETE').write_text('2')
        p=d/'test.nc';(ch.parent/'provenance.txt').write_text(f'{p}\n{p.stat().st_size} {int(p.stat().st_mtime)}\n')
        with (ch/'relay_electronic.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['segment','frame','population_file','nc_time_ps','scf_status','energy_Eh'])
            w.writerow([seg,1,'1.npz',.1,'converged',-1])
            w.writerow([seg,2,'2.npz',.2,'provisional_nonconverged' if i==2 else 'converged',-1])
    out=run('audit').stdout;assert '4 SCF frames missing' in out
    # minimal exact input strings from installed launcher
    (root/'run_relay.sbatch').write_text('#!/bin/bash\n#SBATCH --array=1-8%8\n[[ "$SEG" =~ ^0[1-8]$ ]] || exit 2\nsha256sum "$ROOT/run_relay.sbatch"\n')
    run('prepare-gpu'); assert '^(09|10)$' in (root/'run_relay_0910.sbatch').read_text()
    assert '^0[1-8]$' in (root/'run_relay.sbatch').read_text()
    run('prepare-aim','--segments','01','02','--name','pilot')
    assert (root/'pilot_all.txt').read_text().split()==['01_001','01_002','02_001']
    assert (root/'pilot_excluded_nonstrict.txt').read_text().split()==['02_002']
    assert run('prepare-aim','--name','all',check=False).returncode!=0
    run('prepare-aim','--segments','01','02','--name','pilot')
    # A missing strict wavefunction is detected before scheduling.
    (root/'results_production_v3/01/0000001_0000002/wavefunctions/1.npz').unlink()
    assert run('prepare-aim','--segments','01','--name','missing',check=False).returncode!=0
    print('PASS: source census, launcher copy, strict-only AIM manifest, idempotency, coverage and checkpoint rejection')
