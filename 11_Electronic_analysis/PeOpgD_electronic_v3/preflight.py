"""Read-only source inventory. Explicit mapping required when multiple NCs exist."""
import argparse,os
from pathlib import Path
from scipy.io import netcdf_file
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(os.environ.get('MTD_ROOT','/home/santi/PeOpgD/newqmmm/OPES_1D/MTD_WT')));a=p.parse_args()
mapping={};mp=Path('trajectories.tsv')
if mp.exists():
    for line in mp.read_text().splitlines():
        if not line.strip():continue
        s,n=line.split('\t');
        if s in mapping:raise SystemExit(f'Duplicate mapping {s}')
        mapping[s]=n
print('SEG   FRAMES  FIRST_PS    LAST_PS     TRAJECTORY');total=0
for i in range(1,9):
    s=f'{i:02}';d=a.root/s
    for name in ('qmmm.in','system.prmtop','start.rst7','plumed.dat'):
        if not (d/name).is_file():raise SystemExit(f'Missing {d/name}')
    if mp.exists():
        if s not in mapping:raise SystemExit(f'Missing TSV entry for {s}')
        nc=d/mapping[s]
    else:
        ff=sorted(d.glob('*.nc'))
        if len(ff)!=1:raise SystemExit(f'{s}: specify a single trajectory in trajectories.tsv; candidates: {ff}')
        nc=ff[0]
    with netcdf_file(str(nc),'r',mmap=True) as f:
        n=f.variables['coordinates'].shape[0];t0=float(f.variables['time'][0]);t1=float(f.variables['time'][-1]);total+=n
    print(f'{s} {n:9} {t0:9.3f} {t1:10.3f} {nc}')
print('TOTAL',total)
print('Nominal checkpoint storage at 1051 AOs / 218 occupied orbitals:',round(total*8*(1051**2+1051*218)/1e9,2),'GB (before extra files).')
