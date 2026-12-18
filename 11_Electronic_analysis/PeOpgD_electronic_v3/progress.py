import argparse,csv,os
from pathlib import Path
from scipy.io import netcdf_file
p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--tag',default='standard');a=p.parse_args()
print('SEG   EXPECTED  VALIDATED  ADVANCED  CHECKPOINTS')
for i in range(1,9):
    s=f'{i:02}';d=a.results/s;prov=d/'provenance.txt';exp='?';valid=advanced=cks=0
    if prov.exists():
        with netcdf_file(prov.read_text().splitlines()[0],'r',mmap=True) as n:exp=n.variables['coordinates'].shape[0]
        if 'smoke' in a.results.name:exp=min(exp,3)
    for ch in d.glob('[0-9]'*7+'_'+'[0-9]'*7):
        if (ch/'COMPLETE').exists():valid+=int((ch/'COMPLETE').read_text());cks+=len(list((ch/'wavefunctions').glob('*.npz')))
        if (ch/f'advanced_{a.tag}/frames.csv').exists():
            with (ch/f'advanced_{a.tag}/frames.csv').open() as f:advanced+=sum(1 for r in csv.DictReader(f) if r.get('advanced_errors')=='{}')
    print(f'{s:3} {str(exp):>9} {valid:10} {advanced:9} {cks:12}')
