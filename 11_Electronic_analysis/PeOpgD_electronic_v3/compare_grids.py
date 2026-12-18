"""Compare independent postprocessing grid settings for the same selected snapshots."""
import argparse,csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--tags',nargs=2,default=['standard','fine']);a=p.parse_args()
def read(t):
    out={}
    for f in a.results.glob(f'[0-9][0-9]/*/advanced_{t}/atoms.csv'):
        if '.failed.' in str(f) or not (f.parent.parent/'COMPLETE').exists():continue
        with f.open() as h:
            for r in csv.DictReader(h):out[(r['segment'],r['frame'],r['qm_index'])]=r
    return out
b,c=map(read,a.tags);common=set(b)&set(c)
print('Matched atomic records',len(common))
if not common:raise SystemExit('No matching records')
for m in ('hirshfeld','cm5','iao','esp'):
    vals=[abs(float(b[k][m])-float(c[k][m])) for k in common if b[k].get(m) and c[k].get(m)]
    c1=[abs(float(b[k][m])-float(c[k][m])) for k in common if b[k].get(m) and c[k].get(m) and b[k]['amber_index']=='7986']
    if vals: print(m,'N',len(vals),'median',np.median(vals),'p95',np.percentile(vals,95),'max',max(vals),'C1 max',max(c1) if c1 else 'NA')
    else: print(m,'NO VALID VALUES')
