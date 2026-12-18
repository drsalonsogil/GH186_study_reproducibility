#!/usr/bin/env python3
"""Merge validated V2-style captures and V3 CPU properties by explicit frame/atom IDs."""
import argparse,csv,json,os,subprocess,sys
from pathlib import Path
from collections import Counter
from scipy.io import netcdf_file

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def key(r,atom=False):return (int(r['segment']),int(r['frame']))+((int(r['qm_index']),) if atom else ())
def index(rows,atom=False):
    out={}
    for r in rows:
        k=key(r,atom)
        if k in out:raise ValueError(f'Duplicate {k}')
        out[k]=r
    return out

def join(base,extra,atom=False):
    ix=index(extra,atom); baseix=index(base,atom)
    if set(ix)-set(baseix): raise ValueError('Advanced rows without base records')
    rows=[]
    for k,b in baseix.items():
        r=b.copy(); x=ix.get(k)
        if x:
            for field in set(b)&set(x):
                if b[field]!=x[field]:raise ValueError(f'Identity mismatch {k} {field}: {b[field]} != {x[field]}')
            r.update(x)
        r['advanced_available']=int(x is not None);rows.append(r)
    return sorted(rows,key=lambda r:key(r,atom))

def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--tag',default='standard');p.add_argument('--segments',nargs='+',default=[f'{i:02}' for i in range(1,9)]);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    subprocess.run([sys.executable,str(Path(__file__).with_name('merge.py')),str(a.results)],check=True)
    frames=read(a.results/'COMBINED.csv');atoms=read(a.results/'COMBINED_ATOMIC_CHARGES.csv');adv=[];aa=[];configs=[]
    for seg in a.segments:
        cfg=a.results/seg/f'post_{a.tag}_config.json'
        if cfg.exists():configs.append(json.loads(cfg.read_text()))
    if configs and any(c!=configs[0] for c in configs):raise ValueError('Advanced settings differ between segments')
    for d in sorted(a.results.glob('[0-9][0-9]/'+'[0-9]'*7+'_'+'[0-9]'*7)):
        if not (d/'COMPLETE').exists():continue
        f=d/f'advanced_{a.tag}'/'frames.csv';g=f.with_name('atoms.csv')
        if f.exists() and g.exists():adv.extend(read(f));aa.extend(read(g))
    # Base CSV has empty placeholders for Hirshfeld and CM5: replace them only in the extended file.
    for r in atoms:
        for k in ('hirshfeld','cm5'):
            if r.get(k,'')=='':r.pop(k,None)
    ff=join(frames,adv);qq=join(atoms,aa,True);counts=Counter(int(r['segment']) for r in ff);coverage=[];bad=False
    for s in a.segments:
        prov=a.results/s/'provenance.txt'; expected=None
        if prov.exists():
            nc=Path(prov.read_text().splitlines()[0]);
            with netcdf_file(str(nc),'r',mmap=True) as f:expected=f.variables['coordinates'].shape[0]
            # In smoke mode only three frames are intended.
            if 'smoke' in a.results.name:expected=min(3,expected)
        rows=[r for r in ff if int(r['segment'])==int(s)]; advanced=sum(int(r['advanced_available']) for r in rows)
        errors=sum(r.get('advanced_errors','{}')!='{}' for r in rows); provisional=sum(r['scf_status']!='converged' for r in rows)
        valid=(expected is not None and counts[int(s)]==expected and advanced==expected and not errors and {int(r['frame']) for r in rows}==set(range(1,expected+1)))
        bad|=not valid
        coverage.append(dict(segment=s,expected=expected,validated=counts[int(s)],advanced=advanced,advanced_errors=errors,scf_provisional=provisional,complete=valid))
    write(a.results/f'COMBINED_V3_{a.tag}.csv',ff);write(a.results/f'ATOMIC_V3_{a.tag}.csv',qq);write(a.results/f'COVERAGE_{a.tag}.csv',coverage)
    print(*coverage,sep='\n');print(f'{len(ff)} frames / {len(qq)} atom rows')
    if bad and not a.allow_partial:sys.exit('Incomplete or failed advanced analysis: see COVERAGE and advanced_errors; partial CSVs were retained')
if __name__=='__main__':main()
