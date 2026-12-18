#!/usr/bin/env python3
"""Restartable single-stage RESP from validated V3 checkpoints. No SCF or Molden export."""
import argparse,csv,json,os,time,hashlib,traceback,fcntl
from pathlib import Path
import numpy as np
from resp_fit import fit
STRENGTHS=(0.,.0001,.0005,.001)
FIELDS=('amber_index','resid','resname','atom','Z')
def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def writejson(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def writecsv(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r));t=p.with_name(p.name+f'.{os.getpid()}.tmp')
    with t.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(t,p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def discover(root,segments=None):
    rows=[];skips=[];seen=set()
    for seg in sorted(root.glob('[0-9][0-9]')):
        if segments and seg.name not in segments:continue
        for ch in sorted(seg.glob('[0-9]'*7+'_'+'[0-9]'*7)):
            if not (ch/'COMPLETE').is_file():continue
            for r in readcsv(ch/'relay_electronic.csv'):
                k=(seg.name,int(r['frame']));assert k not in seen,f'Duplicate frame {k}';seen.add(k)
                if int(r['segment'])!=int(seg.name):raise ValueError(f'Segment mismatch {k}')
                spec=dict(segment=seg.name,frame=k[1],nc_time_ps=float(r['nc_time_ps']),chunk=str(ch.resolve()),population_file=r['population_file'],scf_status=r['scf_status'],energy_Eh=float(r['energy_Eh']))
                if r['scf_status']!='converged':skips.append({**spec,'reason':'not strictly converged'});continue
                if not (ch/'wavefunctions'/r['population_file']).is_file():raise FileNotFoundError(f'Missing checkpoint {k}')
                rows.append(spec)
    return rows,skips

def prepare(a):
    import pyscf,advanced
    rows,skips=discover(a.results,a.segments)
    if not rows:raise SystemExit('No strict frames found')
    if a.pilot:
        wanted={('01',1),('06',106),('07',125)};rows=[r for r in rows if (r['segment'],r['frame']) in wanted];assert len(rows)==3
    cfg=dict(points=a.points,strengths=list(STRENGTHS),b=.1,pyscf=pyscf.__version__,advanced_sha=sha(Path(advanced.__file__)),fit_sha=sha(Path(__file__).with_name('resp_fit.py')),runner_sha=sha(Path(__file__)))
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True); cp=out/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=cfg:raise SystemExit('Protocol changed; use a different --out')
    writejson(cp,cfg); manifest={'config':cfg,'frames':rows,'excluded':skips,'tasks':[rows[i:i+a.chunk] for i in range(0,len(rows),a.chunk)]}
    mp=out/a.manifest
    if mp.exists():
        if json.loads(mp.read_text())!=manifest:raise SystemExit('Manifest differs; choose a NEW --manifest name (same --out reuses caches)')
    else:writejson(mp,manifest)
    print(f'{len(rows)} strict frames, {len(skips)} excluded, {len(manifest["tasks"])} tasks; {mp}')

def compute(spec,points,tag):
    from pyscf import gto,df,lib
    from advanced import shell_points
    from scipy.spatial.distance import cdist
    t=time.perf_counter();ch=Path(spec['chunk']);n=spec['population_file'];mapping=readcsv(ch/'atom_mapping.csv')
    with np.load(ch/'wavefunctions'/n,allow_pickle=False) as w:
        mol=gto.loads(w['mol_json'].item());dm=np.asarray(w['dm']);energy=float(w['energy_Eh']);embedding=str(w['embedding_status'].item());assert bool(w['scf_converged'])
    if mol._ecpbas.size==0:mol._ecpbas=np.empty((0,8),dtype=np.int32)
    z=mol.atom_charges(); xyz=mol.atom_coords(unit='Angstrom')
    if (mol.natm,mol.nelectron,mol.charge,mol.spin,mol.nao_nr())!=(113,436,-1,0,1051):raise ValueError('Unexpected QM region')
    if embedding!='mm_mol_coordinates_and_charges':raise ValueError(f'Unexpected embedding {embedding}')
    if abs(energy-spec['energy_Eh'])>1e-10:raise ValueError('Checkpoint energy mismatch')
    if len(mapping)!=113 or any(int(r['qm_index_assumed_1based'])!=i or int(r['Z'])!=int(zi) for i,(r,zi) in enumerate(zip(mapping,z),1)):raise ValueError('Mapping mismatch')
    if dm.shape!=(1051,1051) or not np.isfinite(dm).all() or not np.allclose(dm,dm.T,atol=1e-9,rtol=0):raise ValueError('Invalid density matrix')
    with np.load(ch/'capture'/n,allow_pickle=False) as base:
        if not np.allclose(xyz,base['coords_A'],atol=1e-8,rtol=0) or not np.array_equal(z,base['Z']) or abs(energy-float(base['energy_Eh']))>1e-10 or not bool(base['scf_converged']):raise ValueError('Capture identity mismatch')
    err=float(np.trace(dm@mol.intor_symmetric('int1e_ovlp'))-436)
    if abs(err)>1e-5:raise ValueError('Density trace error')
    pts=shell_points(xyz,z,points)/lib.param.BOHR;A=1/cdist(pts,mol.atom_coords());v=A@z;p=lib.pack_tril(dm+dm.T-np.diag(np.diag(dm)))
    for lo in range(0,len(pts),64):
        hi=min(lo+64,len(pts));ints=df.incore.aux_e2(mol,gto.fakemol_for_charges(pts[lo:hi]),aosym='s2ij')
        if ints.shape!=(len(p),hi-lo):raise ValueError('ESP integral shape mismatch')
        v[lo:hi]-=p@ints
    if not np.isfinite(v).all():raise ValueError('Nonfinite ESP')
    fits=[];charges={}
    for a in STRENGTHS:
        q,d=fit(A,v,-1,z,a)
        if d['projected_gradient_max']>=1e-10 or d['rrms']>=.2 or d['condition']>=1e5:raise ValueError(f'Fit quality failed: {d}')
        name='esp' if a==0 else f'resp_a{a:g}';charges[name]=q.tolist();fits.append(d)
    ref=ch/('advanced_'+tag)/(Path(n).stem+'.json');diff=None;refstatus='unavailable'
    if ref.is_file():
        old=json.loads(ref.read_text()); qold=old.get('q',{}).get('esp')
        if qold is not None and old.get('diag',{}).get('esp_directions_per_shell')==points:
            diff=float(np.max(np.abs(np.asarray(qold)-charges['esp'])));refstatus='matched'
            if not np.isfinite(diff) or diff>1e-6:raise ValueError(f'V3 ESP mismatch: {diff}')
        else:refstatus='missing_esp_or_different_grid'
    return dict(spec=spec,status='PASS',grid_points=len(pts),density_error=err,esp_reference_status=refstatus,esp_max_abs_diff=diff,seconds=time.perf_counter()-t,fits=fits,charges=charges,mapping=mapping)

def run(a):
    import pyscf,advanced
    m=json.loads((a.out/a.manifest).read_text());cfg=m['config']
    assert cfg==json.loads((a.out/'config.json').read_text())
    assert cfg['pyscf']==pyscf.__version__ and cfg['advanced_sha']==sha(Path(advanced.__file__)) and cfg['runner_sha']==sha(Path(__file__)) and cfg['fit_sha']==sha(Path(__file__).with_name('resp_fit.py')),'Protocol changed'
    if not 1<=a.task<=len(m['tasks']):raise SystemExit('Invalid task index')
    failures=0
    for s in m['tasks'][a.task-1]:
        path=a.out/'frames'/s['segment']/f'{s["frame"]:07d}.json';path.parent.mkdir(parents=True,exist_ok=True)
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.exists():
                prev=json.loads(path.read_text())
                if prev.get('status')=='PASS' and prev.get('spec')==s:print('SKIP',s['segment'],s['frame'],flush=True);continue
            try:
                res=compute(s,cfg['points'],a.esp_tag);writejson(path,res);print('PASS',s['segment'],s['frame'],f'{res["seconds"]:.2f} s',res['esp_reference_status'],flush=True)
            except Exception as e:
                failures+=1;writejson(path,dict(spec=s,status='FAIL',error=str(e),traceback=traceback.format_exc()));print('FAIL',s['segment'],s['frame'],repr(e),flush=True)
    if failures:raise SystemExit(2)

def merge(a):
    m=json.loads((a.out/a.manifest).read_text()); atoms=[];quality=[];coverage=[]
    for s in m['frames']:
        key={k:s[k] for k in ('segment','frame','nc_time_ps','scf_status')};p=a.out/'frames'/s['segment']/f'{s["frame"]:07d}.json'
        d=json.loads(p.read_text()) if p.is_file() else {};status=d.get('status','MISSING') if d.get('spec')==s else 'MISSING_OR_STALE';coverage.append({**key,'status':status,'error':d.get('error','')})
        if status!='PASS':continue
        assert len(d['mapping'])==113
        for i,r in enumerate(d['mapping']):atoms.append({**key,'qm_index':i+1,**{k:r[k] for k in FIELDS},**{k:q[i] for k,q in d['charges'].items()}})
        for f in d['fits']:quality.append({**key,**{k:d[k] for k in ('grid_points','density_error','esp_reference_status','esp_max_abs_diff','seconds')},**f})
    for s in m['excluded']:coverage.append({**{k:s[k] for k in ('segment','frame','nc_time_ps','scf_status')},'status':'EXCLUDED_NONSTRICT','error':s['reason']})
    writecsv(a.out/'RESP_COVERAGE.csv',coverage);writecsv(a.out/'RESP_ATOMIC.csv',atoms);writecsv(a.out/'RESP_QUALITY.csv',quality)
    n=len(atoms)//113;print(f'Validated {n}/{len(m["frames"])} strict frames; {len(atoms)} atomic rows; {len(m["excluded"])} excluded')
    if n!=len(m['frames']) and not a.allow_partial:raise SystemExit(2)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    for name in ('prepare','run','merge'):
        q=sub.add_parser(name);q.add_argument('--out',type=Path,default=Path('results_resp_v1'));q.add_argument('--manifest',default='manifest.json')
        if name=='prepare':q.add_argument('--results',type=Path,default=Path('results_production_v3'));q.add_argument('--segments',nargs='+');q.add_argument('--chunk',type=int,default=50);q.add_argument('--points',type=int,default=48);q.add_argument('--pilot',action='store_true')
        elif name=='run':q.add_argument('--task',type=int,required=True);q.add_argument('--esp-tag',default='standard_v3fix')
        else:q.add_argument('--allow-partial',action='store_true')
    a=p.parse_args();
    if a.cmd=='prepare' and (a.chunk<1 or a.points<16):p.error('Invalid chunk or grid')
    {'prepare':prepare,'run':run,'merge':merge}[a.cmd](a)
if __name__=='__main__':main()
