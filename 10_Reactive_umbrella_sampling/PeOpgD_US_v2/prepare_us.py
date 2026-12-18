#!/usr/bin/env python3
"""Prepare fixed 3D umbrellas from geometrically validated MTD snapshots."""
import argparse, csv, hashlib, json, re, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from io import StringIO

PAIRS=[(5475,5476),(5476,7985),(7985,7986),(7986,8414),
       (8418,8419),(8414,8415),(8415,9323),(7998,7999),(7999,4104)]
# Additional H atoms in the proton wire, for detecting hydronium seeds.
WIRE_H=[8415,9324,9325,9111,9112,7999,5476,8419]
WIRE_O=[9323,9110]
SHIFTS=np.array(np.meshgrid(*[[-1,0,1]]*3)).reshape(3,-1).T

def box(L,A):
    a,b,c=L; al,be,ga=np.deg2rad(A)
    x=c*np.cos(be); y=c*(np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga)
    return np.array([[a,0,0],[b*np.cos(ga),b*np.sin(ga),0],[x,y,np.sqrt(c*c-x*x-y*y)]])

def dist(v,B):
    f=v@np.linalg.inv(B); f-=np.rint(f)
    return np.sqrt(np.min(np.sum(((f[...,None,:]+SHIFTS)@B)**2,axis=-1),axis=-1))

def colvar(p, require_monotonic=True):
    fields=None; rows=[]
    for l in p.read_text().splitlines():
        if l.startswith('#! FIELDS '):
            f=l.split()[2:]
            if fields is not None and f!=fields: raise ValueError(f'Changed columns: {p}')
            fields=f
        elif l.strip() and not l.startswith('#'):
            if fields is None or len(l.split())!=len(fields): raise ValueError(f'Incomplete row: {p}')
            rows.append([float(x) for x in l.split()])
    d=np.array(rows)
    if len(d)<2 or not np.isfinite(d).all() or (require_monotonic and np.any(np.diff(d[:,0])<=0)):
        raise ValueError(f'Nonmonotonic/invalid COLVAR {p}; use a completed, single local-time block.')
    return dict(zip(fields,d.T))

PATH_LAMBDA=781.405711
PATH_LENGTH=4.342697121

def reference_nodes(ref):
    # FUNCPATHGENERAL without COLUMNS ignores the first (time/index) column.
    try:
        a=np.loadtxt(StringIO(ref.decode()),ndmin=2)
    except Exception as exc:
        raise ValueError("Cannot parse PATH_3CV_REFERENCE.dat as a numeric PLUMED reference") from exc
    if a.shape!=(81,4) or not np.isfinite(a).all():
        raise ValueError(f"Expected 81 rows and 4 columns (index/time,cv1,d3,d4); found {a.shape}")
    return a[:,1:]

def path_coordinates(x,nodes):
    x=np.asarray(x,float).reshape(-1,3)
    out_s=[]; out_z=[]
    for chunk in np.array_split(x,max(1,(len(x)+4095)//4096)):
        exponent=-PATH_LAMBDA*np.sum((chunk[:,None,:]-nodes[None,:,:])**2,axis=2)
        log_norm=logsumexp(exponent,axis=1)
        weights=np.exp(exponent-log_norm[:,None])
        # PLUMED path.s is 1-based; spath = (path.s-1)*L/80.
        out_s.append((weights@np.arange(81))*PATH_LENGTH/80.)
        out_z.append(-log_norm/PATH_LAMBDA)
    return np.concatenate(out_s),np.concatenate(out_z)

def check_path_against_colvar(cv,nodes,seg):
    # Compare CV tuples from the SAME COLVAR row; no NC timestamp matching.
    x=np.column_stack([cv[k] for k in ('cv1','d3','d4')])
    sp,z=path_coordinates(x,nodes)
    e_s=float(np.max(abs(sp-cv['spath'])))
    e_z=float(np.max(abs(z-cv['path.z'])))
    if e_s>.002 or e_z>2e-5:
        raise ValueError(f'{seg}: direct PLUMED-path validation failed: max |delta spath|={e_s:.6g} A, max |delta z|={e_z:.6g} A^2. Check reference and PLUMED definitions.')
    print(f'{seg}: path validation against COLVAR PASS; max errors spath={e_s:.3g} A, z={e_z:.3g} A^2',flush=True)
    return e_s,e_z

def choose_nc(d):
    candidates=[p for p in d.glob('*.nc') if p.is_file()]
    pref=[p for p in candidates if 'QMMM' in p.name and ('PBMTD' in p.name or 'WT01' in p.name)]
    if len(pref)==1:return pref[0]
    if len(candidates)==1:return candidates[0]
    raise ValueError(f'{d}: ambiguous/missing trajectory: {candidates}; specify --nc SEG=FILE')

def read_segment(d,nc,ref):
    print(f'{d.name}: reading {nc.name}',flush=True)
    cv=colvar(d/f'COLVAR_PBMTD_{d.name}',require_monotonic=False)
    pl=(d/'plumed.dat').read_text()
    for key,(i,j) in zip(('d1','d2','d3','d4'),PAIRS):
        if not re.search(rf'(?m)^\s*{key}:\s*DISTANCE\s+ATOMS={i},{j}(?:\s|$)',pl):
            raise ValueError(f'{d}: changed CV definition {key}')
    if not np.allclose(cv['cv1'],cv['d1']-cv['d2'],atol=3e-6,rtol=0): raise ValueError(f'{d}: inconsistent CV1')
    if (d/'PATH_3CV_REFERENCE.dat').exists() and (d/'PATH_3CV_REFERENCE.dat').read_bytes()!=ref:
        raise ValueError(f'{d}: path reference changed')
    if not all(s in pl for s in ('LAMBDA=781.405711','4.342697121','LENGTH=A','ARG=cv1,d3,d4','COEFFICIENTS=1.0,1.0,1.0')):
        raise ValueError(f'{d}: path parameters changed; review before combining')
    nodes=reference_nodes(ref)
    validation_s,validation_z=check_path_against_colvar(cv,nodes,d.name)
    geom=[]; hydration=[]
    # mmap avoids reading entire solvated trajectory into RAM.
    with netcdf_file(str(nc),'r',mmap=True) as f:
        v=f.variables
        t=np.array(v['time'][:],float,copy=True)
        if len(t)<2 or np.any(np.diff(t)<=0): raise ValueError(f'{nc}: invalid NC times')
        for i in range(len(t)):
            x=np.array(v['coordinates'][i],float,copy=True)
            B=box(v['cell_lengths'][i],v['cell_angles'][i])
            g=dist(np.array([x[a-1]-x[b-1] for a,b in PAIRS]),B)
            dh=dist(x[np.array(WIRE_O)-1,None,:]-x[np.array(WIRE_H)-1,:][None,:,:],B)
            # H within 1.25 A of water (geometric screen, shared H flag possible).
            hydration.append(np.sum(dh<=1.25,axis=1))
            geom.append(g)
        del v
    g=np.asarray(geom); h=np.asarray(hydration)
    x=np.column_stack([g[:,0]-g[:,1],g[:,2],g[:,3]])
    sp,z=path_coordinates(x,nodes)
    print(f'{d.name}: {len(t)} actual NC frames, spath range {min(sp):.3f}–{max(sp):.3f} A; no time alignment required',flush=True)
    out=[]
    for i in range(len(t)):
        r=dict(segment=d.name,frame=i+1,nc=str(nc),time_ps=float(t[i]),elapsed_from_first_saved_ps=float(t[i]-t[0]),
               spath=float(sp[i]),path_z=float(z[i]),cv1=float(g[i,0]-g[i,1]),d3=float(g[i,2]),d4=float(g[i,3]),
               d1=float(g[i,0]),d2=float(g[i,1]),spectator_OH=float(g[i,4]),q6=float(g[i,5]-g[i,6]),qasp=float(g[i,7]-g[i,8]),
               Ow1_H=int(h[i,0]),Ow2_H=int(h[i,1]),path_source='NC_geometry',colvar_max_spath_error_A=validation_s,colvar_max_z_error_A2=validation_z)
        r['eligible']=int(r['spectator_OH']<=1.30 and r['path_z']<=.20)
        r['hydronium']=int(max(h[i])>=3)
        out.append(r)
    return out

def plan(rows,n,smin,smax,k,bandwidth):
    x=np.array([[r[c] for c in ('cv1','d3','d4')] for r in rows]); s=np.array([r['spath'] for r in rows])
    eligible=np.array([r['eligible'] for r in rows],bool)
    hydro=np.array([r['hydronium'] for r in rows],bool)
    grid=np.linspace(smin,smax,n); centers=[]; counts=[]
    for q in grid:
        nearby=eligible & (abs(s-q)<=2*bandwidth)
        if nearby.sum()<3: raise ValueError(f'Only {nearby.sum()} eligible saved frames near spath={q:.3f}; no extrapolation. Adjust range/bandwidth or supply more samples.')
        w=np.exp(-.5*((s[nearby]-q)/bandwidth)**2)
        centers.append(np.average(x[nearby],axis=0,weights=w)); counts.append(int(nearby.sum()))
    centers=np.array(centers)
    E=.5*k*np.sum((centers[:,None,:]-x[None,:,:])**2,axis=2)
    # Distinct real snapshots, preferred non-hydronium when comparably close.
    score=E+2*hydro[None,:]
    score[:,~eligible]=1e9
    score[abs(grid[:,None]-s[None,:])>max(.35,3*bandwidth)]=1e9
    ii,jj=linear_sum_assignment(score)
    if len(ii)!=n or np.any(score[ii,jj]>=1e8): raise ValueError('Cannot find distinct nearby eligible seeds for every umbrella')
    result=[]
    for i,j in zip(ii,jj):
        r=rows[j].copy()
        r.update(window=f'{i+1:02d}',target_spath=float(grid[i]),center_cv1=float(centers[i,0]),center_d3=float(centers[i,1]),center_d4=float(centers[i,2]),
                 kappa=k,seed_bias_kcal=float(E[i,j]),n_local=counts[i],neighbor_step_A=float(np.linalg.norm(centers[i]-centers[i-1])) if i else 0.)
        result.append(r)
    return result

def writecsv(p,r):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r)

def input_qmmm(p,ps):
    text=p.read_text()
    # Use a fresh 300 K velocity draw, because NC snapshots typically lack velocities.
    def setkey(m,key,val):
        pattern=rf'(?im)(?<![\w]){key}\s*=\s*[^,\n/]+'
        if re.search(pattern,m):return re.sub(pattern,f'{key}={val}',m)
        return m+'\n  '+key+'='+str(val)+','
    a=re.search(r'(?is)&cntrl\b(.*?)(?=\n\s*/)',text)
    if not a:raise ValueError('Cannot find &cntrl in qmmm.in')
    b=a.group(1)
    for key,val in dict(imin=0,irest=0,ntx=1,nstlim=round(ps/0.001),dt=.001,ntpr=100,ntwx=50,ntwr=500,ioutfm=1,ntt=3,tempi=300.,temp0=300.,ig=-1,plumed=1,plumedfile="'plumed.dat'").items():
        b=setkey(b,key,val)
    return text[:a.start(1)]+b+text[a.end(1):]

def plumed_input(p,r,keep_path_wall):
    lines=[]
    for l in p.read_text().splitlines():
        s=l.strip()
        if not s or s.startswith('#'):continue
        if re.search(r'\b(PBMETAD|METAD|OPES_METAD\w*|PRINT|FLUSH|RESTART)\b',s):continue
        # Common chemical guardrails retained, old path wall optional.
        if not keep_path_wall and re.match(r'wall_(z|s_lo|s_hi):',s):continue
        if s.endswith('...') or s.startswith('...'):raise ValueError('Multiline PLUMED action; inspect template')
        lines.append(l)
    lines += [f"us: RESTRAINT ARG=cv1,d3,d4 AT={r['center_cv1']:.8f},{r['center_d3']:.8f},{r['center_d4']:.8f} KAPPA="+','.join([str(r['kappa'])]*3)]
    # Explicit relay diagnostic distances (no added bias).
    for name,a,b in [('ow1_h_w2a',9323,9111),('ow1_h_w2b',9323,9112),('ow2_h_w1a',9110,9324),('ow2_h_w1b',9110,9325),('ow2_h_relay',9110,7999),('ow1_h_relay',9323,7999),('ow1_h6',9323,8415),('ow2_h6',9110,8415)]:
        lines.append(f'{name}: DISTANCE ATOMS={a},{b}')
    labels=[re.match(r'\s*(\w+):\s+(UPPER|LOWER)_WALLS',l) for l in lines]
    walls=[m.group(1)+'.bias' for m in labels if m]
    lines+=['PRINT ARG='+','.join(['cv1','d3','d4','spath','path.z','d1','d2','q6','qasp','cv3new','d5','d6','d11','d12','d_O4_H4O_0GB','puck.phi','puck.theta','d_alt','ow1_h_w2a','ow1_h_w2b','ow2_h_w1a','ow2_h_w1b','ow2_h_relay','ow1_h_relay','ow1_h6','ow2_h6','us.bias']+walls)+' STRIDE=10 FILE=COLVAR_US','FLUSH STRIDE=100']
    return '\n'.join(lines)+'\n'

def extract(r,top,out,cpptraj):
    inp=f"parm {top}\ntrajin {r['nc']} {r['frame']} {r['frame']} 1\ntrajout {out} restart novelocity notime\nrun\nquit\n"
    result=subprocess.run([cpptraj],input=inp,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    out.with_suffix('.cpptraj.log').write_text(result.stdout)
    if not out.is_file():
        variants=list(out.parent.glob(out.name+'.[0-9]*'))+list(out.parent.glob(out.stem+'.[0-9]*'+out.suffix))
        if len(variants)==1:variants[0].rename(out)
    if result.returncode or not out.is_file():raise RuntimeError(f'cpptraj failed: {out}; inspect log')
    # Verify actual extracted coordinates independently, including periodic box.
    # Read AMBER ASCII restart directly, without ParmEd.
    lines = out.read_text().splitlines()
    natom = int(lines[1].split()[0])

    values = []
    for line in lines[2:]:
        for i in range(0, len(line), 12):
            field = line[i:i+12].strip()
            if field:
                values.append(float(field.replace('D', 'E')))

    values = np.asarray(values, dtype=float)
    ncoord = 3*natom

    if len(values) != ncoord + 6:
        raise RuntimeError(
            f'Unexpected restart size in {out}: '
            f'{len(values)} values; expected {ncoord+6}'
        )

    xx = values[:ncoord].reshape(natom, 3)
    cell = values[ncoord:]
    B = box(cell[:3], cell[3:])
    g=dist(np.array([xx[a-1]-xx[b-1] for a,b in PAIRS[:4]]),B)
    expected=[r[k] for k in ('d1','d2','d3','d4')]
    if np.max(abs(g-expected))>1e-4:raise RuntimeError(f'Extracted restart does not match selected geometry {out}')
    # Validate all coordinates against source frame, no atom deletion or reordering.
    with netcdf_file(r['nc'],'r',mmap=True) as f:
        original=np.array(f.variables['coordinates'][r['frame']-1],float,copy=True)
    if xx.shape!=original.shape or np.max(abs(xx-original))>1e-4:raise RuntimeError(f'Coordinate mismatch {out}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());p.add_argument('--template',default='10')
    p.add_argument('--out',default='US');p.add_argument('--windows',type=int,default=20)
    p.add_argument('--smin',type=float,default=.10);p.add_argument('--smax',type=float,default=3.20)
    p.add_argument('--kappa',type=float,default=60.);p.add_argument('--bandwidth',type=float,default=.12)
    p.add_argument('--ps',type=float,default=10.);p.add_argument('--nc',action='append',default=[])
    p.add_argument('--cpptraj',default='/software/amber22/bin/cpptraj');p.add_argument('--plan-only',action='store_true')
    p.add_argument('--keep-path-wall',action='store_true',help='Retain original common path walls (otherwise remove; chemical walls retained)')
    a=p.parse_args(); root=a.root.resolve(); tmpl=root/a.template; dest=root/a.out
    if dest.exists():raise SystemExit(f'{dest} already exists; choose --out or move old folder first.')
    if not (a.windows>=2 and 0<=a.smin<a.smax<=4.343 and a.kappa>0 and a.bandwidth>0 and a.ps>0):p.error('invalid range or parameters')
    ref=(tmpl/'PATH_3CV_REFERENCE.dat').read_bytes()
    top=tmpl/'system.prmtop'; th=hashlib.sha256(top.read_bytes()).digest()
    overrides=dict(v.split('=',1) for v in a.nc)
    rows=[]
    for i in range(1,11):
        seg=f'{i:02d}'; d=root/seg
        if hashlib.sha256((d/'system.prmtop').read_bytes()).digest()!=th:raise ValueError(f'{d}: topology differs, inspect atom ordering first')
        nc=Path(overrides[seg]).resolve() if seg in overrides else choose_nc(d)
        rows+=read_segment(d,nc,ref)
    r=plan(rows,a.windows,a.smin,a.smax,a.kappa,a.bandwidth)
    staging=Path(tempfile.mkdtemp(prefix=f'.{dest.name}_',dir=root))
    try:
        writecsv(staging/'all_candidates.csv',rows);writecsv(staging/'windows.csv',r)
        (staging/'settings.json').write_text(json.dumps(vars(a),default=str,indent=2))
        print('WIN  s_target    CV1      d3      d4  SEG FRAME   seed_kcal  step_A  H3O')
        for w in r:
            print(f"{w['window']} {w['target_spath']:9.3f} {w['center_cv1']:7.3f} {w['center_d3']:7.3f} {w['center_d4']:7.3f}  {w['segment']} {w['frame']:5d} {w['seed_bias_kcal']:9.3f} {w['neighbor_step_A']:7.3f}  {w['hydronium']}")
        if any(w['seed_bias_kcal']>3 for w in r):print('WARNING: seed strain >3 kcal/mol in one or more windows; inspect before submission.')
        if any(w['neighbor_step_A']>.25 for w in r):print('WARNING: neighboring centers >0.25 A; check overlap and consider extra windows.')
        if any(w['hydronium'] for w in r):print('WARNING: selected seed has >=3 nearby wire H at water; inspect protonation before submission.')
        if not a.plan_only:
            shutil.copy2(Path(__file__).with_name('submit_us.sh'), staging/'submit_us.sh')
            for w in r:
                sub=staging/w['window'];sub.mkdir()
                shutil.copy2(top,sub/'system.prmtop')
                shutil.copy2(tmpl/'run.sbatch',sub/'run.sbatch')
                shutil.copy2(tmpl/'PATH_3CV_REFERENCE.dat',sub/'PATH_3CV_REFERENCE.dat')
                (sub/'qmmm.in').write_text(input_qmmm(tmpl/'qmmm.in',a.ps))
                (sub/'plumed.dat').write_text(plumed_input(tmpl/'plumed.dat',w,a.keep_path_wall))
                extract(w,top,sub/'start.rst7',a.cpptraj)
                (sub/'seed.json').write_text(json.dumps(w,indent=2))
        staging.rename(dest)
    except BaseException:
        print(f'Partial preparation kept for diagnostics: {staging}')
        raise
    print(f'Prepared {dest}; plan_only={a.plan_only}. No jobs submitted.')
if __name__=='__main__':main()
