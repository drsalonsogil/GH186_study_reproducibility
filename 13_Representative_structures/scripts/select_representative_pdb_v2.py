#!/usr/bin/env python3
"""Select actual saved PeOpgD frames nearest published mean distance vectors.
Run on HPC from MTD_WT (or pass --root). Requires numpy, scipy, parmed, cpptraj.
No SCF, no MD, and no edits to input trajectories. Outputs both full and clean PDBs.
"""
import argparse, csv, io, itertools, json, re, shutil, subprocess
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file
from scipy.special import logsumexp

DIST = ['d1','d2','d3','d4','d5','d6','d11','d12']
PAIRS = np.array([(5475,5476),(5476,7985),(7985,7986),(7986,8414),
                  (8414,8415),(8415,9323),(7998,7999),(7999,4104)]) - 1
SHIFTS = np.array(list(itertools.product([-1,0,1],repeat=3)))
CENTERS = {'A': 1.49816728, 'B': 3.00817636, 'RC': 0.19015613, 'TS': 2.225}
# Original table, not a recalculation of the means from the sparse NC frames.
MEAN = {
 'RC': [0.99470778, 1.95513782, 1.45792056, 3.71616166, 1.07969264, 1.62323224, 1.29144035, 1.36984474],
 'A': [1.24768689, 1.24591996, 1.59720652, 3.11736067, 1.00651183, 1.74001357, 1.11631879, 1.43906153],
 'TS': [1.54003892, 1.04676626, 2.19190343, 2.9363918, 1.02352631, 1.60459079, 1.21300481, 1.31142589],
 'B': [1.64831602, 1.02107609, 2.72183237, 2.31433288, 1.2139453, 1.36935029, 1.34230796, 1.25591014],
 'PC': [1.6925721, 1.02010461, 3.19860359, 1.47485799, 1.96631161, 0.99556753, 1.74081345, 1.02280102],
 'PCprime': [2.91008304, 1.01217947, 3.24363623, 1.47227798, 1.94091448, 0.99544171, 1.74419506, 1.02039837],
}
# Selection targets are distinct from the original statistical means.
TARGET = {state: values.copy() for state, values in MEAN.items()}
TARGET['RC'][-2:] = [1.09, 1.50]
SD = {
 'RC': [0.03286841, 0.08169196, 0.04298636, 0.05597534, 0.19305025, 0.29713408, 0.30854765, 0.31090738],
 'A': [0.06336008, 0.06133599, 0.08738869, 0.12237777, 0.03786041, 0.15135279, 0.10342169, 0.16023864],
 'TS': [0.09084308, 0.04469804, 0.09991569, 0.13618646, 0.03875847, 0.13201741, 0.15811698, 0.17363756],
 'B': [0.11177459, 0.03805859, 0.15057431, 0.11238089, 0.2743931, 0.23600319, 0.27435878, 0.21491037],
 'PC': [0.13055027, 0.03848749, 0.21213151, 0.04713142, 0.24819469, 0.03190212, 0.15725581, 0.03707415],
 'PCprime': [0.21840008, 0.03760323, 0.17743219, 0.04615769, 0.19956573, 0.04357985, 0.12582675, 0.03007873],
}
WATER={'WAT','HOH','TIP3','TIP3P','TIP4','TIP4P','SOL','SPC','SPCE','OPC','OPC3','H2O'}
PC_CUT=(TARGET['PC'][0]+TARGET['PCprime'][0])/2

def box(L,A):
    a,b,c=L; al,be,ga=np.deg2rad(A)
    x=c*np.cos(be); y=c*(np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga)
    return np.array([[a,0,0],[b*np.cos(ga),b*np.sin(ga),0],[x,y,np.sqrt(c*c-x*x-y*y)]])

def distances(x,B):
    v=x[PAIRS[:,0]]-x[PAIRS[:,1]]
    f=v@np.linalg.inv(B); f-=np.rint(f)
    return np.sqrt(np.min(np.sum(((f[:,None,:]+SHIFTS)@B)**2,axis=-1),axis=1))

def spath(d,nodes):
    v=np.array([d[0]-d[1],d[2],d[3]])
    z=-781.405711*np.sum((nodes-v)**2,axis=1)
    return float(np.exp(z-logsumexp(z))@np.arange(81)*4.342697121/80)

def signature(p):
    return [(a.residue.idx,a.residue.name,a.name,a.atomic_number) for a in p.atoms]

def mask_ranges(nums):
    a=[]; first=last=None
    for i in nums:
        if first is None: first=last=i
        elif i==last+1: last=i
        else: a.append(str(first) if first==last else f'{first}-{last}'); first=last=i
    if first is not None: a.append(str(first) if first==last else f'{first}-{last}')
    return ':'+','.join(a)

def read_candidates(nc,top,nodes,seg,par):
    rows=[]
    with netcdf_file(str(nc), 'r',mmap=True) as f:
        v=f.variables
        if v['coordinates'].shape[1:] != (len(par.atoms),3):
            raise ValueError(f'Trajectory/topology mismatch: {nc}')
        times=np.array(v['time'][:],copy=True)
        if len(times)==0 or not np.isfinite(times).all():
            raise ValueError(f'Invalid time array: {nc}')
        for i,t in enumerate(times):
            # Indexing full frame copies ~0.8 MB at a time; no giant trajectory arrays.
            x=np.array(v['coordinates'][i],dtype=float,copy=True)
            L=np.array(v['cell_lengths'][i],copy=True)
            A=np.array(v['cell_angles'][i],copy=True)
            d=distances(x,box(L,A))
            s=spath(d,nodes) if nodes is not None else None
            rows.append(dict(segment=seg,frame=i+1,time_ps=float(t),nc=str(nc),top=str(top),
                             spath=s,**dict(zip(DIST,d))))
        del v
    print(f'{seg}: {len(rows)} saved frames',flush=True)
    return rows

def select(rows,state,metric):
    mu=np.array(TARGET[state]); sd=np.array(SD[state])
    ranked=[]
    for r in rows:
        d=np.array([r[k] for k in DIST]); delta=d-mu
        rm=float(np.sqrt(np.mean(delta**2))); z=float(np.sqrt(np.mean((delta/sd)**2)))
        ranked.append(dict(state=state,**r,rmsd_dist_A=rm,rms_z=z,
                           max_abs_delta_A=float(np.max(abs(delta)))))
    return sorted(ranked,key=lambda r:(r['rmsd_dist_A'] if metric=='angstrom' else r['rms_z'],r['segment'],r['frame']))

def run_cpptraj(row,out,mask,exe):
    top=Path(row['top']); nc=Path(row['nc']); k=row['frame']
    for label,strip in [('full',''),('clean',f'strip !({mask})\n')]:
        dest=out/f"{row['state']}_{label}.pdb"
        inp=out/f"{row['state']}_{label}.in"
        inp.write_text(f'trajin {nc} {k} {k} 1\nautoimage\n{strip}trajout {dest} pdb\nrun\nquit\n')
        with (out/f"{row['state']}_{label}.log").open('w') as log:
            subprocess.run([exe,'-p',str(top),'-i',str(inp)],stdout=log,stderr=subprocess.STDOUT,check=True)
        if not dest.is_file() or dest.stat().st_size==0: raise RuntimeError(f'Missing {dest}')

def pdb_xyz(path):
    lines=[l for l in path.read_text().splitlines() if l.startswith(('ATOM  ','HETATM'))]
    return np.array([[float(l[30:38]),float(l[38:46]),float(l[46:54])] for l in lines])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,default=Path('representative_PDB'))
    p.add_argument('--cpptraj',default='cpptraj')
    p.add_argument('--metric',choices=['angstrom','sd'],default='angstrom')
    p.add_argument('--halfwidth',type=float,default=.05)
    p.add_argument('--pc-cut',type=float,default=PC_CUT)
    p.add_argument('--segments',nargs='+',default=[f'{i:02}' for i in range(1,11)])
    p.add_argument('--rank-only',action='store_true')
    a=p.parse_args()
    import parmed
    root=a.root.resolve(); out=a.out.resolve()
    if out.exists():raise SystemExit(f'Output already exists: {out}; choose a new --out')
    if not a.rank_only and not shutil.which(a.cpptraj):raise SystemExit('cpptraj not on PATH')
    out.mkdir(parents=True)
    pb=[]; pc=[]; base_sig=None; basepar=None
    ref=(root/'01/PATH_3CV_REFERENCE.dat').read_bytes() if (root/'01/PATH_3CV_REFERENCE.dat').is_file() else (root/a.segments[0]/'PATH_3CV_REFERENCE.dat').read_bytes()
    # Resolve each known trajectory by unique filename; fail on ambiguous inputs.
    for seg in a.segments+['PC_QMMM_MD']:
        d=root/seg; top=d/'system.prmtop'
        if seg=='PC_QMMM_MD':
            nc=d/'PeOpgD_QMMM_free-PC.nc'; nodes=None
        else:
            candidates=sorted(d.glob('PeOpgD_QMMM_*_40ps.nc'))
            if len(candidates)!=1: raise ValueError(f'{seg}: expected one NC, found {candidates}')
            nc=candidates[0]
            rf=d/'PATH_3CV_REFERENCE.dat'
            if rf.is_file() and rf.read_bytes()!=ref:raise ValueError(f'{seg}: different path reference')
            nodes=np.loadtxt(io.BytesIO(ref),ndmin=2)
            if nodes.shape!=(81,4) or not np.isfinite(nodes).all():raise ValueError(f'Unexpected path reference shape {nodes.shape}')
            nodes=nodes[:,1:]
            pl=(d/'plumed.dat').read_text()
            if not all(s in pl for s in ('LAMBDA=781.405711','4.342697121','LENGTH=A','ARG=cv1,d3,d4','COEFFICIENTS=1.0,1.0,1.0')):
                raise ValueError(f'{seg}: different path definition; check plumed.dat')
            for k,(i,j) in zip(DIST[:4],PAIRS[:4]+1):
                if not re.search(rf'(?m)^\s*{k}:\s*DISTANCE\s+ATOMS={i},{j}(?:\s|$)',pl):
                    raise ValueError(f'{seg}: different definition of {k}')
        par=parmed.load_file(str(top))
        sig=signature(par)
        if base_sig is None:base_sig=sig;basepar=par
        if sig!=base_sig:raise ValueError(f'Atom order mismatch {top}')
        (pc if nodes is None else pb).extend(read_candidates(nc,top,nodes,seg,par))
    for ox,rid in [(9323,786),(9110,715)]:
        at=basepar.atoms[ox-1]
        if at.name.upper()!='O' or at.residue.idx+1!=rid or at.residue.name.upper() not in WATER:
            raise ValueError(f'Expected catalytic water {rid} atom {ox}; got {at}')
    keep=[r.idx+1 for r in basepar.residues if r.idx+1 in (715,786) or (r.name.upper() not in WATER and len(r.atoms)>1)]
    keep_set=set(keep)
    atom_ids=[at.idx for at in basepar.atoms if at.residue.idx+1 in keep_set]
    index={j:i for i,j in enumerate(atom_ids)}
    clean_pairs=np.array([[index[int(i)],index[int(j)]] for i,j in PAIRS])
    mask=mask_ranges(keep)
    (out/'keep_mask.txt').write_text(mask+'\n')
    from collections import Counter
    print('Retained residues by name:', dict(Counter(basepar.residues[i-1].name for i in keep)),flush=True)
    with (out/'atom_mapping.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['pdb_index','amber_index','original_resid','resname','atom'])
        for i,j in enumerate(atom_ids,1):
            at=basepar.atoms[j];w.writerow([i,j+1,at.residue.idx+1,at.residue.name,at.name])
    best=[]; allrank=[]
    for state in TARGET:
        if state in CENTERS:
            c=CENTERS[state];cand=[r for r in pb if c-a.halfwidth<=r['spath']<c+a.halfwidth]
        else:
            # PC/PCprime chemical conformers, not the two PC puckering minima.
            # d1 midpoint is a proxy for the original PC state assignment.
            cand=[r for r in pc if ((r['d1']<a.pc_cut)==(state=='PC'))]
        if not cand: raise ValueError(f'No saved candidates for {state}; inspect sampling, no automatic widening')
        rank=select(cand,state,a.metric)
        for i,r in enumerate(rank[:10],1):allrank.append(dict(rank=i,n_candidates=len(rank),**r))
        best.append(dict(n_candidates=len(rank),**rank[0]))
        r=rank[0];print(f"{state:7s}: {len(rank):4d} candidates; {r['segment']} frame {r['frame']}, t={r['time_ps']:.3f} ps, distance RMSD={r['rmsd_dist_A']:.4f} A, RMS z={r['rms_z']:.3f}",flush=True)
    for name,rows in [('selected_frames.csv',best),('top10_candidates.csv',allrank)]:
        with (out/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'distance_comparison.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['state','variable','mean_A','SD_A','target_A','selected_A','delta_target_A','delta_mean_A'])
        for r in best:
            for k,mu,sd,target in zip(DIST,MEAN[r['state']],SD[r['state']],TARGET[r['state']]):
                w.writerow([r['state'],k,mu,sd,target,r[k],r[k]-target,r[k]-mu])
    (out/'selection_settings.json').write_text(json.dumps(dict(metric=a.metric,spath_halfwidth_A=a.halfwidth,centers= CENTERS,pc_d1_cut_A=a.pc_cut,pc_assignment='d1 midpoint proxy; not exact earlier PC_state_assignments',clean_atoms=len(atom_ids),water_resids=[715,786],target=TARGET,original_mean=MEAN,sd=SD,rc_override="d11=1.09 A; d12=1.50 A"),indent=2))
    if a.rank_only:return
    for row in best:
        run_cpptraj(row,out,mask,a.cpptraj)
        if len(pdb_xyz(out/f"{row['state']}_full.pdb"))!=len(basepar.atoms):
            raise RuntimeError('Full PDB atom count mismatch')
        xyz=pdb_xyz(out/f"{row['state']}_clean.pdb")
        if len(xyz)!=len(atom_ids):raise RuntimeError('Clean PDB atom count mismatch')
        check=np.linalg.norm(xyz[clean_pairs[:,0]]-xyz[clean_pairs[:,1]],axis=1)
        if np.max(abs(check-np.array([row[k] for k in DIST])))>.005:
            raise RuntimeError(f"{row['state']}: PDB imaging changed reactive distances; inspect before use")
    print(f'PASS: six clean PDBs with {len(atom_ids)} atoms each; reactive distances preserved')
if __name__=='__main__':main()
