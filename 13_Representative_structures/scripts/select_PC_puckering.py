#!/usr/bin/env python3
"""Select PC chair/distorted frames from 20 ps free QM/MM MD.
Requires select_representative_pdb_v2.py alongside this script, numpy, scipy,
pandas, ParmEd, cpptraj and PLUMED (same version as the simulation).
No trajectory is modified. PC' is excluded by the existing d1 classification.
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import netcdf_file
import select_representative_pdb_v2 as base

RING = np.array([7988,7986,8004,8000,7996,7989])-1
BASINS = {
 'PC_chair': dict(n_original=13029, phi=155.39219302, phi_sd=15.58423902,
                  theta=24.97949715, theta_sd=9.24386999,
                  minimum_phi=155.4, minimum_theta=24.3),
 'PC_distorted': dict(n_original=2173, phi=154.61079691, phi_sd=6.84281144,
                      theta=66.87375540, theta_sd=10.11484213,
                      minimum_phi=153.0, minimum_theta=77.1),
}
KEYS = base.DIST + ['phi_deg','theta_deg']
ALIASES = {'phi_deg': ('puck.phi','phi','phi_deg'),
           'theta_deg': ('puck.theta','theta','theta_deg')}

def angle_diff(x,y):
    return (np.asarray(x)-y+180)%360-180

def circular_stats(x):
    r=np.mean(np.exp(1j*np.deg2rad(x)))
    return float(np.angle(r,deg=True)%360), float(np.rad2deg(np.sqrt(-2*np.log(np.clip(abs(r),1e-15,1)))))

def read_colvar(path):
    fields=None; rows=[]
    for line in path.read_text().splitlines():
        if line.startswith('#! FIELDS '):
            names=line.split()[2:]
            if fields is not None and names!=fields:
                raise ValueError(f'Changed fields in {path}')
            fields=names
        elif line.strip() and not line.startswith('#'):
            if fields is None or len(line.split())!=len(fields):
                raise ValueError(f'Invalid row in {path}')
            rows.append([float(x) for x in line.split()])
    if fields is None or not rows or 'time' not in fields:
        raise ValueError(f'No valid COLVAR data in {path}')
    df=pd.DataFrame(rows,columns=fields)
    if not np.isfinite(df.to_numpy()).all():raise ValueError(f'Nonfinite data: {path}')
    return df

def load_references(folder,cut):
    # Join by the original PLUMED time; never use this time to assign NC frames.
    merged={}
    files=[folder/name for name in ('COLVAR','COLVAR_RELAY','COLVAR_PUCK')]
    for path in files:
        if not path.is_file(): continue
        df=read_colvar(path)
        print(f'{path.name}: {list(df.columns)}; {len(df)} rows',flush=True)
        for k in KEYS:
            name=next((x for x in ALIASES.get(k,(k,)) if x in df),None)
            if name is None:continue
            val=df[name].to_numpy()
            if k in ('phi_deg','theta_deg') and not name.endswith('_deg'):
                if np.any(abs(val)>2*np.pi+1e-4):
                    raise ValueError(f'{path}: {name} is not in radians; inspect header')
                val=np.rad2deg(val)
            if k=='phi_deg':val=val%360
            q=pd.DataFrame({'time':df.time.round(6),k:val})
            if q.groupby('time')[k].agg(lambda x:x.max()-x.min()).max()>1e-4:
                raise ValueError(f'Conflicting duplicate times for {k} in {path}')
            s=q.drop_duplicates('time',keep='last').set_index('time')[k]
            if k in merged:
                both=pd.concat([merged[k],s],axis=1,join='inner').dropna().to_numpy()
                if len(both) and np.max(abs(both[:,0]-both[:,1]))>2e-4:
                    raise ValueError(f'Inconsistent {k} between COLVAR files')
                merged[k]=merged[k].combine_first(s)
            else: merged[k]=s
    missing=set(KEYS)-merged.keys()
    if missing:raise ValueError(f'Missing columns: {sorted(missing)}; inspect COLVAR headers.')
    df=pd.concat(merged.values(),axis=1,join='inner').dropna().sort_index()
    df=df[KEYS]
    # Original statistics comprise the 20 ps run; if a t=0 record exists,
    # discard only that extra initial row when the joined time grid is 20,001.
    if len(df)==20001:df=df.iloc[1:]
    if len(df)<20:raise ValueError('Too few common COLVAR records')
    if not df.theta_deg.between(0,180).all():raise ValueError('Invalid theta')
    df['basin']=np.where(df.d1>=cut,'PCprime',np.where(df.theta_deg<=50,'PC_chair','PC_distorted'))
    print(f'Joined COLVAR records: {len(df)}; basin counts: {df.basin.value_counts().to_dict()}',flush=True)
    stats={}
    for name,b in BASINS.items():
        g=df[df.basin==name]
        if len(g)<5:raise ValueError(f'Insufficient reference samples for {name}')
        if len(g)!=b['n_original']:
            print(f'NOTE {name}: {len(g)} current joined COLVAR rows vs {b["n_original"]} original; verify sampling stride and d1 classification',flush=True)
        ph,psd=circular_stats(g.phi_deg)
        th=float(g.theta_deg.mean())
        # Cross-check prior analysis; do not silently use inconsistent angle convention
        # or a different trajectory. Modest differences from the d1 proxy are reported.
        if abs(angle_diff(ph,b['phi']))>3 or abs(th-b['theta'])>3:
            raise ValueError(f'{name}: COLVAR angles ({ph:.3f},{th:.3f}) disagree with original means ({b["phi"]:.3f},{b["theta"]:.3f}); inspect assignment')
        stats[name]=dict(n=len(g),mean=g[base.DIST].mean().to_numpy(),
                         sd=g[base.DIST].std(ddof=1).to_numpy(),
                         phi=ph,phi_sd=psd,theta=th,theta_sd=float(g.theta_deg.std(ddof=1)))
        if np.any(stats[name]['sd']<=0):raise ValueError(f'Zero distance SD in {name}')
    return df,stats

def unwrap_ring(x,B):
    r=x[RING].copy()
    f=np.diff(r,axis=0)@np.linalg.inv(B)
    f-=np.rint(f)
    options=(f[:,None,:]+base.SHIFTS)@B
    v=options[np.arange(5),np.argmin(np.sum(options**2,axis=-1),axis=1)]
    return np.vstack([np.zeros(3),np.cumsum(v,axis=0)])

def run_puck(rings,folder,plumed):
    folder.mkdir()
    with (folder/'rings.xyz').open('w') as f:
        for ring in rings:
            f.write('6\n100.0 100.0 100.0\n')
            for pos in ring:
                f.write('C '+ ' '.join(f'{v:.10f}' for v in pos)+'\n')
    (folder/'plumed.dat').write_text(
        'UNITS LENGTH=A ENERGY=kcal/mol TIME=ps\n'
        'puck: PUCKERING ATOMS=1,2,3,4,5,6\n'
        'PRINT ARG=puck.phi,puck.theta,puck.amplitude STRIDE=1 FMT=%.10f FILE=angles.dat\n')
    with (folder/'driver.log').open('w') as log:
        subprocess.run([plumed,'driver','--plumed','plumed.dat','--ixyz','rings.xyz','--length-units','A'],
                       cwd=folder,stdout=log,stderr=subprocess.STDOUT,check=True)
    p=read_colvar(folder/'angles.dat')
    if len(p)!=len(rings):raise ValueError('PLUMED frame count mismatch')
    return np.column_stack([np.rad2deg(p['puck.phi'])%360,np.rad2deg(p['puck.theta']),p['puck.amplitude']])

def rank_frames(candidates,stats,weight,angle_target):
    rows=[]
    for name,b in BASINS.items():
        st=stats[name]
        g=candidates[candidates.basin==name].copy()
        if g.empty:raise ValueError(f'No saved frames for {name}')
        phi=b['phi'] if angle_target=='mean' else b['minimum_phi']
        theta=b['theta'] if angle_target=='mean' else b['minimum_theta']
        delta=g[base.DIST].to_numpy()-st['mean']
        g['distance_RMSD_A']=np.sqrt(np.mean(delta**2,axis=1))
        g['distance_RMS_z']=np.sqrt(np.mean((delta/st['sd'])**2,axis=1))
        g['delta_phi_deg']=angle_diff(g.phi_deg,phi)
        g['delta_theta_deg']=g.theta_deg-theta
        g['angle_RMS_z']=np.sqrt(((g.delta_phi_deg/b['phi_sd'])**2+(g.delta_theta_deg/b['theta_sd'])**2)/2)
        g['within_1SD_angles']=(abs(g.delta_phi_deg)<=b['phi_sd']) & (abs(g.delta_theta_deg)<=b['theta_sd'])
        g['score']=np.sqrt((1-weight)*g.distance_RMS_z**2+weight*g.angle_RMS_z**2)
        # Prefer jointly representative angles if there is at least one such frame.
        g=g.sort_values(['within_1SD_angles','score','frame'],ascending=[False,True,True])
        g['rank']=np.arange(1,len(g)+1)
        rows.append(g)
    return pd.concat(rows,ignore_index=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,default=Path('representative_PC_puckering'))
    p.add_argument('--previous',type=Path,default=Path('representative_PDB'))
    p.add_argument('--plumed',default='/software/PLUMED_2.8.0/bin/plumed')
    p.add_argument('--cpptraj',default='cpptraj')
    p.add_argument('--pc-cut',type=float,default=base.PC_CUT)
    p.add_argument('--angle-target',choices=['mean','minimum'],default='mean')
    p.add_argument('--angular-weight',type=float,default=.5)
    p.add_argument('--rank-only',action='store_true')
    a=p.parse_args()
    if not 0<=a.angular_weight<=1:p.error('angular weight must be between 0 and 1')
    root=a.root.resolve(); src=root/'PC_QMMM_MD'; out=a.out.resolve(); prev=a.previous.resolve()
    exe=shutil.which(a.plumed)
    if not exe:raise SystemExit(f'PLUMED not found: {a.plumed}')
    exe=str(Path(exe).resolve())
    if not a.rank_only and not shutil.which(a.cpptraj):raise SystemExit('cpptraj not found')
    if out.exists():raise SystemExit(f'Output exists: {out}; choose a different --out')
    nc=src/'PeOpgD_QMMM_free-PC.nc'; top=src/'system.prmtop'
    pl=(src/'plumed.dat').read_text()
    ring_defs=re.findall(r'(?im)^\s*(?!#)[^\n]*?\bPUCKERING\s+ATOMS=([0-9,]+)',pl)
    if ','.join(map(str,RING+1)) not in ring_defs:
        raise ValueError(f'Original ring order not confirmed in {src}/plumed.dat: {ring_defs}')
    for k,(i,j) in zip(base.DIST,base.PAIRS+1):
        definitions=re.findall(rf'(?m)^\s*{k}:\s*DISTANCE\s+ATOMS=([0-9,]+)',pl)
        if definitions and any(z not in (f'{i},{j}',f'{j},{i}') for z in definitions):
            raise ValueError(f'{k}: changed atom pair in PC simulation: {definitions}')
    df,stats=load_references(src,a.pc_cut)
    out.mkdir()
    # Full COLVAR basin statistics, separate for each conformational minimum.
    statrows=[]
    for name,st in stats.items():
        b=BASINS[name]
        for k,mu,sd in zip(base.DIST,st['mean'],st['sd']):
            statrows.append(dict(basin=name,n=st['n'],variable=k,mean=mu,SD=sd,target=mu))
        for k in ('phi','theta'):
            statrows.append(dict(basin=name,n=st['n'],variable=k+'_deg',mean=st[k],SD=st[k+'_sd'],
                target=b[k] if a.angle_target=='mean' else b['minimum_'+k]))
    pd.DataFrame(statrows).to_csv(out/'basin_statistics.csv',index=False)
    df[['basin']+KEYS].to_csv(out/'COLVAR_basin_assignments.csv')
    import parmed
    par=parmed.load_file(str(top))
    mapping=pd.read_csv(prev/'atom_mapping.csv')
    indices=dict(zip(mapping.amber_index.astype(int)-1,mapping.pdb_index.astype(int)-1))
    ids=mapping.amber_index.astype(int).to_numpy()-1
    for i,rec in enumerate(mapping.itertuples(index=False)):
        at=par.atoms[ids[i]]
        if (at.residue.idx+1,at.residue.name,at.name)!=(int(rec.original_resid),rec.resname,rec.atom):
            raise ValueError(f'Original mapping differs at atom {ids[i]+1}')
    mask=(prev/'keep_mask.txt').read_text().strip()
    print('Ring:',[(i+1,par.atoms[i].name) for i in RING],flush=True)
    rings=[]; rows=[]
    with netcdf_file(str(nc),'r',mmap=True) as f:
        v=f.variables
        if v['coordinates'].shape[1:]!=(len(par.atoms),3):raise ValueError('Topology mismatch')
        for i,t in enumerate(np.array(v['time'][:],copy=True)):
            x=np.array(v['coordinates'][i],dtype=float,copy=True)
            B=base.box(np.array(v['cell_lengths'][i],copy=True),np.array(v['cell_angles'][i],copy=True))
            rings.append(unwrap_ring(x,B))
            rows.append(dict(segment='PC_QMMM_MD',frame=i+1,time_ps=float(t),nc=str(nc),top=str(top),
                             **dict(zip(base.DIST,base.distances(x,B)))))
        del v
    angles=run_puck(rings,out/'NC_puckering',exe)
    cand=pd.DataFrame(rows)
    cand[['phi_deg','theta_deg','amplitude_A']]=angles
    cand['basin']=np.where(cand.d1>=a.pc_cut,'PCprime',np.where(cand.theta_deg<=50,'PC_chair','PC_distorted'))
    cand.to_csv(out/'all_NC_frames.csv',index=False)
    print('Saved NC candidates:',cand.basin.value_counts().to_dict(),flush=True)
    ranking=rank_frames(cand,stats,a.angular_weight,a.angle_target)
    ranking.to_csv(out/'ranked_PC_candidates.csv',index=False)
    selected=ranking[ranking['rank']==1].copy()
    selected.to_csv(out/'selected_PC_frames.csv',index=False)
    print(selected[['basin','frame','time_ps','phi_deg','theta_deg','distance_RMSD_A','angle_RMS_z','score','within_1SD_angles']].to_string(index=False),flush=True)
    comp=[]
    for r in selected.to_dict('records'):
        for item in statrows:
            if item['basin']!=r['basin']:continue
            k=item['variable']; d=float(angle_diff(r[k],item['target'])) if k=='phi_deg' else r[k]-item['target']
            comp.append(dict(**item,selected=r[k],delta_target=d))
    pd.DataFrame(comp).to_csv(out/'PC_distance_angle_comparison.csv',index=False)
    (out/'selection_settings.json').write_text(json.dumps(dict(basin_theta_boundary_deg=50,pc_d1_cut_A=a.pc_cut,
        pc_assignment='original script d1 midpoint proxy; angular references cross-checked',
        ring_amber_indices=(RING+1).tolist(),angle_target=a.angle_target,angular_weight=a.angular_weight,
        prior_angular_statistics=BASINS,reference_colvar_rows=len(df)),indent=2))
    if a.rank_only:return
    pdb_rings=[]
    pairs=np.array([[indices[int(i)],indices[int(j)]] for i,j in base.PAIRS])
    for r in selected.to_dict('records'):
        r['state']=r['basin'];r['frame']=int(r['frame'])
        base.run_cpptraj(r,out,mask,a.cpptraj)
        xyz=base.pdb_xyz(out/f"{r['state']}_clean.pdb")
        if len(xyz)!=len(mapping):raise ValueError('Clean PDB atom count mismatch')
        dd=np.linalg.norm(xyz[pairs[:,0]]-xyz[pairs[:,1]],axis=1)
        if np.max(abs(dd-np.array([r[k] for k in base.DIST])))>.005:
            raise ValueError(f"{r['basin']}: imaging changed catalytic distances")
        pos=xyz[[indices[int(i)] for i in RING]]
        if np.max(np.linalg.norm(np.diff(pos,axis=0),axis=1))>2.2:
            raise ValueError(f"{r['basin']}: ring split across periodic boundary")
        pdb_rings.append(pos-pos[0])
    check=run_puck(pdb_rings,out/'PDB_puckering',exe)
    target=selected[['phi_deg','theta_deg','amplitude_A']].to_numpy()
    errors=abs(check-target);errors[:,0]=abs(angle_diff(check[:,0],target[:,0]))
    if np.max(errors[:,:2])>1 or np.max(errors[:,2])>.005:raise ValueError('PDB puckering differs from NC')
    print('PASS: both PC PDBs preserve distances and puckering',flush=True)

if __name__=='__main__':main()
