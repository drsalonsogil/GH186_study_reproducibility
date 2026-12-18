#!/usr/bin/env python3
"""Geometry-only audit of a PeOpgD metadynamics segment; no SCF or bias replay."""
import argparse, csv, itertools, json, re
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file

PAIRS={'d1':(5475,5476),'d2':(5476,7985),'d3':(7985,7986),'d4':(7986,8414)}
SPECIAL={5475:'acid_OD2',5474:'acid_OD1',7985:'leaving_O2',7986:'C1',8414:'nucleophile_O6',9323:'Ow1',9110:'Ow2',7998:'relay_O4',4103:'base_OD1',4104:'base_OD2',8418:'alternative_O4',7988:'ring_O5'}
SHIFTS=np.array(list(itertools.product([-1,0,1],repeat=3)))
def box(L,A):
    a,b,c=L; al,be,ga=np.deg2rad(A); x=c*np.cos(be); y=c*(np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga)
    return np.array([[a,0,0],[b*np.cos(ga),b*np.sin(ga),0],[x,y,np.sqrt(c*c-x*x-y*y)]])
def distances(v,B):
    f=v@np.linalg.inv(B); f-=np.rint(f); best=np.full(f.shape[:-1],np.inf)
    for shift in SHIFTS:
        w=(f+shift)@B; best=np.minimum(best,np.sum(w*w,axis=-1))
    return np.sqrt(best)
def colvar(p):
    fields=None; rows=[]
    for line in p.open():
        if line.startswith('#! FIELDS '):
            new=line.split()[2:]
            if fields is not None and new!=fields: raise ValueError(f'Changed fields: {p}')
            fields=new
        elif line.strip() and not line.startswith('#'):
            vals=line.split()
            if fields is None or len(vals)!=len(fields): raise ValueError(f'Incomplete row: {p}; use a stable copy')
            rows.append([float(x) for x in vals])
    a=np.asarray(rows); assert len(a)>1 and np.isfinite(a).all(), p
    if np.any(np.diff(a[:,0])<=0): raise ValueError(f'Nonmonotonic or duplicate COLVAR time in {p}; split restart blocks first')
    return dict(zip(fields,a.T))
def state(d3,d4,bond=1.75,broken=2.6):
    return np.where((d3<=bond)&(d4>=broken),'RC',np.where((d4<=bond)&(d3>=broken),'PC','intermediate'))
def intervals(t,mask,minimum):
    t=np.asarray(t); mask=np.asarray(mask,dtype=bool); dt=float(np.median(np.diff(t))) if len(t)>1 else 0.
    edges=np.flatnonzero(np.r_[True,(mask[1:]!=mask[:-1])|(np.diff(t)>1.5*dt),True]); out=[]
    for a,b in zip(edges[:-1],edges[1:]):
        if mask[a] and t[b-1]-t[a]+1e-8>=minimum: out.append((a,b))
    return out
def write(p,rows,fields):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def audit_plumed(path):
    s='\n'.join(l.split('#')[0] for l in path.read_text().splitlines())
    for k,(i,j) in PAIRS.items():
        m=re.search(rf'(?m)^\s*{k}:\s*DISTANCE\s+.*?ATOMS\s*=\s*(\d+)\s*,\s*(\d+)',s)
        if not m or set(map(int,m.groups()))!={i,j}: raise ValueError(f'{k} definition changed; review actual plumed.dat')
    if not re.search(r'(?m)^\s*UNITS\s+[^\n]*LENGTH=A(?:\s|$)',s): raise ValueError('Expected Angstrom units in plumed.dat')
def align(t,g,ct,cg,tol=.005):
    # infer constant NC-to-COLVAR offset using multiple geometry fingerprints
    # candidate first-frame matches; verify every saved frame afterwards
    cand=np.flatnonzero(np.max(np.abs(cg-g[0]),axis=1)<=tol)
    if not len(cand): raise ValueError('No COLVAR geometry matches first NC frame')
    valid=[]; sample=np.unique(np.linspace(0,len(t)-1,min(30,len(t))).astype(int)); dt=np.median(np.diff(ct))
    for i in cand:
        off=ct[i]-t[0]; target=t[sample]+off
        ix=np.searchsorted(ct,target); ix=np.clip(ix,1,len(ct)-1); ix-=np.abs(ct[ix-1]-target)<np.abs(ct[ix]-target)
        if np.max(np.abs(ct[ix]-target))<=max(dt*.1,.00015) and np.max(np.abs(cg[ix]-g[sample]))<=tol: valid.append(off)
    if len(valid)!=1: raise ValueError(f'Expected unique validated time offset; found {valid}. Check restart, NC/COLVAR or units.')
    target=t+valid[0]; ix=np.clip(np.searchsorted(ct,target),1,len(ct)-1); ix-=np.abs(ct[ix-1]-target)<np.abs(ct[ix]-target)
    err=np.max(np.abs(cg[ix]-g),axis=1)
    if np.max(err)>tol or np.max(np.abs(ct[ix]-target))>max(dt*.1,.00015): raise ValueError('NC/COLVAR geometry or time mismatch after alignment')
    return ix,valid[0],err

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--segment',type=Path,required=True); p.add_argument('--nc',type=Path,required=True); p.add_argument('--mapping',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('reverse_audit_09')); p.add_argument('--colvar',type=Path); p.add_argument('--relay',type=Path); p.add_argument('--bond',type=float,default=1.75); p.add_argument('--broken',type=float,default=2.6); p.add_argument('--hold',type=float,default=.2); p.add_argument('--oh',type=float,default=1.25); p.add_argument('--share-gap',type=float,default=.15); a=p.parse_args()
    seg=a.segment; out=a.out; out.mkdir(parents=True,exist_ok=True)
    audit_plumed(seg/'plumed.dat'); c=colvar(a.colvar or seg/'COLVAR_PBMTD_09'); t=c['time']; g=np.column_stack([c[k] for k in PAIRS]); st=state(c['d3'],c['d4'],a.bond,a.broken)
    assert len(t)>1 and np.all(np.diff(t)>0)
    rpath=a.relay or seg/'COLVAR_RELAY_PBMTD_09'
    if rpath.exists():
        r=colvar(rpath)
        if len(r['time'])==len(t) and np.allclose(t,r['time'],rtol=0,atol=1e-7): c.update({k:v for k,v in r.items() if k!='time' and k not in c})
        else: print('WARNING relay COLVAR time mismatch; relay columns omitted (NC analysis unaffected)')
    c['heavy_state']=st; c['spath_RC']=c['spath']<1.; c['RC_outside_spath_RC']=(st=='RC')&(c['spath']>=1.); c['RC_in_central_spath']=(st=='RC')&(c['spath']>=2.)&(c['spath']<3.)
    write(out/'colvar_geometry.csv',(dict(zip(c.keys(),x)) for x in zip(*c.values())),list(c))
    events=[]
    for label,mask in [('RC_heavy',st=='RC'),('PC_heavy',st=='PC'),('RC_spath',c['spath_RC']),('RC_heavy_outside_spath_RC',c['RC_outside_spath_RC']),('RC_heavy_in_central_spath',c['RC_in_central_spath'])]:
        for i,j in intervals(t,mask,a.hold):
            events.append(dict(event=label,start_ps=t[i],end_ps=t[j-1],duration_ps=t[j-1]-t[i],n=j-i,spath_min=np.min(c['spath'][i:j]),spath_max=np.max(c['spath'][i:j]),cv1_min=np.min(c['cv1'][i:j]),cv1_max=np.max(c['cv1'][i:j])))
    write(out/'colvar_events.csv',events,['event','start_ps','end_ps','duration_ps','n','spath_min','spath_max','cv1_min','cv1_max'])
    print('COLVAR geometry events:',len(events), 'saved',flush=True)
    import parmed
    from parmed.amber.mask import AmberMask
    top=parmed.load_file(str(seg/'system.prmtop')); atoms=top.atoms
    mask=re.search(r"(?i)\bqmmask\s*=\s*(['\"])(.*?)\1",(seg/'qmmm.in').read_text(),re.S)
    if not mask: raise ValueError('Cannot find qmmask in qmmm.in')
    qm=np.flatnonzero(AmberMask(top,mask.group(2)).Selection()); expected=[]
    with a.mapping.open() as f:
        for row in csv.DictReader(f):
            if row['amber_index'].strip():
                j=int(float(row['amber_index']))-1; at=atoms[j]
                if (at.name.strip()!=row['atom'].strip() or at.residue.idx+1!=int(float(row['resid'])) or at.atomic_number!=int(row['Z'])): raise ValueError(f'Mapping mismatch at AMBER {j+1}')
                expected.append(j)
    if len(expected)!=len(set(expected)) or set(expected)!=set(qm): raise ValueError('QM region differs from selected pilot mapping; review before proceeding')
    hs=np.array([i for i in qm if atoms[i].atomic_number==1]); heavy=np.array([i for i in qm if atoms[i].atomic_number>1]); oi=np.array([i for i in heavy if atoms[i].atomic_number==8]); hset=set(hs); hvset=set(heavy)
    donor={}
    for i in hs:
        partners=[x.idx for x in atoms[i].bond_partners if x.atomic_number>1]
        if len(partners)!=1: raise ValueError(f'Unexpected topology H donor {i+1}: {partners}')
        donor[i]=partners[0]
    missing=[i+1 for i in oi if any(x.atomic_number==1 and x.idx not in hset for x in atoms[i].bond_partners)]
    if missing: raise ValueError(f'QM oxygen(s) with topology H outside QM mask: {missing}; extend analysis explicitly')
    if any(v not in hvset for v in donor.values()): raise ValueError('QM H with original donor outside QM region; review mapping')
    def name(i):
        if i<0:return 'UNASSIGNED'
        at=atoms[i]; return f'{i+1}:{at.residue.name}{at.residue.idx+1}:{at.name}'+(f'[{SPECIAL[i+1]}]' if i+1 in SPECIAL else '')
    rc={i:sum(v==i for v in donor.values()) for i in oi}; pc=rc.copy()
    for i,delta in [(5475,-1),(7985,1),(8414,-1),(4104,1)]: pc[i-1]+=delta
    groups=[{5474-1,5475-1},{4103-1,4104-1}]
    # Allowed one-hop edges for screening only; not a claim about a required mechanism.
    edges=[(5475,7985),(5474,7985),(5474,5475),(8414,9323),(9323,9110),(9110,7998),(7998,4104),(7998,4103),(4103,4104)]
    neighbors={i:{i} for i in heavy}
    for i,j in edges:
        neighbors[i-1].add(j-1); neighbors[j-1].add(i-1)
    def grouped_equal(count,ref):
        grouped=set.union(*groups)
        return all(count[k]==ref[k] for k in oi if k not in grouped) and all(sum(count[k] for k in group)==sum(ref[k] for k in group) for group in groups)
    # Physical QM region only; link H excluded. Topology is the RC protonation reference.
    with netcdf_file(str(a.nc),'r',mmap=True) as nc:
        v=nc.variables; nt=len(v['coordinates'].data); times=np.array(v['time'][:],float,copy=True)
        if nt!=len(times) or nt<2 or np.any(np.diff(times)<=0): raise ValueError('Need monotonic NC time and >=2 complete frames')
        gg=np.empty((nt,4)); owners=[]; osrows=[]; hrows=[]; dists=[]
        for n in range(nt):
            x=np.array(v['coordinates'][n],float,copy=True); B=box(np.array(v['cell_lengths'][n]),np.array(v['cell_angles'][n]));
            if len(x)!=len(atoms): raise ValueError('NC/topology atom count mismatch')
            gg[n]=distances(np.array([x[i-1]-x[j-1] for i,j in PAIRS.values()]),B)
            dd=distances(x[hs,None,:]-x[None,heavy,:],B); ix=np.argsort(dd,axis=1)[:,:2]; nearest=heavy[ix[:,0]]; second=heavy[ix[:,1]]; ds=dd[np.arange(len(hs)),ix[:,0]]; ds2=dd[np.arange(len(hs)),ix[:,1]]
            own=np.where(ds<=a.oh,nearest,-1); shared=(ds2<=1.35)&(ds2-ds<a.share_gap); own[shared]=-1
            owners.append(own.copy()); dists.append((nearest,second,ds,ds2,shared))
    idx,off,err=align(times,gg,t,g)
    rows=[]; changes=[]
    for n,(own,(nearest,second,ds,ds2,shared)) in enumerate(zip(owners,dists)):
        k=idx[n]; counts={i:int(np.sum(own==i)) for i in oi}; rc_exact=counts==rc; pc_exact=counts==pc; rc_group=grouped_equal(counts,rc); pc_group=grouped_equal(counts,pc)
        hstate=st[k]; changed=[j for j,h in enumerate(hs) if own[j]>=0 and own[j]!=donor[h]]; unassigned=int(np.sum(own<0)); acidj=int(np.flatnonzero(hs==5476-1)[0]); nucj=int(np.flatnonzero(hs==8415-1)[0]); altj=int(np.flatnonzero(hs==8419-1)[0]);
        row=dict(frame=n+1,nc_time_ps=times[n],local_time_ps=t[k],spath=c['spath'][k],path_z=c['path.z'][k],cv1=c['cv1'][k],d1=gg[n,0],d2=gg[n,1],d3=gg[n,2],d4=gg[n,3],heavy_state=hstate,rc_O_counts_exact=rc_exact,rc_O_counts_grouped=rc_group,pc_O_counts_exact=pc_exact,pc_O_counts_grouped=pc_group,all_H_original=bool(np.all(own==[donor[h] for h in hs])),n_H_changed=len(changed),n_H_unassigned=unassigned,n_H_shared=int(shared.sum()),acid_H_owner=name(own[acidj]),nucleophile_H_owner=name(own[nucj]),alt_H_owner=name(own[altj]),acid_H_on_original_OD2=bool(own[acidj]==5475-1),acid_proton_count=counts[5474-1]+counts[5475-1],base_proton_count=counts[4103-1]+counts[4104-1],O6_proton_count=counts[8414-1],O2_proton_count=counts[7985-1],Ow1_proton_count=counts[9323-1],Ow2_proton_count=counts[9110-1],relay_O4_proton_count=counts[7998-1],alt_O4_proton_count=counts[8418-1],O_count_deviations_RC=';'.join(f'{name(i)}:{counts[i]-rc[i]:+d}' for i in oi if counts[i]!=rc[i]),O_count_deviations_PC=';'.join(f'{name(i)}:{counts[i]-pc[i]:+d}' for i in oi if counts[i]!=pc[i]),H_owner_changes=';'.join(f'{name(hs[j])}->{name(own[j])}' for j in changed),match_error_A=err[n])
        off_edges=[j for j,h in enumerate(hs) if own[j]>=0 and own[j] not in neighbors[donor[h]]]
        row['n_H_outside_reference_edges']=len(off_edges)
        row['H_outside_reference_edges']=';'.join(f'{name(hs[j])}->{name(own[j])}' for j in off_edges)
        row['central_unexpected_owner']=bool(2<=c['spath'][k]<3 and off_edges)
        row['central_RC_protonation_grouped_confident']=bool(2<=c['spath'][k]<3 and hstate=='RC' and rc_group and unassigned==0)
        row['RC_heavy_outside_spath_RC']=bool(hstate=='RC' and c['spath'][k]>=1); row['RC_heavy_central']=bool(hstate=='RC' and 2<=c['spath'][k]<3); row['RC_protonation_grouped_confident']=bool(hstate=='RC' and rc_group and unassigned==0); row['RC_identity_exchange_confident']=bool(row['RC_protonation_grouped_confident'] and len(changed)>0); rows.append(row)
        for j,h in enumerate(hs):
            hrows.append(dict(frame=n+1,local_time_ps=t[k],H=name(h),original_donor=name(donor[h]),owner=name(own[j]),nearest=name(nearest[j]),nearest_A=ds[j],second=name(second[j]),second_A=ds2[j],shared=bool(shared[j]),changed=bool(own[j]>=0 and own[j]!=donor[h]),outside_reference_edges=bool(own[j]>=0 and own[j] not in neighbors[donor[h]])))
        for i in oi: osrows.append(dict(frame=n+1,local_time_ps=t[k],oxygen=name(i),protons=counts[i],RC_reference=rc[i],PC_reference=pc[i]))
    write(out/'nc_frames.csv',rows,list(rows[0])); write(out/'proton_owners.csv',hrows,list(hrows[0])); write(out/'oxygen_counts.csv',osrows,list(osrows[0]))
    flags=['RC_heavy_outside_spath_RC','RC_heavy_central','RC_protonation_grouped_confident','RC_identity_exchange_confident','central_unexpected_owner','central_RC_protonation_grouped_confident']; ne=[]; local=t[idx]
    for label in flags:
        for i,j in intervals(local,[r[label] for r in rows],a.hold):ne.append(dict(event=label,first_frame=i+1,last_frame=j,start_ps=local[i],end_ps=local[j-1],n=j-i,spath_min=min(r['spath'] for r in rows[i:j]),spath_max=max(r['spath'] for r in rows[i:j])))
    write(out/'nc_events.csv',ne,['event','first_frame','last_frame','start_ps','end_ps','n','spath_min','spath_max'])
    summary=dict(n_colvar=len(t),n_nc=nt,physical_QM_atoms=len(qm),QM_H=len(hs),QM_O=len(oi),NC_to_local_offset_ps=float(off),max_geometry_match_error_A=float(err.max()),criteria=dict(bond_A=a.bond,broken_A=a.broken,hold_ps=a.hold,owner_max_A=a.oh,shared_gap_A=a.share_gap,spath_RC_max=1.,central_spath=[2.,3.]),events=events,nc_events=ne,frame_counts={label:sum(r[label] for r in rows) for label in flags},limitations='Geometric screening, not bond orders. Unassigned/shared H not forced into a basin. Outside-QM acceptors not tracked. No inference of proton-transfer energetics or exact transition times from NC snapshots.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,default=lambda v:v.item())+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('events','nc_events')},indent=2),flush=True)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(4,1,figsize=(12,10),sharex=True,layout='constrained'); ax[0].plot(t,c['spath'],lw=.7); ax[0].axhspan(2,3,alpha=.12); ax[0].set_ylabel('spath (Å)'); ax[1].plot(t,c['d3'],label='C1–O2',lw=.7); ax[1].plot(t,c['d4'],label='C1–O6',lw=.7); ax[1].axhline(a.bond,ls='--',lw=.7); ax[1].axhline(a.broken,ls='--',lw=.7); ax[1].set_ylabel('Distance (Å)'); ax[1].legend(); ax[2].plot(t,c['cv1'],label='CV1',lw=.7); ax[2].plot(t,c['path.z'],label='path.z',lw=.7); ax[2].legend(); ax[2].set_ylabel('Path diagnostics');
        for key in ['acid_proton_count','O6_proton_count','O2_proton_count','base_proton_count']: ax[3].step(local,[r[key] for r in rows],where='mid',label=key.replace('_proton_count',''),lw=1)
        ax[3].legend(ncol=4); ax[3].set_ylabel('Assigned H count'); ax[3].set_xlabel('Segment-local time (ps)');
        for axis in ax:
            for i,j in intervals(t,c['RC_outside_spath_RC'],a.hold):axis.axvspan(t[i],t[j-1],alpha=.14,color='tab:orange')
        fig.savefig(out/'reverse_audit.png',dpi=180); plt.close(fig)
    except ImportError: print('matplotlib unavailable; CSV/JSON are complete')
if __name__=='__main__':main()
