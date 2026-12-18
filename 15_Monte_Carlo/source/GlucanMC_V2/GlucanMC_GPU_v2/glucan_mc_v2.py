#!/usr/bin/env python3
"""GPU/CPU sequential Monte Carlo for intramolecular glucan cyclization.
All probabilities are equilibrium model probabilities, not rate constants.
Numbering from nonreducing end, 1-based. Target pair (X,y): total N=X+y.
"""
import argparse, csv, hashlib, json, math, time
from pathlib import Path
import numpy as np
from torsion_model import get_fes, Rgas

# columns of the per-island sufficient statistics
COLS = ['Z','Z_contact','Z_NAC','Z_loose','Z_r','Z_r2','raw_contact','raw_NAC','raw_loose','NAC_founder_ESS','founder_ESS']

def parse_pair(s):
    try:
        x,y=map(int,s.split(':'))
        if x<3 or y<1: raise ValueError
        return x,y
    except ValueError: raise argparse.ArgumentTypeError('pair must be X:y, X>=3 and y>=1')

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['gpu','cpu'],default='gpu'); p.add_argument('--device',type=int,default=0)
    p.add_argument('--model',default=str(Path(__file__).with_name('model.npz'))); p.add_argument('--fes')
    p.add_argument('--out',default='v2_results'); p.add_argument('--x-min',type=int,default=10); p.add_argument('--x-max',type=int,default=29)
    p.add_argument('--y-min',type=int,default=1); p.add_argument('--y-max',type=int,default=8)
    p.add_argument('--fixed-n',type=int,nargs='*',default=[],help='Also measure all X at these total chain lengths')
    p.add_argument('--pairs',type=parse_pair,nargs='+',help='Override the rectangular/fixed-N design')
    p.add_argument('--reference',type=parse_pair,default=(13,4)); p.add_argument('--particles',type=int,default=8192); p.add_argument('--replicas',type=int,default=32)
    p.add_argument('--trials',type=int,default=24); p.add_argument('--seed',type=int,default=20261126); p.add_argument('--temperature',type=float,default=300)
    p.add_argument('--phi0',type=float,default=60); p.add_argument('--psi0',type=float); p.add_argument('--sigma-phi',type=float,default=40); p.add_argument('--sigma-psi',type=float,default=45); p.add_argument('--anti-psi',type=float,default=.5); p.add_argument('--anti-phi',type=float,default=3.)
    p.add_argument('--center-exclusion',type=float,default=3.4); p.add_argument('--no-local-filter',action='store_true'); p.add_argument('--omega-weights',type=float,nargs=3,default=[1,1,1])
    p.add_argument('--r-min',type=float,default=2.7); p.add_argument('--r-max',type=float,default=4); p.add_argument('--angle-min',type=float,default=145); p.add_argument('--loose-r',type=float,default=5); p.add_argument('--loose-angle',type=float,default=120)
    p.add_argument('--target-x',type=int,help='Optional positive guide for rare contacts at a particular X. Corrected exactly by importance weights.')
    p.add_argument('--guide-window',type=int,default=6); p.add_argument('--guide-floor',type=float,default=.01); p.add_argument('--guide-width',type=float,default=2.0); p.add_argument('--guide-angle-width',type=float,default=.3)
    p.add_argument('--hist-pairs',nargs='*',type=parse_pair,default=[(13,4),(16,6),(18,4),(21,4),(29,4)],help='Joint distance/angle histograms; empty option disables them')
    p.add_argument('--resume',action='store_true',help='Resume same settings and seed from atomic per-replica checkpoints')
    a=p.parse_args(); ow=np.asarray(a.omega_weights)
    if not (3<=a.x_min<=a.x_max and 1<=a.y_min<=a.y_max and a.particles>=2 and a.replicas>=2 and a.trials>=1 and a.temperature>0 and a.sigma_phi>0 and a.sigma_psi>0 and a.center_exclusion>=0 and 0<a.r_min<a.r_max<=a.loose_r and 0<=a.loose_angle<=a.angle_min<=180 and np.all(np.isfinite(ow)) and np.all(ow>=0) and ow.sum()>0 and 0<a.guide_floor<=1 and a.guide_window>=0 and a.guide_width>0 and a.guide_angle_width>0 and 0<=a.seed<2**32): p.error('Invalid settings')
    pairs=sorted(set(a.pairs if a.pairs else [(x,y) for x in range(a.x_min,a.x_max+1) for y in range(a.y_min,a.y_max+1)]+[(x,n-x) for n in a.fixed_n for x in range(a.x_min,a.x_max+1) if n>x]),key=lambda t:(sum(t),t[0]))
    if a.target_x is not None and a.target_x not in {x for x,y in pairs}: p.error('target X must appear in design')
    return a,pairs

class Sampler:
    def __init__(self,a,pairs,xp,host,m,prob):
        self.a=a; self.pairs=pairs; self.xp=xp; self.host=host
        self.R=xp.asarray(m['R']); self.t=xp.asarray(m['t']); self.xyz=xp.asarray(m['xyz']); self.o6=xp.asarray(m['o6'])
        self.cdf=xp.asarray(np.cumsum(prob)); self.cdf[-1]=1.
        ow=np.array(a.omega_weights); self.ocdf=xp.asarray(np.cumsum(ow/ow.sum())); self.ocdf[-1]=1.
        self.maxn=max(map(sum,pairs)); self.xs=sorted({x for x,y in pairs}); self.xindex={x:i for i,x in enumerate(self.xs)}
        self.by_n={n:[(i,self.xindex[x]) for i,(x,y) in enumerate(pairs) if x+y==n] for n in range(2,self.maxn+1)}
        self.hist_pairs=[i for i,p in enumerate(pairs) if p in a.hist_pairs]; self.hist_index={i:j for j,i in enumerate(self.hist_pairs)}
        # distance bins 0..80 A, final bin >=80; angle 0..180 in 5 degree bins
        self.nr=81; self.na=36
        self.c1next=self.t+(self.R@self.xyz[5,:,None])[:,:,0]; self.o1next=self.t+(self.R@self.xyz[7,:,None])[:,:,0]
        self.cos_strict=math.cos(math.radians(a.angle_min)); self.cos_loose=math.cos(math.radians(a.loose_angle))
    def angles(self,v,u):
        xp=self.xp; r=xp.sqrt(xp.sum(v*v,axis=-1)); c=xp.sum(u*v,axis=-1)/xp.maximum(r*xp.sqrt(xp.sum(u*u,axis=-1)),1e-12)
        return r,xp.clip(c,-1.,1.)
    def guide(self,n,idx,pos,rot,nuc,h):
        a=self.a; xp=self.xp
        if a.target_x is None or n<a.target_x-a.guide_window: return None
        if n>a.target_x: return None  # retain previous guide through outgoing tail
        c1=pos[:,None,:]+xp.einsum('bij,bkj->bki',rot,self.c1next[idx]); v=nuc[:,None,:]-c1
        r=xp.sqrt(xp.sum(v*v,axis=-1)); remaining=a.target_x-n
        r0=(a.r_min+a.r_max)/2
        dr=xp.maximum(r-r0,0) if remaining else r-r0
        penalty=.5*(dr/(a.guide_width+1.7*remaining))**2
        if remaining==0:
            o1=pos[:,None,:]+xp.einsum('bij,bkj->bki',rot,self.o1next[idx]); _,c=self.angles(v,o1-c1)
            penalty+=.5*(xp.maximum(c-self.cos_strict,0)/a.guide_angle_width)**2
        return a.guide_floor+(1-a.guide_floor)*xp.exp(-penalty.astype(xp.float64))
    def run(self,seed):
        xp=self.xp; a=self.a; B=a.particles; K=a.trials; rng=xp.random.RandomState(int(seed)); rows=xp.arange(B)
        rot=xp.broadcast_to(xp.eye(3,dtype=xp.float32),(B,3,3)).copy(); pos=xp.zeros((B,3),dtype=xp.float32)
        centers=xp.zeros((B,self.maxn,3),dtype=xp.float32); nuc=self.o6[xp.searchsorted(self.ocdf,rng.random_sample(B))]
        h=xp.ones(B,dtype=xp.float64); ancestor=rows.copy()
        rs=xp.zeros((B,len(self.xs)),dtype=xp.float32); cs=xp.zeros_like(rs)
        stats=xp.zeros((len(self.pairs),len(COLS)),dtype=xp.float64); hist=xp.zeros((len(self.hist_pairs),self.nr*self.na),dtype=xp.float64)
        z=1.; bridge_error=0.
        for n in range(2,self.maxn+1):
            j=n-1; idx=xp.searchsorted(self.cdf,rng.random_sample((B,K)))
            cand=pos[:,None,:]+xp.einsum('bij,bkj->bki',rot,self.t[idx]); ok=xp.ones((B,K),dtype=bool)
            if a.center_exclusion>0:
                for k in range(j-1):
                    d=cand-centers[:,k,None,:]; ok &= xp.sum(d*d,axis=2)>=a.center_exclusion**2
            gh=self.guide(n,idx,pos,rot,nuc,h)
            if gh is None:
                m=ok.sum(axis=1); pick=ok.argmax(axis=1); inc=m.astype(xp.float64)/K; hnew=h
            else:
                # Generalized Rosenbluth: trials from local Boltzmann q,
                # select proportional to hard-core * h_new, correct by h_old.
                w=ok*gh; cdf=xp.cumsum(w,axis=1); total=cdf[:,-1]
                pick=xp.minimum(xp.sum(cdf<=rng.random_sample(B)[:,None]*total[:,None],axis=1),K-1)
                hnew=gh[rows,pick]; inc=total/(K*h)
            total=float(self.host(inc.sum()))
            if total<=0: break
            newpos=cand[rows,pick]; newrot=rot@self.R[idx[rows,pick]]
            centers[:,j]=newpos
            # X=n-1 becomes an INTERNAL donor only now. Its true bridge O2
            # on residue X+1 is explicitly reconstructed, not a terminal OH.
            if j in self.xindex:
                q=self.xindex[j]; c1=pos+(rot@self.xyz[5,:,None])[:,:,0]; bridge=newpos+(newrot@self.xyz[8,:,None])[:,:,0]
                old_o1=pos+(rot@self.xyz[7,:,None])[:,:,0]
                err=xp.max(xp.sqrt(xp.sum((bridge-old_o1)**2,axis=1)))
                bridge_error=max(bridge_error,float(self.host(err)))
                rs[:,q],cs[:,q]=self.angles(nuc-c1,bridge-c1)
            # Before resampling: normalizing-constant estimator of the tilted
            # target and un-tilted weighted observables, with exactly 1/h.
            z*=total/B; wn=(inc/total)/hnew
            if self.by_n[n]:
                aw=xp.bincount(ancestor,weights=wn,minlength=B); asq=(aw*aw).sum(); ae=wn.sum()**2/xp.maximum(asq,1e-300)
                for i,q in self.by_n[n]:
                    r=rs[:,q]; c=cs[:,q]; valid=inc>0
                    contact=valid&(r>=a.r_min)&(r<=a.r_max); strict=contact&(c<=self.cos_strict); loose=valid&(r>=a.r_min)&(r<=a.loose_r)&(c<=self.cos_loose)
                    hitw=wn*strict; ah=xp.bincount(ancestor,weights=hitw,minlength=B); ah2=(ah*ah).sum(); he=hitw.sum()**2/xp.maximum(ah2,1e-300)
                    stats[i]=xp.stack([z*wn.sum(),z*(wn*contact).sum(),z*hitw.sum(),z*(wn*loose).sum(),z*(wn*r).sum(),z*(wn*r*r).sum(),contact.sum(),strict.sum(),loose.sum(),he,ae])
                    if i in self.hist_index:
                        rb=xp.minimum(r.astype(xp.int32),self.nr-1); ab=xp.minimum((xp.arccos(c)* (180/math.pi/5)).astype(xp.int32),self.na-1)
                        hist[self.hist_index[i]]=z*xp.bincount(rb*self.na+ab,weights=wn,minlength=self.nr*self.na)
            # Systematic resampling is unbiased in offspring counts. Independent
            # islands, not offspring, are the units of error estimation.
            if n<self.maxn:
                cdf=xp.cumsum(inc/total); cdf[-1]=1.
                parents=xp.minimum(xp.searchsorted(cdf,(rows+rng.random_sample())/B,side='right'),B-1)
                pos=newpos[parents]; rot=newrot[parents]; centers=centers[parents]; nuc=nuc[parents]; h=hnew[parents]; ancestor=ancestor[parents]; rs=rs[parents]; cs=cs[parents]
        return self.host(stats),self.host(hist),bridge_error

def div(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=np.asarray(b)>0)

def jackknife_ratio(v,z):
    # Ratio of mean unnormalized estimates from independent SMC islands.
    R=len(z); vals=div(v.sum(axis=0)-v,z.sum(axis=0)-z); mean=np.mean(vals,axis=0)
    return np.sqrt((R-1)/R*np.sum((vals-mean)**2,axis=0)),vals

def write_outputs(out,a,pairs,stats,hist,hist_pairs):
    out=Path(out); R=len(stats); pooled=stats.sum(axis=0); z=pooled[:,0]; P=div(pooled[:,1:4],z[:,None]); se,loo=jackknife_ratio(stats[:,:,1:4],stats[:,:,0,None]); se=np.where(pooled[:,1:4]>0,se,np.nan)
    rt=Rgas*a.temperature; ref=pairs.index(tuple(a.reference)) if tuple(a.reference) in pairs else None
    def dg(p,q): return -rt*math.log(p/q) if p>0 and q>0 else math.nan
    def finite_max(v): return np.max(v[np.isfinite(v)]) if np.isfinite(v).any() else math.nan
    fields=['X','y','N','replicas','P_contact','P_NAC','P_loose','SE_contact','SE_NAC','SE_loose','NAC_islands_with_hits','NAC_island_contribution_ESS','raw_NAC_particles','mean_NAC_founder_ESS_per_island','mean_founder_ESS_per_island','Z_mean','mean_r_A','sd_r_A','relative_NAC_same_y_max1','relative_NAC_same_N_max1','population_equal_prior_same_N','dG_NAC_vs_ref_kcal_mol','SE_dG_vs_ref','dG_contact_vs_ref_kcal_mol','dG_orientation_vs_ref_kcal_mol','quality']
    rows=[]
    for i,(x,y) in enumerate(pairs):
        n=x+y; hits=int(np.count_nonzero(stats[:,i,2]>0)); nh=stats[:,i,2]; hess=float(nh.sum()**2/(nh@nh)) if nh@nh>0 else 0.
        jy=[j for j,p in enumerate(pairs) if p[1]==y]; jn=[j for j,p in enumerate(pairs) if sum(p)==n]
        p0=P[i,1]; rel_y=div(p0,finite_max(P[jy,1])); rel_n=div(p0,finite_max(P[jn,1])); pop=div(p0,np.nansum(P[jn,1])); mr=div(pooled[i,4],z[i]); sd=np.sqrt(max(0,float(div(pooled[i,5],z[i])-mr**2))) if z[i]>0 else math.nan
        d=dc=do=ds=math.nan
        if ref is not None:
            d=dg(p0,P[ref,1]); dc=dg(P[i,0],P[ref,0]); do=d-dc
            l1=loo[:,i,1]; l2=loo[:,ref,1]
            if np.all(l1>0) and np.all(l2>0):
                dl=-rt*np.log(l1/l2); ds=np.sqrt((R-1)/R*np.sum((dl-dl.mean())**2))
        quality='no_surviving_islands' if z[i]<=0 else ('no_hits' if hits==0 else ('low_island_support' if hits<max(5,math.ceil(R*.5)) or hess<5 or not np.isfinite(se[i,1]) or se[i,1]>.25*p0 else 'screen_pass'))
        rows.append(dict(zip(fields,[x,y,n,R,*P[i],*se[i],hits,hess,int(pooled[i,7]),pooled[i,9]/R,pooled[i,10]/R,z[i]/R,float(mr),sd,float(rel_y),float(rel_n),float(pop),d,ds,dc,do,quality])))
    with (out/'populations.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    with (out/'replicas.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['replica','X','y','N',*COLS]);
        for k,s in enumerate(stats):
            for i,(x,y) in enumerate(pairs): w.writerow([k+1,x,y,x+y,*s[i]])
    if len(hist_pairs):
        hh=hist.sum(axis=0)
        with (out/'joint_hist.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['X','y','N','r_low_A','r_high_A','angle_low_deg','angle_high_deg','probability_per_bin','F_relative_kcal_mol'])
            for k,i in enumerate(hist_pairs):
                x,y=pairs[i]; probs=div(hh[k],z[i]); mx=finite_max(probs)
                for b,p in enumerate(probs):
                    r,ang=divmod(b,36); w.writerow([x,y,x+y,r,r+1 if r<80 else 'inf',ang*5,(ang+1)*5,p,dg(p,mx)])
    return rows

def main():
    a,pairs=arguments(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if a.backend=='gpu':
        import cupy as xp
        xp.cuda.Device(a.device).use(); print('GPU:',xp.cuda.runtime.getDeviceProperties(a.device)['name'],flush=True); host=xp.asnumpy
    else: xp=np; host=np.asarray
    with np.load(a.model) as m:
        F,p=get_fes(a,m); sampler=Sampler(a,pairs,xp,host,m,p); grid=m['grid'].copy(); psi_syn=float(m['psi_syn'])
    config=vars(a).copy(); config.pop('resume'); config.pop('out'); config['pairs_resolved']=pairs; config['model_sha256']=hashlib.sha256(Path(a.model).read_bytes()).hexdigest(); config['fes_sha256']=hashlib.sha256(Path(a.fes).read_bytes()).hexdigest() if a.fes else None; config['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()+Path(__file__).with_name('torsion_model.py').read_bytes()).hexdigest(); config['psi0_effective']=psi_syn if a.psi0 is None else a.psi0; config['potential']='external FES' if a.fes else 'provisional periodic wells (V1)'; config['algorithm']='SMC generalized Rosenbluth; systematic resampling every link; independent islands; terminal guide corrected by 1/h'; config['numbering']='nonreducing end 1; donor X; leaving O2 of X+1'
    # Include NumPy/CuPy version and preserve immutable run configuration.
    config['backend_version']=xp.__version__; manifest=out/'metadata.json'; canonical=json.loads(json.dumps(config)); checkpoints=out/'checkpoints'; checkpoints.mkdir(exist_ok=True)
    if manifest.exists():
        if not a.resume: raise SystemExit('Output exists: choose another --out or use --resume')
        if json.loads(manifest.read_text())!=canonical: raise SystemExit('Resume settings differ from metadata.json; use a new directory')
    else:
        if list(checkpoints.glob('*.npz')): raise SystemExit('Checkpoints without metadata: refuse to mix runs')
        manifest.write_text(json.dumps(canonical,indent=2))
    np.savetxt(out/'torsional_distribution.csv',np.column_stack([np.repeat(grid,len(grid)),np.tile(grid,len(grid)),F.ravel(),p]),delimiter=',',header='phi_deg,psi_deg,F_kcal_mol,sampling_probability',comments='')
    seeds=np.random.SeedSequence(a.seed).generate_state(a.replicas); st=[]; hi=[]; errors=[]; start=time.monotonic()
    for i,seed in enumerate(seeds):
        ck=checkpoints/f'replica_{i+1:05d}.npz'
        if ck.exists():
            with np.load(ck) as d: s=d['stats']; h=d['hist']; e=float(d['bridge_error']); assert int(d['seed'])==int(seed)
        else:
            s,h,e=sampler.run(seed)
            if not np.isfinite(s).all() or e>1e-3: raise RuntimeError(f'Nonfinite stats or bridge mismatch {e:g} A')
            tmp=ck.with_suffix('.tmp.npz'); np.savez_compressed(tmp,stats=s,hist=h,bridge_error=e,seed=seed); tmp.replace(ck)
        st.append(s); hi.append(h); errors.append(e)
        print(f'Island {i+1}/{a.replicas}; pairs with NAC in island: {np.count_nonzero(s[:,2])}/{len(pairs)}; elapsed {time.monotonic()-start:.1f}s',flush=True)
    rows=write_outputs(out,a,pairs,np.asarray(st),np.asarray(hi),sampler.hist_pairs)
    report={'seconds_this_invocation':time.monotonic()-start,'max_bridge_mismatch_A':max(errors),'pairs':len(pairs),'screen_pass':sum(r['quality']=='screen_pass' for r in rows),'replicas_completed':len(st)}; (out/'run_summary.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
