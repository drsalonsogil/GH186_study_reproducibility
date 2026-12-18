#!/usr/bin/env python3
"""Rosenbluth-weighted Boltzmann chain-growth MC; CuPy GPU or NumPy reference backend."""
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np
Rgas=0.00198720425864083

def wrap(x): return (x+180)%360-180

def get_fes(args,model):
    g=model['grid']; phi,psi=np.meshgrid(g,g,indexing='ij')
    if args.fes:
        data=np.genfromtxt(args.fes,delimiter=',',names=True)
        if data.dtype.names!=('phi_deg','psi_deg','F_kcal_mol'):
            raise ValueError('FES columns: phi_deg,psi_deg,F_kcal_mol')
        F=np.full(phi.shape,np.nan); step=g[1]-g[0]
        i=np.rint((wrap(data['phi_deg'])+180)/step).astype(int)%len(g)
        j=np.rint((wrap(data['psi_deg'])+180)/step).astype(int)%len(g)
        if len(i)!=F.size or len(set(zip(i,j)))!=F.size: raise ValueError('FES requires every model grid node exactly once, no +180 duplicate')
        if np.max(abs(wrap(data['phi_deg']-g[i])))>1e-5 or np.max(abs(wrap(data['psi_deg']-g[j])))>1e-5: raise ValueError('FES not on model grid')
        F[i,j]=data['F_kcal_mol']
        if np.isnan(F).any() or np.isneginf(F).any(): raise ValueError('NaN or -inf FES')
    else:
        # Illustrative periodic wells; not a sophorose parameterization.
        # psi0 based on H2-syn geometry, energies/widths are exploratory.
        p0=args.phi0; s0=float(model['psi_syn']) if args.psi0 is None else args.psi0
        rt=Rgas*args.temperature
        def well(p,s,off): return np.exp(-(0.5*(wrap(phi-p)/args.sigma_phi)**2+0.5*(wrap(psi-s)/args.sigma_psi)**2)-off/rt)
        F=-rt*np.log(np.maximum(well(p0,s0,0)+well(p0,s0+150,args.anti_psi)+well(180,s0,args.anti_phi),1e-300))
    F=F-np.min(F)
    w=np.exp(-F.ravel()/(Rgas*args.temperature))
    if not args.no_local_filter: w*=model['adjacent']
    if not np.isfinite(w.sum()) or w.sum()<=0: raise ValueError('No finite allowed torsion weights')
    return F,w/w.sum()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default=str(Path(__file__).with_name('model.npz'))); ap.add_argument('--fes'); ap.add_argument('--out',default='results'); ap.add_argument('--backend',choices=['gpu','cpu'],default='gpu'); ap.add_argument('--device',type=int,default=0)
    ap.add_argument('--dp-min',type=int,default=10); ap.add_argument('--dp-max',type=int,default=25); ap.add_argument('--samples',type=int,default=200000,help='Independent growth histories per DP'); ap.add_argument('--batch',type=int,default=4096); ap.add_argument('--trials',type=int,default=24,help='Trial links per growth step'); ap.add_argument('--seed',type=int,default=20261125); ap.add_argument('--temperature',type=float,default=300)
    ap.add_argument('--phi0',type=float,default=60); ap.add_argument('--psi0',type=float); ap.add_argument('--sigma-phi',type=float,default=40); ap.add_argument('--sigma-psi',type=float,default=45); ap.add_argument('--anti-psi',type=float,default=0.5); ap.add_argument('--anti-phi',type=float,default=3.0)
    ap.add_argument('--center-exclusion',type=float,default=3.4,help='Non-neighbor ring-center hard core (A)'); ap.add_argument('--no-local-filter',action='store_true'); ap.add_argument('--omega-weights',type=float,nargs=3,default=[1,1,1],metavar=('MINUS60','PLUS60','TRANS180'))
    ap.add_argument('--r-min',type=float,default=2.7); ap.add_argument('--r-max',type=float,default=4.0); ap.add_argument('--angle-min',type=float,default=145); ap.add_argument('--loose-r',type=float,default=5.0); ap.add_argument('--loose-angle',type=float,default=120)
    args=ap.parse_args()
    if not (3<=args.dp_min<=args.dp_max and args.samples>0 and args.batch>0 and args.trials>0 and args.temperature>0 and args.sigma_phi>0 and args.sigma_psi>0 and 0<=args.center_exclusion and 0<args.r_min<args.r_max<=args.loose_r and 0<=args.loose_angle<=args.angle_min<=180): ap.error('Invalid sampling/geometry settings')
    ow=np.array(args.omega_weights); 
    if np.any(ow<0) or ow.sum()<=0: ap.error('Invalid omega weights')
    if args.backend=='gpu':
        import cupy as xp
        xp.cuda.Device(args.device).use(); print('GPU:',xp.cuda.runtime.getDeviceProperties(args.device)['name'],flush=True)
        host=xp.asnumpy
    else: xp=np; host=np.asarray
    m=np.load(args.model); F,p=get_fes(args,m); cdf=np.cumsum(p); cdf[-1]=1.0
    rng=xp.random.RandomState(args.seed); cdf=xp.asarray(cdf); ocdf=xp.asarray(np.cumsum(ow/ow.sum())); RR=xp.asarray(m['R']); TT=xp.asarray(m['t']); x=xp.asarray(m['xyz']); o6=xp.asarray(m['o6'])
    g=m['grid']; out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    np.savetxt(out/'torsional_distribution.csv',np.column_stack([np.repeat(g,len(g)),np.tile(g,len(g)),F.ravel(),p]),delimiter=',',header='phi_deg,psi_deg,F_kcal_mol,sampling_probability',comments='')
    dp=np.arange(args.dp_min,args.dp_max+1)
    # Per DP: alive, unweighted hits, sum(w), sum(w^2), weighted event sums,
    # and event squared-weight sums. Independent growth histories; no resampling.
    counts=np.zeros((len(dp),4),dtype=np.int64); sums=np.zeros((len(dp),10)); hist=np.zeros((len(dp),100)); edges=np.arange(101)*0.5
    start=time.time(); completed=0; K=args.trials
    for offset in range(0,args.samples,args.batch):
        B=min(args.batch,args.samples-offset); rot=xp.broadcast_to(xp.eye(3,dtype=xp.float32),(B,3,3)).copy(); pos=xp.zeros((B,3),dtype=xp.float32); centers=xp.empty((B,args.dp_max,3),dtype=xp.float32); centers[:,0]=pos; weight=xp.ones(B,dtype=xp.float64)
        om=xp.searchsorted(ocdf,rng.random_sample(B)); nuc=o6[om]; rows=xp.arange(B)
        bc=[]; bs=[]; bh=[]
        for j in range(1,args.dp_max):
            # K independent trials from the normalized local Boltzmann distribution.
            # Choose first allowed (exchangeable trials); incremental weight m/K.
            idx=xp.searchsorted(cdf,rng.random_sample((B,K)))
            cand=pos[:,None,:]+xp.einsum('bij,bkj->bki',rot,TT[idx])
            ok=xp.ones((B,K),dtype=bool)
            if j>=2 and args.center_exclusion>0:
                for z in range(j-1):
                    d=cand-centers[:,z,None,:]; ok &= xp.sum(d*d,axis=2)>=args.center_exclusion**2
            mvalid=ok.sum(axis=1); pick=ok.argmax(axis=1); sel=idx[rows,pick]
            weight*=mvalid/K; pos=cand[rows,pick]; rot=rot@RR[sel]; centers[:,j]=pos
            N=j+1
            if N<args.dp_min: continue
            c1=pos+(rot@x[5,:,None])[:,:,0]; leave=pos+(rot@x[7,:,None])[:,:,0]; v=nuc-c1; u=leave-c1
            r=xp.sqrt(xp.sum(v*v,axis=1)); cosine=xp.sum(u*v,axis=1)/xp.maximum(r*xp.sqrt(xp.sum(u*u,axis=1)),1e-12)
            valid=weight>0; contact=valid&(r>=args.r_min)&(r<=args.r_max)
            strict=contact&(cosine<=math.cos(math.radians(args.angle_min)))
            loose=valid&(r>=args.r_min)&(r<=args.loose_r)&(cosine<=math.cos(math.radians(args.loose_angle)))
            w=weight; w2=w*w
            bc.append(xp.stack([valid.sum(),contact.sum(),strict.sum(),loose.sum()]))
            bs.append(xp.stack([w.sum(),w2.sum(),(w*contact).sum(),(w*strict).sum(),(w*loose).sum(),(w2*strict).sum(),(w*r).sum(),(w*r*r).sum(),(w2*contact).sum(),(w2*loose).sum()]))
            bins=xp.minimum((r*2).astype(xp.int32),100); bh.append(xp.bincount(bins,weights=w,minlength=101)[:100])
        counts+=host(xp.stack(bc)); sums+=host(xp.stack(bs)); hist+=host(xp.stack(bh)); completed+=B
        if offset==0 or completed==args.samples or (offset//args.batch+1)%20==0: print(f'{completed:,}/{args.samples:,} growth histories; alive DP{dp[-1]}={counts[-1,0]:,}; raw NAC hits={counts[:,2].sum():,}; {time.time()-start:.1f}s',flush=True)
    fields=['DP','attempted','alive','alive_fraction','contact_hits','NAC_hits','loose_hits','sum_weight','ESS','NAC_hit_ESS','P_contact','P_NAC','P_loose','NAC_SE_approx','relative_contact_max1','relative_loose_max1','relative_NAC_max1','population_equal_DP_prior','dG_relative_kcal_mol','mean_r_A','sd_r_A']
    prob=np.divide(sums[:,3],sums[:,0],out=np.full(len(dp),np.nan),where=sums[:,0]>0); mx=np.nanmax(prob) if np.isfinite(prob).any() else 0; total=np.nansum(prob)
    pc=np.divide(sums[:,2],sums[:,0],out=np.full(len(dp),np.nan),where=sums[:,0]>0)
    pl=np.divide(sums[:,4],sums[:,0],out=np.full(len(dp),np.nan),where=sums[:,0]>0)
    mc=np.nanmax(pc) if np.isfinite(pc).any() else 0; ml=np.nanmax(pl) if np.isfinite(pl).any() else 0
    with (out/'populations.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(fields)
        for i,N in enumerate(dp):
            n,c,k,l=map(int,counts[i]); W,W2,C,S,L,S2,Mr,Mr2,_,_=sums[i]; q=prob[i]
            ess=W*W/W2 if W2 else 0; hitess=S*S/S2 if S2 else 0
            # Delta-method SE of self-normalized importance-sampling ratio.
            se=math.sqrt(max(0,(1-2*q)*S2+q*q*W2))/W if W and k else math.nan
            mean=Mr/W if W else math.nan; sd=math.sqrt(max(0,Mr2/W-mean**2)) if W else math.nan
            rel=q/mx if mx>0 else math.nan; dg=-Rgas*args.temperature*math.log(rel) if rel>0 else math.nan
            wr.writerow([N,args.samples,n,n/args.samples,c,k,l,W,ess,hitess,C/W if W else math.nan,q,L/W if W else math.nan,se,pc[i]/mc if mc>0 else math.nan,pl[i]/ml if ml>0 else math.nan,rel,q/total if total>0 else math.nan,dg,mean,sd])
    with (out/'distance_hist.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['DP','r_low_A','r_high_A','sum_weight','probability_per_bin']);
        for i,N in enumerate(dp):
            for k,v in enumerate(hist[i]): wr.writerow([N,edges[k],edges[k+1],v,v/sums[i,0] if sums[i,0] else math.nan])
    meta=vars(args)|{'seconds':time.time()-start,'potential':'external grid' if args.fes else 'illustrative periodic wells, not fitted','psi0_effective':float(m['psi_syn']) if args.psi0 is None else args.psi0,'phi_definition':'O5(i)-C1(i)-O1(i)=O2(i+1)-C2(i+1)','psi_definition':'C1(i)-O2(i+1)-C2(i+1)-C1(i+1)','omega_definition':'O5-C5-C6-O6','model_sha256':__import__('hashlib').sha256(Path(args.model).read_bytes()).hexdigest()}
    if args.fes: meta['fes_sha256']=__import__('hashlib').sha256(Path(args.fes).read_bytes()).hexdigest()
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print('Wrote',out/'populations.csv',flush=True)
    for i,N in enumerate(dp):
        W,W2,C,S,L,S2,*_=sums[i]; ess=W*W/W2 if W2 else 0; he=S*S/S2 if S2 else 0
        if ess<1000 or he<30: print(f'WARNING DP{N}: low sampling ESS={ess:.1f}, NAC hit ESS={he:.1f}; exploratory only.')
    if not np.any(counts[:,2]): print('WARNING: no NAC hits; increase sampling or use a biased method; no reliable free energy or DP optimum.')
if __name__=='__main__': main()
