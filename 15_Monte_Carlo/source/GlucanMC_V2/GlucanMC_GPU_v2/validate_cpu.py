#!/usr/bin/env python3
"""Deterministic CPU checks of SMC normalization, geometry and guide correction."""
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from glucan_mc_v2 import Sampler, jackknife_ratio
from torsion_model import get_fes

def args(**kw):
    d=dict(fes=None,phi0=60.,psi0=None,sigma_phi=40.,sigma_psi=45.,anti_psi=.5,anti_phi=3.,temperature=300.,no_local_filter=False,omega_weights=[1,1,1],particles=2048,trials=12,center_exclusion=0.,target_x=None,guide_window=4,guide_floor=.03,guide_width=2.,guide_angle_width=.3,r_min=2.7,r_max=4.,angle_min=145.,loose_r=5.,loose_angle=120.,hist_pairs=[(5,1),(5,3),(8,1)])
    d.update(kw); return SimpleNamespace(**d)

def run(a,pairs,n=16):
    with np.load(Path(__file__).with_name('model.npz')) as m:
        _,p=get_fes(a,m); sampler=Sampler(a,pairs,np,np.asarray,m,p)
    st=[]
    for s in np.random.SeedSequence(41 if a.target_x is None else 42).generate_state(n):
        stats,hist,err=sampler.run(s); assert err<1e-4
        assert np.isfinite(stats).all() and np.all(stats[:,2]<=stats[:,1]+1e-14) and np.all(stats[:,2]<=stats[:,3]+1e-14) and np.all(stats[:,1:4]<=stats[:,0,None]+1e-14)
        for k,i in enumerate(sampler.hist_pairs): assert np.isclose(hist[k].sum(),stats[i,0],atol=1e-10)
        st.append(stats)
    return np.array(st)

def main():
    pairs=[(5,1),(5,3),(8,1)]
    s=run(args(),pairs); assert np.allclose(s[:,:,0],1.,atol=1e-12)
    g=run(args(target_x=5),pairs); zg=g[:,:,0]; err=zg.std(axis=0,ddof=1)/np.sqrt(len(zg)); assert np.all(abs(zg.mean(axis=0)-1)<5*err+1e-10)
    print('No hard core: Z=1 exactly (plain); guided Z:',zg.mean(axis=0),'SE:',err)
    # Compare biased and unbiased probabilities with nonlocal hard core.
    s=run(args(center_exclusion=3.4),pairs); g=run(args(center_exclusion=3.4,target_x=5),pairs)
    def summary(v):
        q=v[:,:,1:4].sum(axis=0)/v[:,:,0].sum(axis=0)[:,None]; se,_=jackknife_ratio(v[:,:,1:4],v[:,:,0,None]); return q,se
    p,sp=summary(s); q,sq=summary(g); delta=np.abs(p-q); sig=np.sqrt(sp*sp+sq*sq)
    print('Plain probabilities (contact, strict, loose):\n',p,'\nGuided:\n',q,'\nDifference / combined SE:\n',delta/np.maximum(sig,1e-20))
    assert np.all(delta<5*sig+1e-10)
    print('PASS: bridge geometry, normalization, event nesting, histogram integral, guide correction (statistical CPU check).')
if __name__=='__main__': main()
