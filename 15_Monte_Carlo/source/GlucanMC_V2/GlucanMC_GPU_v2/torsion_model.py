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

