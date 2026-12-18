#!/usr/bin/env python3
"""Build a beta-D-glucose rigid geometry and beta(1->2) linkage transforms."""
import argparse
from pathlib import Path
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

NAMES = ['C6','C5','C4','C3','C2','C1','O5','O1','O2','O3','O4','O6']
# PubChem beta-D-glucose SMILES (CID 64689); order follows parsed SMILES.
SMILES = 'C([C@@H]1[C@H]([C@@H]([C@H]([C@@H](O1)O)O)O)O)O'

def unit(v): return v / np.linalg.norm(v)
def angle(a,b,c): return np.arccos(np.clip(unit(a-b)@unit(c-b),-1,1))
def dih(a,b,c,d):
    b0=a-b; b1=unit(c-b); b2=d-c
    v=b0-(b0@b1)*b1; w=b2-(b2@b1)*b1
    return np.arctan2(np.cross(b1,v)@w,v@w)
def place(a,b,c,l,theta,phi):
    e=unit(c-b); v=unit((a-b)-((a-b)@e)*e); w=np.cross(e,v)
    return c+l*(-np.cos(theta)*e+np.sin(theta)*(np.cos(phi)*v+np.sin(phi)*w))
def basis(a,b,c):
    e=unit(b-a); v=unit((c-a)-((c-a)@e)*e); return np.column_stack([e,v,np.cross(e,v)])
def wrap(x): return (x+180)%360-180

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--step',type=int,default=5); ap.add_argument('--out',default='model.npz'); args=ap.parse_args()
    if args.step<=0 or 360%args.step: ap.error('--step must divide 360')
    mol=Chem.AddHs(Chem.MolFromSmiles(SMILES))
    params=AllChem.ETKDGv3(); params.randomSeed=12345; params.numThreads=1
    ids=AllChem.EmbedMultipleConfs(mol,numConfs=40,params=params)
    if not ids: raise RuntimeError('RDKit embedding failed')
    energies=AllChem.MMFFOptimizeMoleculeConfs(mol,numThreads=1,maxIters=1000,mmffVariant='MMFF94')
    # Select lowest-energy converged chair with equatorial beta substituent.
    ring=[5,4,3,2,1,6]
    candidates=[]
    for cid,(status,E) in zip(ids,energies):
        if status: continue
        x=mol.GetConformer(cid).GetPositions(); rr=x[ring]-x[ring].mean(0)
        normal=np.linalg.svd(rr)[2][-1]; z=rr@normal
        alternating=abs(z@np.array([1,-1,1,-1,1,-1]))/np.sqrt(6)
        Q=np.linalg.norm(z)
        # Select chair with all five sugar substituents approximately equatorial.
        axial=max(abs(unit(x[j]-x[i])@normal) for i,j in [(5,7),(4,8),(3,9),(2,10),(1,0)])
        if Q>0.35 and alternating/Q>0.95 and axial<0.65: candidates.append((E,cid))
    if not candidates: raise RuntimeError('No converged all-equatorial chair')
    E,cid=min(candidates); xx=mol.GetConformer(cid).GetPositions(); x=xx[:12].copy(); x-=x[ring].mean(0)
    # Verify atom labels against connectivity and elemental identity.
    expected=[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,1),(5,7),(4,8),(3,9),(2,10),(0,11)]
    assert all(mol.GetBondBetweenAtoms(i,j) is not None for i,j in expected)
    assert [a.GetSymbol() for a in list(mol.GetAtoms())[:12]]==[n[0] for n in NAMES]
    C6,C5,C4,C3,C2,C1,O5,O1,O2,O3,O4,O6=x
    local=basis(O2,C2,C1); l2=np.linalg.norm(C2-O2); l3=np.linalg.norm(C1-C2); a3=angle(O2,C2,C1)
    # C1-O-C2 bond angle is an assumed fixed value, not a fitted force-field parameter.
    grid=np.arange(-180,180,args.step,dtype=float); R=[]; t=[]; adjacent=[]
    # Cross-link local hard clash filter; O2 of acceptor is the same bridging O1 of donor.
    dm=Chem.GetDistanceMatrix(mol)[:12,:12]
    allow=(dm[:,7,None]+dm[8,None,:])>2 # exclude 1-2 and 1-3 pairs across bridge
    allow[:,8]=False
    # Treat donor O1 as bridge, acceptor C2 bond length exactly the template O2-C2 length.
    for p in grid:
        for s in grid:
            c2=place(O5,C1,O1,l2,np.deg2rad(115),np.deg2rad(p))
            c1=place(C1,O1,c2,l3,a3,np.deg2rad(s))
            rot=basis(O1,c2,c1)@local.T; tr=O1-rot@O2
            y=x@rot.T+tr
            assert abs(wrap(np.rad2deg(dih(O5,C1,O1,y[4]))-p))<1e-8
            assert abs(wrap(np.rad2deg(dih(C1,O1,y[4],y[5]))-s))<1e-8
            assert np.max(abs(y[8]-O1))<1e-8
            assert np.linalg.det(rot)>0.999999
            d=np.linalg.norm(x[:,None,:]-y[None,:,:],axis=2)
            # Only ring atoms and bridge-adjacent atoms for internal local filtering;
            # hydroxymethyl conformers are not modeled along the entire chain.
            mask=allow.copy(); mask[[0,11],:]=False; mask[:,[0,11]]=False
            adjacent.append(bool(np.all(d[mask]>=2.15)))
            R.append(rot); t.append(tr)
    # 3 terminal hydroxymethyl rotamers, omega=O5-C5-C6-O6.
    omega=np.array([-60.,60.,180.]); o6=np.array([place(O5,C5,C6,np.linalg.norm(O6-C6),angle(C5,C6,O6),np.deg2rad(w)) for w in omega])
    # Convert H2-based psi=0 to our heavy-atom convention for provisional syn basin.
    h2=next(a.GetIdx() for a in mol.GetAtomWithIdx(4).GetNeighbors() if a.GetSymbol()=='H')
    # Artificial first atom off the O2-C2 axis; offset independent of its position.
    probe=xx[8]+np.cross(xx[4]-xx[8],xx[5]-xx[4]); offset=wrap(np.rad2deg(dih(probe,xx[8],xx[4],xx[5])-dih(probe,xx[8],xx[4],xx[h2])))
    np.savez_compressed(args.out,grid=grid,R=np.array(R,dtype=np.float32),t=np.array(t,dtype=np.float32),adjacent=np.array(adjacent),xyz=x.astype(np.float32),names=NAMES,omega=omega,o6=o6.astype(np.float32),psi_syn=float(offset),smiles=SMILES)
    out=Path(args.out).with_suffix('.xyz'); out.write_text('12\nRigid beta-D-glucose heavy atoms (RDKit MMFF94)\n'+''.join(f'{n[0]} {a:.8f} {b:.8f} {c:.8f}\n' for n,(a,b,c) in zip(NAMES,x)))
    print(f'Built {args.out}: {len(R)} transforms, {sum(adjacent)} local allowed; psi_syn={offset:.2f} deg; chair MMFF energy={E:.3f}')
if __name__=='__main__': main()
