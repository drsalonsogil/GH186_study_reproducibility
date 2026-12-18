#!/usr/bin/env python3
"""Single-stage RESP-style fit to the original embedded QM density, no SCF.
Run from PeOpgD_electronic_v3 with advanced.py and aim_selected available.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from scipy.linalg import null_space
from scipy.spatial.distance import cdist


def fit(A, v, charge, z, a, b=0.1):
    n = len(z)
    q0 = np.full(n, charge/n)
    U = null_space(np.ones((1,n)))
    B = A @ U
    y = v - A @ q0
    x, _, rank, s = np.linalg.lstsq(B, y, rcond=1e-10)
    if rank != n-1:
        raise ValueError(f'ESP fit rank deficient: {rank}/{n-1}')
    mask = (z != 1).astype(float)
    # Objective: 1/2 ||Aq-v||^2 + a sum_heavy(sqrt(q^2+b^2)-b).
    # Use Newton in the null space of the exact total-charge constraint.
    G = B.T @ B
    def objective(x):
        q = q0 + U @ x
        r = B @ x - y
        return .5 * (r @ r) + a * np.sum(mask * (np.sqrt(q*q+b*b)-b))
    for i in range(100):
        q = q0 + U @ x
        d = np.sqrt(q*q+b*b)
        grad = B.T @ (B @ x-y) + U.T @ (a*mask*q/d)
        if np.max(np.abs(grad)) < 1e-10:
            break
        H = G + U.T @ ((a*mask*b*b/d**3)[:,None]*U)
        step = np.linalg.solve(H, -grad)
        t=1.
        f=objective(x)
        while objective(x+t*step) > f + 1e-4*t*(grad@step) + 1e-15:
            t*=.5
            if t<1e-12: raise RuntimeError('Newton line search failed')
        x+=t*step
    else: raise RuntimeError('RESP did not converge')
    q=q0+U@x
    r=A@q-v
    if not np.isfinite(q).all() or abs(q.sum()-charge)>1e-8: raise ValueError('Charge conservation failed')
    return q, dict(a=a,b=b,iterations=i,rank=int(rank),condition=float(s[0]/s[-1]),
        rms=float(np.sqrt(np.mean(r*r))),rrms=float(np.linalg.norm(r)/np.linalg.norm(v)),
        total_charge=float(q.sum()),projected_gradient_max=float(np.max(abs(grad))),objective=float(objective(x)))


def frame(folder, points, strengths):
    from pyscf import gto, df, lib
    BOHR = lib.param.BOHR
    from advanced import shell_points
    meta=json.loads((folder/'metadata.json').read_text())
    with np.load(meta['checkpoint'],allow_pickle=False) as w:
        mol=gto.loads(w['mol_json'].item())
        dm=np.asarray(w['dm'])
        if not bool(w['scf_converged']): raise ValueError('SCF not converged')
    if mol._ecpbas.size==0: mol._ecpbas=np.empty((0,8),dtype=np.int32)
    z=mol.atom_charges()
    if (mol.natm,mol.nelectron,mol.charge)!=(113,436,-1): raise ValueError('Unexpected QM region')
    if abs(np.trace(dm@mol.intor_symmetric('int1e_ovlp'))-436)>1e-5: raise ValueError('Density trace error')
    xyz=mol.atom_coords(unit='Angstrom')
    pts=shell_points(xyz,z,points)/BOHR
    A=1/cdist(pts,mol.atom_coords()); v=A@z
    p=lib.pack_tril(dm+dm.T-np.diag(np.diag(dm)))
    for lo in range(0,len(pts),64):
        hi=min(lo+64,len(pts)); ints=df.incore.aux_e2(mol,gto.fakemol_for_charges(pts[lo:hi]),aosym='s2ij')
        if ints.shape!=(len(p),hi-lo): raise ValueError('ESP integral shape mismatch')
        v[lo:hi]-=p@ints
    if not np.isfinite(v).all(): raise ValueError('Nonfinite ESP')
    with (folder/'atom_mapping.csv').open() as f: rows=list(csv.DictReader(f))
    if len(rows)!=len(z) or any(int(r['Z'])!=int(zi) or int(r['qm_index_assumed_1based'])!=i for i,(r,zi) in enumerate(zip(rows,z),1)):
        raise ValueError('Atom mapping mismatch')
    summary=[]
    for a in strengths:
        q,info=fit(A,v,mol.charge,z,a)
        name='esp' if a==0 else f'resp_a{a:g}'
        for r,qi in zip(rows,q): r[name]=float(qi)
        summary.append(info)
    out=folder/f'resp_{points}.csv'
    with out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (folder/f'resp_{points}.json').write_text(json.dumps({'frame':meta,'grid_points':len(pts),'points_per_atom_per_shell':points,'shell_scales':[1.4,1.6,1.8],'restraint':'non-hydrogen atoms; single stage; no equivalence constraints; QM-only potential of embedded density','fits':summary},indent=2)+'\n')
    print(f'PASS {folder}: {len(pts)} ESP points, {out}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('aim_selected'))
    p.add_argument('--frames',nargs='+',default=['01_001','06_106','07_125'])
    p.add_argument('--points',type=int,default=48)
    p.add_argument('--strengths',nargs='+',type=float,default=[0.,0.0001,0.0005,0.001])
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        rng=np.random.default_rng(42); A=rng.normal(size=(500,8)); q0=rng.normal(size=8); q0-= (q0.sum()+1)/8; v=A@q0
        z=np.array([6,8,1,1,6,8,1,1]); q,info=fit(A,v,-1,z,0.)
        assert np.max(abs(q-q0))<1e-9
        for w in [.0001,.0005,.001]:
            q,info=fit(A,v,-1,z,w); assert abs(q.sum()+1)<1e-9 and info['projected_gradient_max']<1e-10
        print('PASS synthetic constrained ESP/RESP test'); return
    if a.points<4 or any(x<0 for x in a.strengths): p.error('Invalid grid or restraint')
    for f in a.frames: frame(a.root/f,a.points,a.strengths)
if __name__=='__main__': main()
