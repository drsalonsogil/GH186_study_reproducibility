"""Called once by the copied QM_eMMa engine after a successful computation."""
import os, time
from pathlib import Path
import numpy as np

def host(a):
    return np.asarray(a.get() if hasattr(a, 'get') else a)

def capture(mf, dm, energy):
    t=time.perf_counter()
    converged=bool(mf.converged)
    if not converged:
        print('RELAY_SCF_FLAG nonconverged density; provisional electronic properties',flush=True)
    if not np.isfinite(float(energy)): raise RuntimeError('Nonfinite SCF energy')
    p=host(dm); s=host(mf.get_ovlp()); mol=mf.mol
    if not np.isfinite(p).all() or not np.isfinite(s).all(): raise RuntimeError("Nonfinite density or overlap")
    if p.ndim!=2 or mol.spin!=0: raise RuntimeError('This analysis requires closed-shell RKS')
    z=mol.atom_charges(); n=mol.natm
    a=np.zeros((p.shape[0],n))
    for i,(_,_,lo,hi) in enumerate(mol.aoslice_by_atom()): a[lo:hi,i]=1
    ps=p@s; q=z-a.T@np.diag(ps)
    if abs(np.trace(ps)-mol.nelectron)>1e-5: raise RuntimeError('Electron count failed')
    from pyscf.scf import hf
    _,meta=hf.mulliken_meta(mol,p,s=s,verbose=0)
    eig,u=np.linalg.eigh(s)
    if eig.min()<1e-9: raise RuntimeError('Ill-conditioned AO overlap for Wiberg')
    root=(u*np.sqrt(eig))@u.T; po=root@p@root
    mayer=a.T@(ps*ps.T)@a; wiberg=a.T@(po*po.T)@a
    np.fill_diagonal(mayer,0); np.fill_diagonal(wiberg,0)
    for qq in (q,meta):
        if abs(np.sum(qq)-mol.charge)>1e-5: raise RuntimeError('Atomic charge sum failed')
    coords=mol.atom_coords(unit='Angstrom')
    data=dict(coords_A=coords, Z=z, mulliken=q, meta_lowdin=meta, mayer=mayer,wiberg=wiberg,energy_Eh=float(energy),qm_charge=mol.charge)
    # Origin at first QM centre; useful for a charged QM region.
    from pyscf.lib import param
    r=mol.intor_symmetric('int1e_r',comp=3)
    dip=z@mol.atom_coords()-np.einsum('xij,ji->x',r,p)-mol.charge*mol.atom_coords()[0]
    data['dipole_eA_origin_first_QM']=dip*param.BOHR
    tbase=time.perf_counter()-t
    if os.getenv('RELAY_HIRSHFELD','0')=='1':
        from pyscf.scf import hirshfeld
        h=hirshfeld.hirshfeld_charges(mol,p,verbose=0)
        cm=hirshfeld.cm5_charges(mol,hirshfeld=h,verbose=0)
        for name,qq in [('hirshfeld',h),('cm5',cm)]:
            qq=np.asarray(qq)
            if qq.shape!=(n,) or not np.all(np.isfinite(qq)) or abs(qq.sum()-mol.charge)>0.02:
                raise RuntimeError(f'Invalid {name} charges')
            data[name]=qq
    data['scf_converged']=np.bool_(converged)
    for key,value in data.items():
        if not np.isfinite(value).all(): raise RuntimeError(f'Nonfinite electronic property: {key}')
    data['basic_seconds']=tbase; data['analysis_seconds']=time.perf_counter()-t
    out=Path(os.environ['RELAY_CAPTURE_DIR']); out.mkdir(exist_ok=True,parents=True)
    capture.counter+=1
    dest=out/f'{capture.counter:08d}.npz'
    if dest.exists(): raise RuntimeError(f'Would overwrite {dest}')
    # Save the actual density used for all electronic observables, before the capture is committed.
    ckdir=out.parent/'wavefunctions'; ckdir.mkdir(exist_ok=True)
    ck=ckdir/dest.name
    occ=host(mf.mo_occ); coeff=host(mf.mo_coeff); eps=host(mf.mo_energy)
    if coeff.ndim!=2 or occ.ndim!=1 or coeff.shape[1]!=len(occ) or coeff.shape[0]!=p.shape[0]:
        raise RuntimeError('Unexpected restricted MO shape')
    if not all(np.isfinite(v).all() for v in (occ,coeff,eps)):
        raise RuntimeError('Nonfinite orbital checkpoint')
    keep=occ>1e-10
    wf=dict(dm=p,mo_coeff_occ=coeff[:,keep],mo_occ=occ,mo_energy=eps,
            mol_json=np.array(mol.dumps()),scf_converged=np.bool_(converged),
            energy_Eh=float(energy),xc=np.array(str(getattr(mf,'xc','unknown'))),
            embedding_status=np.array('not_exposed_by_mf'))
    mm=getattr(mf,'mm_mol',None)
    if mm is not None:
        try:
            wf['mm_coords_bohr']=host(mm.atom_coords()); wf['mm_charges']=host(mm.atom_charges())
            wf['embedding_status']=np.array('mm_mol_coordinates_and_charges')
            if hasattr(mm,'get_zetas'): wf['mm_zetas']=host(mm.get_zetas())
        except Exception as exc:
            wf['embedding_status']=np.array('mm_metadata_partial:'+str(exc))
    tmp=ck.with_suffix('.tmp.npz'); np.savez(tmp,**wf); os.replace(tmp,ck)
    temp=dest.with_suffix('.tmp.npz'); np.savez_compressed(temp,**data); os.replace(temp,dest)
    print(f'RELAY_CAPTURE {capture.counter} basic={tbase:.3f}s total={float(data["analysis_seconds"]):.3f}s',flush=True)
capture.counter=0
