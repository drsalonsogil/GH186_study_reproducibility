"""CPU-side density analyses for the *embedded* QM-region density.
No external MM potential is fitted; no SCF or geometry optimization is performed.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import null_space

# CM5PAC 2015 parameters for H,C,N,O,S (Marenich et al., JCTC 2012, DOI 10.1021/ct200866d).
# Explicitly reject other elements unless native PySCF CM5 is available.
RAD={1:.32,6:.75,7:.71,8:.64,16:1.04}
D={1:.0056,6:-.0446,7:-.1072,8:-.0802,16:-.0565}
PAIR={(1,6):.0502,(1,7):.1747,(1,8):.1671,(6,7):.0556,(6,8):.0234,(7,8):-.0346}
VDW={1:1.20,6:1.70,7:1.55,8:1.52,16:1.80}

def cm5_fallback(z,xyz,q):
    z=np.asarray(z,int); r=np.array([RAD[i] for i in z]); d=np.array([D[i] for i in z]); t=d[:,None]-d[None,:]
    for (a,b),v in PAIR.items():
        mask=(z[:,None]==a)&(z[None,:]==b); t[mask]=v; t[mask.T]=-v
    w=np.exp(-2.474*(cdist(xyz,xyz)-r[:,None]-r[None,:])); np.fill_diagonal(w,0)
    return q+np.sum(w*t,axis=1)

def check_q(q,mol,tol=1e-5):
    q=np.asarray(q,float)
    if q.shape!=(mol.natm,) or not np.isfinite(q).all() or abs(q.sum()-mol.charge)>tol:
        raise ValueError(f'Charge conservation failed: {q.sum()} versus {mol.charge}')
    return q

_ref_cache={}
def hirshfeld(mol,dm,level):
    # Neutral spherical atomic HF reference densities in the molecular AO basis.
    # Same stockholder prescription as PySCF's native Hirshfeld implementation.
    from pyscf.dft import gen_grid,numint
    from pyscf.scf import hf
    # PySCF Mole.dumps/loads converts an empty (0, BAS_SLOTS) ECP table
    # to an array of shape (0,). atom_hf indexes it as a 2-D table.
    # Repair ONLY empty metadata; no AO basis, geometry or density changes.
    if np.asarray(mol._ecpbas).size == 0:
        mol._ecpbas = np.empty((0, mol._bas.shape[1]), dtype=np.int32)
    grid=gen_grid.Grids(mol); grid.level=level; grid.build(with_non0tab=True)
    # The reference matrices are translation invariant for a fixed atom/basis order.
    key=(tuple(mol.atom_symbol(i) for i in range(mol.natm)),repr(mol._basis),bool(mol.cart))
    if key not in _ref_cache:
        ref = np.asarray(hf.init_guess_by_atom(mol))
        if ref.shape != (mol.nao_nr(), mol.nao_nr()):
            raise ValueError(f'Unexpected atomic reference density shape {ref.shape}')
        # Check that every neutral atomic reference integrates to its own Z.
        overlap = mol.intor_symmetric('int1e_ovlp')
        for i, (l, h) in enumerate(mol.aoslice_by_atom()[:, 2:]):
            nref = np.einsum('ij,ji->', ref[l:h,l:h], overlap[l:h,l:h])
            if abs(nref - mol.atom_charge(i)) > 1e-5:
                raise ValueError(f'Atomic reference {i} electron count {nref} != {mol.atom_charge(i)}')
        _ref_cache[key] = ref
    ref=_ref_cache[key]; slices=mol.aoslice_by_atom()[:,2:]; ni=numint.NumInt(); pop=np.zeros(mol.natm)
    ne=0.; lost=0.
    for ao,mask,w,coords in ni.block_loop(mol,grid,mol.nao_nr(),0,1000):
        rho=ni.eval_rho(mol,ao,dm,mask,'LDA',hermi=1)
        atomrho=np.empty((len(w),mol.natm))
        for i,(l,h) in enumerate(slices):
            v=ao[:,l:h]; atomrho[:,i]=np.maximum(np.einsum('gi,gi->g',v@ref[l:h,l:h],v),0.)
        den=atomrho.sum(axis=1); good=den>1e-20; rw=rho*w; ne+=rw.sum(); lost+=abs(rw[~good]).sum()
        pop+=atomrho[good].T@(rw[good]/den[good])
    q=mol.atom_charges()-pop
    # Do NOT renormalize quadrature errors away.
    check_q(q,mol,0.02)
    if lost>1e-4 or abs(ne-mol.nelectron)>0.02: raise ValueError(f'Hirshfeld integration error {ne-mol.nelectron}, lost {lost}')
    try:
        from pyscf.scf.hirshfeld import cm5_charges
    except ImportError:
        cm=cm5_fallback(mol.atom_charges(),mol.atom_coords(unit='Angstrom'),q)
    else:
        cm=cm5_charges(mol,hirshfeld=q,verbose=0)
    return q,check_q(cm,mol,0.02),float(ne-mol.nelectron),float(lost)

def occupied(mol,dm,co,occ,s):
    # Validate that the saved occupied orbitals actually generate the captured density.
    weights=occ[occ>1e-10]; p=(co*weights)@co.T
    e,u=np.linalg.eigh(s); root=(u*np.sqrt(e))@u.T
    mismatch=np.linalg.norm(root@(p-dm)@root)
    if mismatch<1e-6 and np.allclose(weights,2,atol=1e-8): return co,float(mismatch),'saved_MO'
    # Provisional SCF may return a different density from the last MO coefficients.
    # Only use a natural occupied space if that density is genuinely idempotent.
    v,c=np.linalg.eigh(root@dm@root); n=mol.nelectron//2
    if np.max(abs(v[:-n]))>1e-5 or np.max(abs(v[-n:]-2))>1e-5:
        raise ValueError(f'Captured density not closed-shell idempotent; MO mismatch {mismatch}')
    inv=(u/np.sqrt(e))@u.T
    return inv@c[:,-n:],float(mismatch),'density_natural_orbitals'

def iao_analysis(mol,dm,co,occ):
    from pyscf.lo import iao,orth
    s=mol.intor_symmetric('int1e_ovlp'); c,mismatch,source=occupied(mol,dm,co,occ,s)
    a=orth.vec_lowdin(iao.iao(mol,c,minao='minao'),s)
    if np.max(abs(a.T@s@a-np.eye(a.shape[1])))>1e-6: raise ValueError('IAO orthogonality failed')
    pop=np.diag(a.T@s@dm@s@a); ref=iao.reference_mol(mol,minao='minao'); labels=ref.ao_labels(fmt=False)
    if len(labels)!=len(pop): raise ValueError('IAO label mismatch')
    q=mol.atom_charges().astype(float); s2=np.full(mol.natm,np.nan); p2=s2.copy()
    for i,_,shell,_ in labels:
        if shell=='2s': s2[i]=0.
        if shell=='2p': p2[i]=0.
    for (i,_,shell,_),v in zip(labels,pop):
        q[i]-=v
        if shell=='2s': s2[i]+=v
        if shell=='2p': p2[i]+=v
    return check_q(q,mol),s2,p2,mismatch,source

def shell_points(xyz,z,n):
    # Deterministic Fibonacci sphere, multiple vdW shells; cull buried points.
    i=np.arange(n)+.5; zz=1-2*i/n; phi=np.pi*(3-np.sqrt(5))*i
    unit=np.column_stack((np.sqrt(1-zz**2)*np.cos(phi),np.sqrt(1-zz**2)*np.sin(phi),zz))
    r=np.array([VDW[int(a)] for a in z]); pts=[]
    for scale in (1.4,1.6,1.8):
        p=(xyz[:,None,:]+scale*r[:,None,None]*unit[None,:,:]).reshape(-1,3)
        pts.append(p[np.all(cdist(p,xyz)>=scale*r[None,:]-1e-8,axis=1)])
    return np.concatenate(pts)

def constrained_fit(A,v,charge):
    # Equality-constrained least squares, solved in the null space of sum(q)=Q.
    n=A.shape[1]; q0=np.full(n,charge/n); basis=null_space(np.ones((1,n)))
    x,_,rank,s=np.linalg.lstsq(A@basis,v-A@q0,rcond=1e-10); q=q0+basis@x
    err=A@q-v; cond=float(s[0]/s[-1]) if len(s) and s[-1]>0 else float('inf')
    return q,float(np.sqrt(np.mean(err**2))),float(np.sqrt(np.mean(err**2))/max(np.sqrt(np.mean(v**2)),1e-15)),int(rank),cond

def esp(mol,dm,n):
    from pyscf import gto,df,lib
    BOHR = lib.param.BOHR
    xyz=mol.atom_coords(unit='Angstrom'); z=mol.atom_charges(); pts=shell_points(xyz,z,n)/BOHR
    A=1/cdist(pts,mol.atom_coords()); v=A@z; p=lib.pack_tril(dm+dm.T-np.diag(np.diag(dm)))
    for lo in range(0,len(pts),64):
        hi=min(lo+64,len(pts)); fake=gto.fakemol_for_charges(pts[lo:hi]); ints=df.incore.aux_e2(mol,fake,aosym='s2ij')
        if ints.shape!=(len(p),hi-lo): raise ValueError(f'Unexpected ESP integral shape {ints.shape}')
        v[lo:hi]-=p@ints
    q,rms,rrms,rank,cond=constrained_fit(A,v,mol.charge)
    return check_q(q,mol),rms,rrms,rank,cond,len(pts)

def pyramid(xyz,c,neighbors):
    v=xyz[np.asarray(neighbors)]-xyz[c]; normal=np.cross(v[1]-v[0],v[2]-v[0]); norm=np.linalg.norm(normal)
    if norm<1e-10: raise ValueError('Degenerate C1 neighbor plane')
    height=abs(v[0]@normal/norm); u=v/np.linalg.norm(v,axis=1)[:,None]
    angles=sum(np.degrees(np.arccos(np.clip(u[i]@u[j],-1,1))) for i,j in [(0,1),(0,2),(1,2)])
    return float(height),float(angles)
