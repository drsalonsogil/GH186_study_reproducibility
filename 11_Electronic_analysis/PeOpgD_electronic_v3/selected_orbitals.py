#!/usr/bin/env python3
"""IBO populations and optional ELF/density cubes from one selected wavefunction."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from advanced import occupied

def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('segment');p.add_argument('frame',type=int);p.add_argument('--out',type=Path,required=True);p.add_argument('--elf',action='store_true');p.add_argument('--density',action='store_true');p.add_argument('--resolution',type=float,default=.25,help='Bohr');p.add_argument('--orbital',type=int,nargs='*',default=[],help='1-based IBO numbers to export as cubes');a=p.parse_args()
    from pyscf import gto,lo
    from pyscf.tools import cubegen
    from pyscf.dft import numint
    matches=[]
    for d in (a.results/a.segment).glob('[0-9]'*7+'_'+'[0-9]'*7):
        if not (d/'COMPLETE').exists():continue
        with (d/'relay_electronic.csv').open() as f:
            matches.extend((d,r) for r in csv.DictReader(f) if int(r['frame'])==a.frame)
    if len(matches)!=1:raise SystemExit(f'Expected unique validated frame, found {len(matches)}')
    d,r=matches[0];a.out.mkdir(parents=True,exist_ok=True)
    with np.load(d/'wavefunctions'/r['population_file'],allow_pickle=False) as w:
        mol=gto.loads(w['mol_json'].item());dm=w['dm'];co=w['mo_coeff_occ'];occ=w['mo_occ']
    s=mol.intor_symmetric('int1e_ovlp');c,err,source=occupied(mol,dm,co,occ,s)
    ia=lo.orth.vec_lowdin(lo.iao.iao(mol,c),s); ib=lo.ibo.ibo(mol,c,iaos=ia,verbose=0)
    if np.max(abs(ib.T@s@ib-np.eye(ib.shape[1])))>1e-6 or np.linalg.norm(2*ib@ib.T-2*c@c.T)>1e-6:raise RuntimeError('IBO space validation failed')
    labels=lo.iao.reference_mol(mol).ao_labels(fmt=False); pop=2*(ia.T@s@ib)**2
    with (d/'atom_mapping.csv').open() as f: mapping=list(csv.DictReader(f))
    with (a.out/'ibo_atomic_populations.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['ibo','qm_index','amber_index','resid','resname','atom','population_e'])
        for j in range(ib.shape[1]):
            for i,v in enumerate(mapping):w.writerow([j+1,i+1,v['amber_index'],v['resid'],v['resname'],v['atom'],sum(pop[k,j] for k,lab in enumerate(labels) if lab[0]==i)])
    np.savez(a.out/'ibo_coefficients.npz',coeff=ib,mol_json=mol.dumps());(a.out/'metadata.json').write_text(json.dumps({'segment':a.segment,'frame':a.frame,'scf_status':r['scf_status'],'orbital_source':source,'mo_density_mismatch':err,'resolution_bohr':a.resolution},indent=2))
    for i in a.orbital:
        if not 1<=i<=ib.shape[1]:raise ValueError(i)
        cubegen.orbital(mol,str(a.out/f'IBO_{i:03}.cube'),ib[:,i-1],resolution=a.resolution)
    if a.density:cubegen.density(mol,str(a.out/'density.cube'),dm,resolution=a.resolution)
    if a.elf:
        cc=cubegen.Cube(mol,resolution=a.resolution,margin=3.0);xyz=cc.get_coords();elf=np.zeros(len(xyz))
        for j in range(0,len(xyz),2000):
            sl=slice(j,j+2000);ao=numint.eval_ao(mol,xyz[sl],deriv=1);rho=numint.eval_rho(mol,ao,dm,xctype='MGGA',hermi=1,with_lapl=False)
            n=rho[0];good=n>1e-8;d=rho[-1][good]-(rho[1:4,good]**2).sum(axis=0)/(8*n[good]);dh=.3*(3*np.pi**2)**(2/3)*n[good]**(5/3);v=np.zeros(len(n));v[good]=1/(1+(np.maximum(d,0)/dh)**2);elf[sl]=v
        cc.write(elf.reshape(cc.nx,cc.ny,cc.nz),str(a.out/'ELF.cube'),comment='Closed-shell ELF; density cutoff 1e-8 e/bohr^3')
if __name__=='__main__':main()
