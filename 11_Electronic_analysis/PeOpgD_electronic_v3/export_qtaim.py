#!/usr/bin/env python3
"""Export original occupied QM/MM wavefunctions, not reoptimized gas-phase densities."""
import argparse, csv, json, shutil
from pathlib import Path
import numpy as np

DEFAULT = ['01:1', '06:106', '07:125']

def export_one(results, outroot, spec):
    from pyscf import gto
    from pyscf.tools import molden
    segment, frame = spec.split(':')
    segment = f'{int(segment):02d}'
    frame = int(frame)
    matches = []
    for chunk in sorted((results/segment).glob('[0-9]'*7+'_'+'[0-9]'*7)):
        if not (chunk/'COMPLETE').is_file(): continue
        with (chunk/'relay_electronic.csv').open() as f:
            matches.extend((chunk,r) for r in csv.DictReader(f) if int(r['frame'])==frame)
    if len(matches)!=1: raise RuntimeError(f'{spec}: expected unique validated frame, got {len(matches)}')
    chunk,row = matches[0]
    if row['scf_status']!='converged': raise RuntimeError(f'{spec}: SCF not strictly converged')
    checkpoint = chunk/'wavefunctions'/row['population_file']
    with np.load(checkpoint,allow_pickle=False) as w:
        mol=gto.loads(w['mol_json'].item())
        dm=np.asarray(w['dm']); co=np.asarray(w['mo_coeff_occ']); occ=np.asarray(w['mo_occ']); energy=np.asarray(w['mo_energy'])
        if not bool(w['scf_converged']): raise RuntimeError('Nonconverged checkpoint')
        embedding=str(w['embedding_status'].item())
    if mol._ecpbas.size==0: mol._ecpbas=np.empty((0,8),dtype=np.int32)
    keep=occ>1e-10
    weights=occ[keep]; eps=energy[keep]
    if mol.natm!=113 or mol.nelectron!=436 or mol.charge!=-1 or mol.spin!=0: raise ValueError('Unexpected QM region')
    if co.shape!=(mol.nao_nr(),len(weights)) or not np.allclose(weights,2,atol=1e-10,rtol=0): raise ValueError('Occupied MO dimension/occupation mismatch')
    if not all(np.isfinite(v).all() for v in (dm,co,eps)): raise ValueError('Nonfinite wavefunction')
    S=mol.intor_symmetric('int1e_ovlp')
    err=float(np.trace(dm@S)-mol.nelectron)
    orth=float(np.max(np.abs(co.T@S@co-np.eye(co.shape[1]))))
    v,u=np.linalg.eigh(S)
    if v.min()<=0: raise ValueError('Nonpositive overlap eigenvalue')
    root=(u*np.sqrt(v))@u.T
    mismatch=float(np.linalg.norm(root@((co*weights)@co.T-dm)@root))
    if abs(err)>1e-5 or orth>1e-6 or mismatch>1e-6: raise ValueError(f'Wavefunction validation failed: {err}, {orth}, {mismatch}')
    out=outroot/f'{segment}_{frame:03d}'; out.mkdir(parents=True,exist_ok=True)
    # The embedded density is retained; no SCF call. Export only occupied MOs.
    molden.from_mo(mol,str(out/'embedded.molden'),co,ene=eps,occ=weights,ignore_h=False)
    shutil.copyfile(chunk/'atom_mapping.csv',out/'atom_mapping.csv')
    with (out/'atom_mapping.csv').open() as f: mapping=list(csv.DictReader(f))
    if len(mapping)!=mol.natm: raise ValueError('Atom map length mismatch')
    meta={'segment':segment,'frame':frame,'nc_time_ps':row['nc_time_ps'],'checkpoint':str(checkpoint.resolve()),'embedding_status':embedding,'scf_status':row['scf_status'],'natoms':mol.natm,'electrons':mol.nelectron,'charge':mol.charge,'nao':mol.nao_nr(),'occupied_MOs':len(weights),'density_electron_error':err,'orbital_orthogonality_error':orth,'density_reconstruction_error':mismatch}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    for n in (302,770,1202):
        (out/f'aim_{n}.cri').write_text(f'MOLECULE embedded.molden\nLOAD embedded.molden PYSCF\nREFERENCE 1\nAUTO\nINTEGRALS LEBEDEV {n}\n')
    print(f'PASS export {out}: {mol.nelectron} electrons; density error {mismatch:.3e}',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path);p.add_argument('--out',type=Path,default=Path('aim_selected'));p.add_argument('--frames',nargs='+',default=DEFAULT)
    a=p.parse_args()
    for spec in a.frames: export_one(a.results,a.out,spec)
if __name__=='__main__': main()
