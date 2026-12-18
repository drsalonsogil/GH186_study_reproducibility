#!/usr/bin/env python3
"""Patch PeOpgD Electronic Analysis V3 CPU compatibility and test saved checkpoints.
Run from the installed PeOpgD_electronic_v3 directory. No GPU files are changed.
"""
import argparse
import ast
import csv
import json
from pathlib import Path
import shutil
import sys

OLD_REF = '    if key not in _ref_cache: _ref_cache[key]=np.asarray(hf.init_guess_by_atom(mol))'
NEW_REF = '''    if key not in _ref_cache:
        ref = np.asarray(hf.init_guess_by_atom(mol))
        if ref.shape != (mol.nao_nr(), mol.nao_nr()):
            raise ValueError(f'Unexpected atomic reference density shape {ref.shape}')
        # Check that every neutral atomic reference integrates to its own Z.
        overlap = mol.intor_symmetric('int1e_ovlp')
        for i, (l, h) in enumerate(mol.aoslice_by_atom()[:, 2:]):
            nref = np.einsum('ij,ji->', ref[l:h,l:h], overlap[l:h,l:h])
            if abs(nref - mol.atom_charge(i)) > 1e-5:
                raise ValueError(f'Atomic reference {i} electron count {nref} != {mol.atom_charge(i)}')
        _ref_cache[key] = ref'''
OLD_GRID = '    from pyscf.scf import hf\n    grid=gen_grid.Grids(mol);'
NEW_GRID = '''    from pyscf.scf import hf
    # PySCF Mole.dumps/loads converts an empty (0, BAS_SLOTS) ECP table
    # to an array of shape (0,). atom_hf indexes it as a 2-D table.
    # Repair ONLY empty metadata; no AO basis, geometry or density changes.
    if np.asarray(mol._ecpbas).size == 0:
        mol._ecpbas = np.empty((0, mol._bas.shape[1]), dtype=np.int32)
    grid=gen_grid.Grids(mol);'''

def replace_once(src, old, new):
    if src.count(new) == 1:
        return src
    if src.count(old) != 1:
        raise RuntimeError('Unrecognized original code: '+old[:100])
    return src.replace(old,new,1)

def apply():
    root=Path.cwd()
    p=root/'advanced.py'; s=p.read_text()
    s=replace_once(s,OLD_GRID,NEW_GRID)
    s=replace_once(s,OLD_REF,NEW_REF)
    s=replace_once(s,'    from pyscf.lib.param import BOHR','    BOHR = lib.param.BOHR')
    p2=root/'postprocess.py'; t=p2.read_text()
    t=replace_once(t,'import argparse,csv,json,os,time,hashlib,sys','import argparse,csv,json,os,time,hashlib,sys,traceback')
    t=replace_once(t,"errors[method]=str(e);diag[method+'_status']='failed';print(f'  {method}: {e}',flush=True)","errors[method]=str(e);diag[method+'_status']='failed';print(f'  {method}: {e}',flush=True);traceback.print_exc()")
    p3=root/'progress.py'; u=p3.read_text()
    u=replace_once(u,"p.add_argument('results',type=Path);a=p.parse_args()","p.add_argument('results',type=Path);p.add_argument('--tag',default='standard');a=p.parse_args()")
    u=replace_once(u,"ch/'advanced_standard/frames.csv'","ch/f'advanced_{a.tag}/frames.csv'") if u.count("ch/'advanced_standard/frames.csv'")==1 else u.replace("ch/'advanced_standard/frames.csv'","ch/f'advanced_{a.tag}/frames.csv'")
    # Validate all modified sources before installing any of them.
    for path,src in ((p,s),(p2,t),(p3,u)):ast.parse(src,filename=str(path))
    for path,src in ((p,s),(p2,t),(p3,u)):
        if path.read_text()==src: print('Already patched:',path.name); continue
        backup=path.with_name(path.name+'.pre_v3fix')
        if not backup.exists():shutil.copy2(path,backup)
        tmp=path.with_name(path.name+'.v3fix.tmp');tmp.write_text(src);tmp.replace(path)
        print('Patched:',path.name,'; backup:',backup.name)
    print('Use TAG=standard_v3fix for all corrected production jobs.')
    print('Original standard caches and all GPU checkpoints have been left untouched.')

def test(results,segment,frame,level,points):
    import numpy as np
    import pyscf
    from pyscf import gto
    from postprocess import compute,readcsv
    root=results/segment
    matches=[]
    for chunk in sorted(root.glob('[0-9]'*7+'_'+'[0-9]'*7)):
        if not (chunk/'COMPLETE').exists():continue
        matches.extend((chunk,r) for r in readcsv(chunk/'relay_electronic.csv') if int(r['frame'])==frame)
    if len(matches)!=1:raise RuntimeError(f'Expected one validated checkpoint, got {len(matches)}')
    chunk,row=matches[0]; n=row['population_file']; mapping=readcsv(chunk/'atom_mapping.csv'); react=json.loads((chunk/'catalytic_atoms.json').read_text())
    print('PySCF',pyscf.__version__,'segment',segment,'frame',frame,'SCF',row['scf_status'],flush=True)
    with np.load(chunk/'wavefunctions'/n,allow_pickle=False) as wf,np.load(chunk/'capture'/n,allow_pickle=False) as base:
        mol=gto.loads(str(wf['mol_json'].item()))
        print('Loaded ECP array:',np.asarray(mol._ecpbas).shape,'AO basis:',mol._bas.shape,'DM:',wf['dm'].shape,flush=True)
        data=compute(wf,base,mapping,react,level,points)
        q=data['q']; diag=data['diag']; errors=data['errors']
        print(json.dumps(diag,indent=2),flush=True)
        if errors:raise RuntimeError('Population test failed: '+json.dumps(errors))
        ix={int(r['amber_index']):i for i,r in enumerate(mapping) if r['amber_index']}
        print('METHOD              SUM(q)          C1          O5',flush=True)
        for method in ('hirshfeld','cm5','iao','esp'):
            vals=np.asarray(q[method],float)
            if vals.shape!=(mol.natm,) or not np.isfinite(vals).all():raise RuntimeError(method+' has missing/nonfinite charges')
            if abs(vals.sum()-mol.charge)>(0.02 if method in ('hirshfeld','cm5') else 1e-5):raise RuntimeError(method+' charge conservation failure')
            print(f'{method:15s} {vals.sum():12.7f} {vals[ix[react["C1"]]]:11.6f} {vals[ix[react["ringO5"]]]:11.6f}',flush=True)
        for method in ('iao_2s_population','iao_2p_population'):
            vals=q[method]
            for k in ('C1','ringO5'):
                if vals[ix[react[k]]] is None:raise RuntimeError(f'Missing {method} for {k}')
        if diag['esp_rank'] != mol.natm-1:raise RuntimeError('ESP rank deficient')
        if diag['esp_quality']!='screen_pass':print('WARNING: ESP quality flag:',diag['esp_quality'],flush=True)
        # Verify packed three-center ESP contraction at an independent point.
        from pyscf import df,lib
        dm=wf['dm']; xyz=mol.atom_coords(); point=xyz.max(axis=0)+3.0
        fake=gto.fakemol_for_charges(point.reshape(1,3))
        ints=df.incore.aux_e2(mol,fake,aosym='s2ij')
        packed=lib.pack_tril(dm+dm.T-np.diag(np.diag(dm)))
        v1=float((packed@ints).item())
        with mol.with_rinv_origin(point):v2=float(np.einsum('ij,ji->',dm,mol.intor('int1e_rinv')))
        print('ESP integral cross-check absolute error:',abs(v1-v2),flush=True)
        if abs(v1-v2)>1e-7:raise RuntimeError('ESP packed integral cross-check failed')
    print('PASS: all advanced methods returned finite charges; no cache or checkpoint changed.',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('apply');t=sub.add_parser('test');t.add_argument('results',type=Path);t.add_argument('segment');t.add_argument('frame',type=int);t.add_argument('--grid-level',type=int,default=3);t.add_argument('--esp-points',type=int,default=48)
    a=p.parse_args()
    if a.cmd=='apply':apply()
    else:test(a.results,a.segment,a.frame,a.grid_level,a.esp_points)
if __name__=='__main__':main()
