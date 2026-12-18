#!/usr/bin/env python3
"""Resumable, per-segment CPU analysis. All snapshots retained, method errors explicit."""
import argparse,csv,json,os,time,hashlib,sys,traceback
from pathlib import Path
import numpy as np
from advanced import hirshfeld,iao_analysis,esp,pyramid
from relay import O,H,EDGES

def readcsv(p):
    with p.open() as f:return list(csv.DictReader(f))
def writecsv(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r)); tmp=p.with_suffix('.tmp')
    with tmp.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(tmp,p)
def atomic_json(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,allow_nan=False));os.replace(tmp,p)
def scalar(v):return float(v) if np.isfinite(v) else None

def compute(wf,base,mapping,react,level,points):
    from pyscf import gto
    mol=gto.loads(str(wf['mol_json'].item())); dm=wf['dm']; co=wf['mo_coeff_occ']; occ=wf['mo_occ']; n=mol.natm
    if n!=len(mapping) or not np.allclose(mol.atom_coords(unit='Angstrom'),base['coords_A'],atol=1e-8,rtol=0): raise ValueError('Checkpoint/capture geometry mismatch')
    if not np.array_equal(mol.atom_charges(),base['Z']) or bool(wf['scf_converged'])!=bool(base['scf_converged']): raise ValueError('Checkpoint/capture identity mismatch')
    if abs(float(wf['energy_Eh'])-float(base['energy_Eh']))>1e-10: raise ValueError('Checkpoint energy mismatch')
    S=mol.intor_symmetric('int1e_ovlp'); err=float(np.trace(dm@S)-mol.nelectron)
    if abs(err)>1e-5: raise ValueError('Checkpoint electron count mismatch')
    ix={int(r['amber_index']):i for i,r in enumerate(mapping) if r['amber_index']}; c=ix[react['C1']]
    q={}; diag={'density_electron_error':err,'hirshfeld_grid_level':level,'esp_directions_per_shell':points,'embedding_status':str(wf['embedding_status'].item())}; errors={}
    for method,fn in [('hirshfeld_cm5',lambda:hirshfeld(mol,dm,level)),('iao',lambda:iao_analysis(mol,dm,co,occ)),('esp',lambda:esp(mol,dm,points))]:
        t=time.perf_counter()
        try:
            out=fn()
            if method=='hirshfeld_cm5': q['hirshfeld'],q['cm5'],diag['hirshfeld_electron_error'],diag['hirshfeld_lost_density']=out
            elif method=='iao':q['iao'],q['iao_2s_population'],q['iao_2p_population'],diag['iao_mo_density_mismatch'],diag['iao_orbital_source']=out
            else:
                q['esp'],diag['esp_rmse_au'],diag['esp_rrms'],diag['esp_rank'],diag['esp_condition'],diag['esp_grid_points']=out
                diag['esp_quality']='screen_pass' if out[3]==n-1 and out[4]<1e5 and out[2]<.2 else 'ill_conditioned_or_large_residual'
            diag[method+'_status']='ok'
        except Exception as e:
            errors[method]=str(e);diag[method+'_status']='failed';print(f'  {method}: {e}',flush=True);traceback.print_exc()
        diag[method+'_seconds']=time.perf_counter()-t
    try:
        h=[i for i,r in enumerate(mapping) if r['resid']==mapping[c]['resid'] and r['atom']=='H1']
        if len(h)!=1: raise ValueError('Cannot identify C1 H1 in QM mapping')
        diag['C1_plane_height_A'],diag['C1_neighbor_angle_sum_deg']=pyramid(base['coords_A'],c,[ix[react['ringO5']],ix[react['ringC2']],h[0]])
        diag['pyramidalization_status']='ok'
    except Exception as e: errors['pyramidalization']=str(e);diag['pyramidalization_status']='failed'
    return {'diag':{k:scalar(v) if isinstance(v,(float,np.floating)) else v for k,v in diag.items()},'q':{k:[scalar(x) for x in v] for k,v in q.items()},'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--segment',required=True);p.add_argument('--grid-level',type=int,default=3);p.add_argument('--esp-points',type=int,default=48);p.add_argument('--tag',default='standard');p.add_argument('--retry-failed',action='store_true');a=p.parse_args()
    if a.esp_points<16 or not 1<=a.grid_level<=6: p.error('Invalid grid settings')
    if not a.tag.replace('_','').isalnum(): p.error('Invalid tag')
    import fcntl,pyscf
    root=a.results/a.segment; assert root.is_dir(),root
    with (root/f'.post_{a.tag}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg={'grid_level':a.grid_level,'esp_points':a.esp_points,'pyscf':pyscf.__version__,'code':{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('advanced.py','postprocess.py')}}
        cp=root/f'post_{a.tag}_config.json'
        if cp.exists() and json.loads(cp.read_text())!=cfg: raise SystemExit('Postprocessing protocol changed; use a different --tag')
        atomic_json(cp,cfg); total=failed=0
        for chunk in sorted(root.glob('[0-9]'*7+'_'+'[0-9]'*7)):
            if not (chunk/'COMPLETE').exists():continue
            rows=readcsv(chunk/'relay_electronic.csv'); mapping=readcsv(chunk/'atom_mapping.csv'); react=json.loads((chunk/'catalytic_atoms.json').read_text())
            cache=chunk/('advanced_'+a.tag);cache.mkdir(exist_ok=True); frameout=[];atomout=[]
            for r in rows:
                n=r['population_file']; path=cache/(Path(n).stem+'.json'); total+=1
                if path.exists(): data=json.loads(path.read_text())
                else:data=None
                if data is None or (data['errors'] and a.retry_failed):
                    print(f'{a.segment} frame {r["frame"]}',flush=True)
                    with np.load(chunk/'wavefunctions'/n,allow_pickle=False) as wf,np.load(chunk/'capture'/n,allow_pickle=False) as base:
                        data=compute(wf,base,mapping,react,a.grid_level,a.esp_points)
                    atomic_json(path,data)
                failed+=bool(data['errors']); diag=data['diag']; q=data['q']; key={k:r[k] for k in ('segment','frame','nc_time_ps','scf_status')}
                fr={**key,**diag,'advanced_errors':json.dumps(data['errors'])}; ix={int(v['amber_index']):i for i,v in enumerate(mapping) if v['amber_index']}
                labels={**O,**H,**react}
                for name,method in q.items():
                    for label,idx in labels.items():
                        if idx in ix:fr[f'{"pop" if name.startswith("iao_2") else "q"}_{name}_{label}']=method[ix[idx]]
                    if name.startswith('iao_2'):continue
                    groups={}
                    for i,v in enumerate(mapping):groups.setdefault(v['resname']+v['resid'],[]).append(i)
                    for group,indices in groups.items():fr[f'Q_{name}_{group}_QM_atoms']=sum(method[i] for i in indices)
                    fr[f'Q_{name}_pyranose_ring']=sum(method[ix[react[k]]] for k in ('C1','ringO5','ringC2','ringC3','ringC4','ringC5'))
                    fr[f'Q_{name}_acid_oxygens']=sum(method[ix[react[k]]] for k in ('acidO','acidOtherO'))
                    fr[f'Q_{name}_base_oxygens']=sum(method[ix[O[k]]] for k in ('Asp1','Asp2'))
                    fr[f'Q_{name}_link_atoms']=sum(method[i] for i,v in enumerate(mapping) if not v['amber_index'])
                    for water in ('W1','W2'):
                        fr[f'Q_{name}_{water}_fixed_atoms']=sum(method[ix[labels[k]]] for k in (water,water+'H1',water+'H2'))
                        tot=method[ix[O[water]]]
                        for h,i in H.items():
                            if i not in ix:continue
                            rr=np.array([float(r[f'r_{o}_{h}']) for o in O]); w=np.exp(-12*(rr-rr.min())); w=w/w.sum() if rr.min()<=1.45 else np.zeros(len(O))
                            tot+=method[ix[i]]*w[list(O).index(water)]
                        fr[f'Q_{name}_{water}_smooth_relayH']=tot
                frameout.append(fr)
                for i,v in enumerate(mapping):atomout.append({**key,'qm_index':i+1,**{k:v[k] for k in ('amber_index','resid','resname','atom','Z')},**{m:values[i] for m,values in q.items()}})
            writecsv(cache/'frames.csv',frameout);writecsv(cache/'atoms.csv',atomout)
        print(f'Segment {a.segment}: {total} frames, {failed} with advanced method/geometry errors',flush=True)
        if total==0 or failed:sys.exit(2)
if __name__=='__main__':main()
