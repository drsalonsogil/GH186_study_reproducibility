import argparse,csv,itertools,json,re,os,sys
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file

O={'N':8414,'W1':9323,'W2':9110,'S4':7998,'Asp1':4103,'Asp2':4104,'Alt4':8418}
H={'HN':8415,'W1H1':9324,'W1H2':9325,'W2H1':9111,'W2H2':9112,'HS4':7999,'HAlt4':8419}
REACT={'acidO':5475,'acidH':5476,'leaveO':7985,'C1':7986}
ALL={**O,**H,**REACT}
EDGES=[('N','W1'),('W1','W2'),('W2','S4'),('S4','Asp1'),('S4','Asp2'),('Alt4','N')]

def read_nc(p):
    return netcdf_file(str(p),'r',mmap=False)

def cell(length,angle):
    a,b,c=length; al,be,ga=np.deg2rad(angle)
    x=c*np.cos(be); y=c*(np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga)
    return np.array([[a,0,0],[b*np.cos(ga),b*np.sin(ga),0],[x,y,np.sqrt(c*c-x*x-y*y)]])

def minimum(v,B):
    frac=v@np.linalg.inv(B); frac-=np.rint(frac)
    # search neighboring translations, also valid for truncated octahedral cell
    best=frac@B; norm=(best**2).sum(axis=-1)
    for k in itertools.product([-1,0,1],repeat=3):
        if k==(0,0,0): continue
        cand=(frac+np.array(k))@B; d=(cand**2).sum(axis=-1)
        best=np.where((d<norm)[...,None],cand,best); norm=np.minimum(norm,d)
    return best

def ncframe(n,i):
    x=np.array(n.variables['coordinates'][i],dtype=float)
    L=np.array(n.variables['cell_lengths'][i]); A=np.array(n.variables['cell_angles'][i]); return x,L,A

def cntrl(text):
    m=re.search(r'(?ims)^\s*&cntrl\b(.*?)^\s*/\s*$',text)
    if not m: raise RuntimeError('Cannot locate original cntrl namelist')
    body=m.group(1)
    updates={'imin':5,'maxcyc':1,'irest':0,'ntpr':1,'ntwx':1,'ntwr':1000000,'ioutfm':1,'ntp':0,'ntc':1,'ntf':1,'plumed':0,'nstlim':0,'ntt':0,'gamma_ln':0.0,'ntxo':1}
    for k,v in updates.items():
        pat=rf'(?i)\b{k}\s*=\s*[^,\n/!]+'
        body,count=re.subn(pat,f'{k}={v}',body)
        if not count: body=body.rstrip() + ('' if body.rstrip().endswith(',') else ',') + f'\n  {k}={v},'
    if re.search(r'(?i)\bntr\s*=\s*[1-9]',body): raise RuntimeError('Original restraints need explicit review')
    return text[:m.start(1)]+body+'\n'+text[m.end(1):]

def plumed_original(src,dst):
    # Strict allowlist: do not execute bias, restart, output or other stateful actions.
    allowed={'UNITS','WHOLEMOLECULES','DISTANCE','ANGLE','TORSION','PUCKERING','COMBINE','CUSTOM','MATHEVAL','FUNCPATHGENERAL','PATH','PATHMSD','COORDINATION','COORDINATIONNUMBER','GROUP','CONSTANT','COM','CENTER','POSITION','FIXEDATOM','MOLINFO','FIT_TO_TEMPLATE','SORT','LESS_THAN','MORE_THAN'}
    skipped={'PRINT','METAD','PBMETAD','OPES_METAD','OPES_METAD_EXPLORE','UPPER_WALLS','LOWER_WALLS','RESTRAINT','MOVINGRESTRAINT','RESTART','FLUSH','DUMPATOMS','DUMPMASSCHARGE','DUMPDERIVATIVES'}
    blocks=[]; multi=None
    for raw in src.read_text().splitlines():
        line=raw.split('#',1)[0].strip()
        if not line: continue
        if multi is not None:
            multi.append(line)
            if line.startswith('...'):
                blocks.append(multi); multi=None
        elif line.endswith('...'): multi=[line]
        else: blocks.append([line])
    if multi: raise RuntimeError('Unclosed PLUMED block')
    keep=[]; labels=set(); args=[]
    for b in blocks:
        m=re.match(r'(?:(\w+)\s*:\s*)?(\w+)',b[0]); lab,act=m.groups(); act=act.upper()
        if act=='PRINT':
            for match in re.finditer(r'\bARG\s*=\s*([^\s]+)',' '.join(b)):
                args.extend(match.group(1).split(','))
        if act in skipped: continue
        if act not in allowed: raise RuntimeError(f'Review unsupported original PLUMED action {act}: {b[0]}')
        keep.extend(b)
        if lab: labels.add(lab)
    args=[v for v in dict.fromkeys(args) if v.split('.')[0] in labels and '*' not in v]
    if not args: raise RuntimeError('No original geometric PRINT fields found')
    keep.append('PRINT ARG='+','.join(args)+' STRIDE=1 FILE=original.colvar FMT=%16.9f')
    dst.write_text('\n'.join(keep)+'\n')

# Resolve additional catalytic atoms from the topology; no guessed AMBER IDs.
BASE_REACT=dict(REACT)

def configure_catalysis(parm,ids):
    REACT.clear(); REACT.update(BASE_REACT)
    c=parm.atoms[REACT['C1']-1]
    if c.name.strip()!='C1': raise RuntimeError(f'Expected anomeric C1, got {c}')
    for label,name in [('ringO5','O5'),('ringC2','C2'),('ringC3','C3'),('ringC4','C4'),('ringC5','C5')]:
        matches=[a for a in c.residue.atoms if a.name.strip()==name]
        if len(matches)!=1: raise RuntimeError(f'Cannot uniquely resolve {name} in C1 residue')
        REACT[label]=matches[0].idx+1
    ringO=parm.atoms[REACT['ringO5']-1]
    if ringO not in c.bond_partners: raise RuntimeError('C1–O5 not bonded in topology')
    acid=parm.atoms[REACT['acidO']-1]
    partners=[a for a in acid.bond_partners if a.atomic_number==6 and a.residue==acid.residue]
    others={a.idx+1 for carbon in partners for a in carbon.bond_partners if a.atomic_number==8 and a.idx!=acid.idx and a.residue==acid.residue}
    if len(others)!=1: raise RuntimeError('Cannot uniquely resolve second oxygen of catalytic acid; inspect topology')
    REACT['acidOtherO']=others.pop()
    ALL.clear(); ALL.update(O); ALL.update(H); ALL.update(REACT)
    for label,i in REACT.items():
        if i not in ids: raise RuntimeError(f'Catalytic atom {label} {i} not in QM region')
    return dict(REACT)

def catalytic_pairs():
    # Heavy-atom reaction, pyranose ring, acid proton and alternate acid oxygen.
    pairs=[('acidO','acidH'),('acidH','leaveO'),('leaveO','C1'),('C1','N'),
           ('C1','ringO5'),('C1','ringC2'),('ringC2','ringC3'),('ringC3','ringC4'),
           ('ringC4','ringC5'),('ringC5','ringO5'),('acidOtherO','acidH'),
           ('acidO','leaveO'),('acidOtherO','leaveO'),('leaveO','N'),
           ('ringO5','leaveO'),('ringO5','N'),('acidH','N')]
    return pairs

CAT_ANGLES=[('leaveO','C1','N'),('ringO5','C1','N'),('ringO5','C1','leaveO'),('acidO','acidH','leaveO'),('acidOtherO','acidH','leaveO')]

def prepare(seg,nc,chunk):
    inp=(seg/'qmmm.in').read_text(); (chunk/'rerun.in').write_text(cntrl(inp))
    top=seg/'system.prmtop'
    import parmed
    from parmed.amber.mask import AmberMask
    parm=parmed.load_file(str(top)); m=re.search(r"(?i)\bqmmask\s*=\s*(['\"])(.*?)\1",inp,re.S)
    if not m: raise RuntimeError('Missing qmmask')
    ids=np.where(np.asarray(AmberMask(parm,m.group(2)).Selection())!=0)[0]+1
    (chunk/'catalytic_atoms.json').write_text(json.dumps(configure_catalysis(parm,ids),indent=2)+'\n')
    for label,i in ALL.items():
        at=parm.atoms[i-1]; expect=1 if label in H or label=='acidH' else (6 if label=='C1' or label.startswith('ringC') else 8)
        if at.atomic_number!=expect: raise RuntimeError(f'Atom {label} {i} unexpected element: {at}')
        if label in {**O,**H,**REACT} and i not in ids: print(f'NOTICE {label} {i} outside QM: geometry only',flush=True)
    for label,i in {**{k:v for k,v in O.items() if k not in ['Alt4']},**{k:v for k,v in H.items() if k!='HAlt4'},**REACT}.items():
        if i not in ids: raise RuntimeError(f'Core relay atom {label} {i} not QM')
    expected={'N':'O6','HN':'H6O','S4':'O4','HS4':'H4O','Asp1':'OD1','Asp2':'OD2','Alt4':'O4','HAlt4':'H4O'}
    for label,name in expected.items():
        if parm.atoms[ALL[label]-1].name.strip()!=name: raise RuntimeError(f'Atom name mismatch {label}: {parm.atoms[ALL[label]-1].name}, expected {name}')
    for prefix,resid in [('W1',786),('W2',715)]:
        for label in [prefix,prefix+'H1',prefix+'H2']:
            at=parm.atoms[ALL[label]-1]
            if at.residue.idx+1!=resid or at.residue.name not in ('WAT','HOH'): raise RuntimeError(f'Water identity mismatch {label}: {at}')
    with (chunk/'atom_mapping.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['qm_index_assumed_1based','amber_index','resid','resname','atom','Z'])
        for j,i in enumerate(ids,1):
            at=parm.atoms[i-1];w.writerow([j,i,at.residue.idx+1,at.residue.name,at.name,at.atomic_number])
    np.save(chunk/'qm_ids.npy',ids)
    for p in seg.glob('PATH*REFERENCE*'):
        if p.is_file(): (chunk/p.name).symlink_to(p.resolve())
    plumed_original(seg/'plumed.dat',chunk/'original.dat')
    lines=['UNITS LENGTH=A TIME=ps ENERGY=kcal/mol']; labels=[]
    for ol,oi in O.items():
        for hl,hi in H.items():
            lab=f'r_{ol}_{hl}';labels.append(lab);lines.append(f'{lab}: DISTANCE ATOMS={oi},{hi}')
    for (a,i),(b,j) in itertools.combinations(O.items(),2):
        lab=f'oo_{a}_{b}';labels.append(lab);lines.append(f'{lab}: DISTANCE ATOMS={i},{j}')
    for a,b in EDGES:
        for h in H:
            lab=f'ang_{a}_{b}_{h}';labels.append(lab);lines.append(f'{lab}: ANGLE ATOMS={O[a]},{H[h]},{O[b]}')
    for a,b in catalytic_pairs():
        lab=f'r_{a}_{b}';labels.append(lab);lines.append(f'{lab}: DISTANCE ATOMS={ALL[a]},{ALL[b]}')
    for a,b,c in CAT_ANGLES:
        lab=f'ang_{a}_{b}_{c}';labels.append(lab);lines.append(f'{lab}: ANGLE ATOMS={ALL[a]},{ALL[b]},{ALL[c]}')
    lines.append('PRINT ARG='+','.join(labels)+' STRIDE=1 FILE=relay.colvar FMT=%16.9f')
    (chunk/'relay.dat').write_text('\n'.join(lines)+'\n')
    with read_nc(nc) as n,(chunk/'frames.xyz').open('w') as f:
        nf=n.variables['coordinates'].shape[0]
        for k in range(nf):
            x,L,A=ncframe(n,k); B=cell(L,A)
            f.write(f'{len(x)}\n'+' '.join(f'{b:.9f}' for b in B.ravel())+'\n')
            np.savetxt(f,x,fmt='X %.8f %.8f %.8f')

def colvar(path):
    lines=path.read_text().splitlines(); fields=next(l.split()[2:] for l in lines if l.startswith('#! FIELDS'))
    a=np.loadtxt(path,comments='#',ndmin=2)
    if a.shape[1]!=len(fields) or not np.isfinite(a).all(): raise RuntimeError(f'Invalid COLVAR {path}')
    return [dict(zip(fields,row)) for row in a]

def capture_converged(d):
    # Legacy captures passed the original strict gate.
    return bool(d['scf_converged']) if 'scf_converged' in d else True

def select_captures(caps, count):
    if len(caps) not in (count,2*count):
        raise RuntimeError(f'Unexpected SCF count: {len(caps)} for {count} frames')
    stride=len(caps)//count; selected=[]; audit=[]
    for k in range(count):
        group=caps[k*stride:(k+1)*stride]
        with np.load(group[0]) as a: c0=capture_converged(a)
        c1=None; dr=de=dp=0.0; choice=0
        if stride==2:
            with np.load(group[0]) as a,np.load(group[1]) as b:
                c1=capture_converged(b)
                if not np.array_equal(a['Z'],b['Z']) or int(a['qm_charge'])!=int(b['qm_charge']):
                    raise RuntimeError(f'Duplicate atom/charge mismatch: {group}')
                if set(a.files)!=set(b.files): raise RuntimeError(f'Duplicate property set mismatch: {group}')
                ca,cb=a['coords_A'],b['coords_A']
                dr=float(np.max(np.linalg.norm((ca-ca[0])-(cb-cb[0]),axis=1)))
                de=abs(float(a['energy_Eh'])-float(b['energy_Eh']))
                for key in ('mulliken','meta_lowdin','mayer','wiberg','hirshfeld','cm5','dipole_eA_origin_first_QM'):
                    if key not in a: continue
                    u,v=a[key],b[key]
                    if u.shape!=v.shape or not np.isfinite(u).all() or not np.isfinite(v).all():
                        raise RuntimeError(f'Invalid duplicate {key}: {group}')
                    dp=max(dp,float(np.max(np.abs(u-v))))
                if not np.isfinite([dr,de,dp]).all() or dr>1e-5:
                    raise RuntimeError(f'Duplicate geometry/nonfinite mismatch: {group}')
                if c0 and c1 and (de>1e-7 or dp>1e-4):
                    raise RuntimeError(f'Non-equivalent converged duplicate {group}: dE={de} dprop={dp}')
                if not c0 and c1: choice=1
        selected_ok=c0 if choice==0 else c1
        status='converged' if selected_ok else 'provisional_nonconverged'
        selected.append(group[choice]); audit.append(dict(selected=group[choice].name,
            duplicate=group[1-choice].name if stride==2 else '',max_dE_Eh=de,max_dcoords_A=dr,max_dpopulation=dp,
            first_converged=int(c0),second_converged='' if c1 is None else int(c1),scf_status=status))
        if not selected_ok: print(f'RELAY_PROVISIONAL frame_in_chunk={k+1} dE_duplicate={de:.3e} dprop_duplicate={dp:.3e}',flush=True)
    return selected,audit

def finish(chunk,source,start,stop,seg):
    REACT.clear(); REACT.update(json.loads((chunk/'catalytic_atoms.json').read_text()))
    ALL.clear(); ALL.update(O); ALL.update(H); ALL.update(REACT)
    ids=np.load(chunk/'qm_ids.npy'); nreal=len(ids)
    geo=colvar(chunk/'relay.colvar'); cv=colvar(chunk/'original.colvar'); caps=sorted(p for p in (chunk/'capture').glob('*.npz') if re.fullmatch(r'\d{8}\.npz',p.name))
    count=stop-start+1
    if len(geo)!=count or len(cv)!=count: raise RuntimeError(f'Frame count mismatch requested={count} relay={len(geo)} CV={len(cv)} SCF={len(caps)}')
    caps,audit=select_captures(caps,count)
    print(f'Validated {len(caps)} selected electronic captures; duplicate audit enabled',flush=True)
    rows=[]; atomic_rows=[]; mapping=None
    with (chunk/'atom_mapping.csv').open() as f: all_atomrows=list(csv.DictReader(f))
    atomrows=[ar for ar in all_atomrows if ar['amber_index']]
    if len(atomrows)!=nreal: raise RuntimeError('Physical atom mapping count mismatch')
    residues={}
    for ar in atomrows: residues.setdefault(ar['resname']+ar['resid'],[]).append(int(ar['qm_index_assumed_1based'])-1)
    with read_nc(source) as n,read_nc(chunk/'frames.nc') as sub:
        for k,(g,c,p) in enumerate(zip(geo,cv,caps)):
            j=start-1+k; x,L,A=ncframe(n,j); y,L2,A2=ncframe(sub,k); B=cell(L,A)
            if not(np.allclose(x,y,atol=2e-4) and np.allclose(L,L2,atol=2e-4) and np.allclose(A,A2,atol=2e-4)): raise RuntimeError('CPPTRAJ altered geometry/box')
            with np.load(p) as d:
                qm=d['coords_A']; real=x[ids-1]
                # AMBER physical QM centres normally precede appended link atoms.
                # Verify each by relative PBC geometry (translation invariant).
                if len(qm)<nreal: raise RuntimeError('Fewer QM centres than mask')
                if not np.array_equal(d['Z'][:nreal],[int(ar['Z']) for ar in atomrows]): raise RuntimeError('QM element order mismatch')
                err=np.linalg.norm(minimum((qm[:nreal]-qm[0])-(real-real[0]),B),axis=1).max()
                if err>0.003: raise RuntimeError(f'QM frame/atom order mismatch segment {seg} frame {j+1}: {err} A')
                if mapping is None:
                    mapping={i:ii for ii,i in enumerate(ids)}
                    # Rebuild mapping idempotently on a resumed validation.
                    with (chunk/'atom_mapping.csv').open('w') as f:
                        w=csv.DictWriter(f,fieldnames=list(atomrows[0])); w.writeheader(); w.writerows(atomrows)
                        for ii in range(nreal,len(qm)): w.writerow(dict(qm_index_assumed_1based=ii+1,amber_index='',resid='',resname='LINK',atom='LINK',Z=int(d['Z'][ii])))
                row={'segment':seg,'frame':j+1,'nc_time_ps':float(n.variables['time'][j]),'source_nc':str(source),'population_file':p.name,'qm_mapping_error_A':err,'energy_Eh':float(d['energy_Eh']),'analysis_seconds':float(d['analysis_seconds'])}
                row['scf_status']=audit[k]['scf_status']
                if 'dipole_eA_origin_first_QM' in d:
                    for axis,value in zip('xyz',d['dipole_eA_origin_first_QM']): row[f'dipole_{axis}_eA_origin_first_QM']=float(value)
                row.update({'cv_'+a:b for a,b in c.items() if a!='time'});row.update({a:b for a,b in g.items() if a!='time'})
                # Independently validate the units/PBC of the PLUMED relay geometry.
                for a,i in O.items():
                    for b,h in H.items():
                        v=np.linalg.norm(minimum(x[i-1]-x[h-1],B))
                        if abs(v-g[f'r_{a}_{b}'])>0.003: raise RuntimeError(f'PLUMED geometry mismatch {a} {b}')
                for a,b in catalytic_pairs():
                    v=np.linalg.norm(minimum(x[ALL[a]-1]-x[ALL[b]-1],B))
                    if abs(v-g[f'r_{a}_{b}'])>0.003: raise RuntimeError(f'PLUMED catalytic geometry mismatch {a} {b}')
                row['delta_acid_to_leaving']=g['r_acidO_acidH']-g['r_acidH_leaveO']
                row['delta_glycosidic']=g['r_leaveO_C1']-g['r_C1_N']
                weights={}
                for h in H:
                    rr=np.array([g[f'r_{a}_{h}'] for a in O]); nearest=int(rr.argmin())
                    row[f'owner_{h}']=list(O)[nearest] if rr.min()<=1.45 else 'unassigned'
                    row[f'nearest_O_distance_{h}']=rr.min()
                    ww=np.exp(-12*(rr-rr.min())); weights[h]=ww/ww.sum() if rr.min()<=1.45 else np.zeros(len(O))
                for a in O:
                    row['coordH_'+a]=sum(1/(1+(g[f'r_{a}_{h}']/1.25)**8) for h in H)
                for a,b in EDGES:
                    for h in H: row[f'delta_{a}_{b}_{h}']=g[f'r_{a}_{h}']-g[f'r_{b}_{h}']
                for method in ('mulliken','meta_lowdin','hirshfeld','cm5'):
                    if method not in d:continue
                    q=d[method]
                    for res,ix in residues.items(): row[f'Q_{method}_{res}_QM_atoms']=float(q[ix].sum())
                    row[f'Q_{method}_link_atoms']=float(q[nreal:].sum())
                    for name,group in [('pyranose_ring',['C1','ringC2','ringC3','ringC4','ringC5','ringO5']),('acid_oxygens',['acidO','acidOtherO']),('base_oxygens',['Asp1','Asp2'])]:
                        row[f'Q_{method}_{name}']=float(sum(q[mapping[ALL[a]]] for a in group))
                    for name,i in ALL.items(): row[f'q_{method}_{name}']=q[mapping[i]] if i in mapping else np.nan
                    for name,group in [('W1',[9323,9324,9325]),('W2',[9110,9111,9112])]:
                        row[f'Q_{method}_{name}_fixed_atoms']=sum(q[mapping[i]] for i in group)
                        idx=list(O).index(name)
                        row[f'Q_{method}_{name}_smooth_relayH']=q[mapping[O[name]]]+sum(q[mapping[i]]*weights[h][idx] for h,i in H.items() if i in mapping)
                for ii in range(len(qm)):
                    ar=atomrows[ii] if ii<nreal else {'amber_index':'','resid':'','resname':'LINK','atom':'LINK'}
                    atomic_rows.append(dict(segment=seg,frame=j+1,nc_time_ps=row['nc_time_ps'],qm_index=ii+1,amber_index=ar['amber_index'],resid=ar['resid'],resname=ar['resname'],atom=ar['atom'],Z=int(d['Z'][ii]),**{m:float(d[m][ii]) if m in d else '' for m in ('mulliken','meta_lowdin','hirshfeld','cm5')}))
                for method in ('mayer','wiberg'):
                    mat=d[method]
                    for a,i in O.items():
                        for b,h in H.items(): row[f'{method}_{a}_{b}']=mat[mapping[i],mapping[h]] if i in mapping and h in mapping else np.nan
                    for a,b in catalytic_pairs():
                        row[f'{method}_{a}_{b}']=mat[mapping[ALL[a]],mapping[ALL[b]]]
                rows.append(row)
    with (chunk/'relay_electronic.csv.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (chunk/'relay_electronic.csv.tmp').rename(chunk/'relay_electronic.csv')
    with (chunk/'atomic_charges.csv.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(atomic_rows[0]));w.writeheader();w.writerows(atomic_rows)
    (chunk/'atomic_charges.csv.tmp').rename(chunk/'atomic_charges.csv')
    with (chunk/'capture_audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['frame']+list(audit[0]));w.writeheader()
        for k,info in enumerate(audit):w.writerow(dict(frame=start+k,**info))
    (chunk/'COMPLETE').write_text(f'{count}\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('count');a.add_argument('nc',type=Path)
    a=sub.add_parser('prepare');a.add_argument('seg',type=Path);a.add_argument('nc',type=Path);a.add_argument('chunk',type=Path)
    a=sub.add_parser('finish');a.add_argument('chunk',type=Path);a.add_argument('source',type=Path);a.add_argument('start',type=int);a.add_argument('stop',type=int);a.add_argument('seg')
    a=p.parse_args()
    if a.action=='count':
        with read_nc(a.nc) as n: print(n.variables['coordinates'].shape[0])
    elif a.action=='prepare': prepare(a.seg,a.nc,a.chunk)
    else: finish(a.chunk,a.source,a.start,a.stop,a.seg)
