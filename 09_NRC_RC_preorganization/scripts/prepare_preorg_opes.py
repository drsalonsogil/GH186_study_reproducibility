#!/usr/bin/env python3
"""Generate fresh OPES input files for the two existing PREORG walkers."""
import argparse
import re
import shutil
import tempfile
import hashlib
import json
from pathlib import Path

# Common US/04 reference, reconstructed from PREORGANIZATION t=0.
CONTACTS = [
    ('attack', 'q_attack', 'q_attack', 0.97737),
    ('acid', 'q_acid', 'q_acid', 0.901518),
    ('relay', 'hb_8414_9323', 'hb_8414_9110', 0.855347),
    ('relay', 'hb_9323_9110', 'hb_9110_9323', 0.879181),
    ('relay', 'hb_9110_7998', 'hb_9323_7998', 0.904924),
    ('relay', 'base_union', 'base_union', 0.36367853072199996),
    ('aux', 'hb_1102_7973', 'hb_1102_7973', 0.930449),
    ('aux', 'hb_2307_8027', 'hb_2307_8027', 0.576737),
    ('aux', 'hb_2310_8002', 'hb_2310_8002', 0.856096),
    ('aux', 'hb_2469_7977', 'hb_2469_7977', 0.847824),
    ('aux', 'hb_4095_3782', 'hb_4095_3782', 0.849092),
    ('aux', 'hb_4114_4106', 'hb_4114_4106', 0.523497),
    ('aux', 'hb_4935_8372', 'hb_4935_8372', 0.55885),
    ('aux', 'hb_5030_4103', 'hb_5030_4103', 0.841382),
    ('aux', 'hb_5030_7998', 'hb_5030_7998', 0.721299),
    ('aux', 'hb_5033_8002', 'hb_5033_8002', 0.83863),
    ('aux', 'hb_7851_7952', 'hb_7851_7952', 0.707304),
    ('aux', 'hb_7914_5478', 'hb_7914_5478', 0.907531),
    ('aux', 'hb_7939_7967', 'hb_7939_7967', 0.336072),
    ('aux', 'hb_7956_5451', 'hb_7956_5451', 0.809058),
    ('aux', 'hb_7973_2221', 'hb_7973_2221', 0.904671),
    ('aux', 'hb_7994_5437', 'hb_7994_5437', 0.912599),
    ('aux', 'hb_8002_8030', 'hb_8002_8030', 0.912631),
    ('aux', 'hb_8015_8418', 'hb_8015_8418', 0.79471),
    ('aux', 'hb_8019_1102', 'hb_8019_1102', 0.593668),
    ('aux', 'hb_8023_8051', 'hb_8023_8051', 0.892177),
    ('aux', 'hb_8036_8376', 'hb_8036_8376', 0.684394),
    ('aux', 'hb_8338_8366', 'hb_8338_8366', 0.898835),
    ('aux', 'hb_8359_8387', 'hb_8359_8387', 0.910515),
    ('aux', 'hb_8372_4902', 'hb_8372_4902', 0.217391),
    ('aux', 'hb_8372_4903', 'hb_8372_4903', 0.912593),
    ('aux', 'hb_8376_5434', 'hb_8376_5434', 0.877813),
    ('aux', 'hb_8380_8405', 'hb_8380_8405', 0.30844),
    ('aux', 'hb_8380_8408', 'hb_8380_8408', 0.348225),
    ('aux', 'hb_8393_8355', 'hb_8393_8355', 0.306367),
    ('aux', 'hb_8393_8359', 'hb_8393_8359', 0.705693),
    ('aux', 'hb_8401_8426', 'hb_8401_8426', 0.930606),
    ('aux', 'hb_8418_7960', 'hb_8418_7960', 0.529573),
    ('aux', 'hb_8422_7956', 'hb_8422_7956', 0.154494),
    ('aux', 'hb_9110_4975', 'hb_9323_4975', 0.727747),
    ('aux', 'hb_9323_8376', 'hb_9110_8376', 0.827885),
]

def build(text, barrier=10., sigma=0.75, walls=True):
    lines=text.splitlines()
    active=[l.split('#',1)[0].strip() for l in lines]
    labels={}
    for i,line in enumerate(active):
        m=re.match(r'^([\w]+):\s+(\w+)\b',line)
        if m:
            if m[1] in labels: raise ValueError(f'Duplicate label {m[1]}')
            labels[m[1]]=(i,m[2])
    if any(re.match(r'^(RESTART|INCLUDE)\b',l) for l in active):
        raise ValueError('Global RESTART/INCLUDE found: inspect input manually.')
    old=[(k,i) for k,(i,a) in labels.items() if a=='METAD']
    if len(old)!=1:
        raise ValueError('Expected exactly one labelled WT-METAD action.')
    oldlabel,i=old[0]
    oldline=active[i]
    if oldline.endswith('...') or '...' in oldline:
        raise ValueError('Multiline METAD found: convert it to one line first.')
    if any(a.startswith('OPES') or a in ('PBMETAD','RESTRAINT','MOVINGRESTRAINT','UPPER_WALLS','LOWER_WALLS','EXTERNAL') for _,a in labels.values()):
        raise ValueError('Other biases detected; this patch only supports unrestrained PREORG.')
    required={'rmsd_rc','hb_7998_4103','hb_7998_4104'}
    required.update(x for _,a,b,r in CONTACTS for x in (a,b) if x!='base_union')
    missing=required-labels.keys()
    if missing: raise ValueError('Missing labels: '+', '.join(sorted(missing)))
    if any(labels[s][0]>=i for s in required):
        raise ValueError('A required CV is defined after METAD.')
    new=[]
    def add(l): new.append(l)
    add('# PREORG V3: unweighted one-sided cumulative deficit, common US/04 reference.')
    add('crcd_base: CUSTOM ARG=hb_7998_4103,hb_7998_4104 FUNC=1-(1-x)*(1-y) PERIODIC=NO')
    cache={}
    for suffix,col in [('a',1),('b',2)]:
        families={f:[] for f in ('attack','acid','relay','aux')}
        for row in CONTACTS:
            family,_,_,ref=row
            arg=row[col]
            if arg=='base_union': arg='crcd_base'
            key=(arg,ref)
            if key not in cache:
                label=f'crcd_loss_{len(cache)+1:02d}'
                cache[key]=label
                # P(z)=max(z,0); Huber loss = (P(z)^2-P(z-eps)^2)/(2eps).
                z=f'({ref:.15g}-x)'
                w=f'({ref-0.01:.15g}-x)'
                expr=f'((abs{z}+{z})^2-(abs{w}+{w})^2)/0.08'
                add(f'{label}: CUSTOM ARG={arg} FUNC={expr} PERIODIC=NO')
            families[family].append(cache[key])
        sums=[]
        for f,terms in families.items():
            label=f'crcd_{f}_{suffix}'
            add(f'{label}: COMBINE ARG={",".join(terms)} PERIODIC=NO')
            sums.append(label)
        add(f'crcd_{suffix}: COMBINE ARG={",".join(sums)} PERIODIC=NO')
    add('crcd: CUSTOM ARG=crcd_a,crcd_b FUNC=0.5*(x+y-(x-y)^2/sqrt((x-y)^2+0.0001)) PERIODIC=NO')
    extra = ''
    if walls:
        add('uw_rmsd: UPPER_WALLS ARG=rmsd_rc AT=2.0 KAPPA=10.0 EXP=2 EPS=1.0 OFFSET=0')
        add('uw_crcd: UPPER_WALLS ARG=crcd AT=24.0 KAPPA=0.5 EXP=2 EPS=1.0 OFFSET=0')
        extra=' EXTRA_BIAS=uw_rmsd.bias,uw_crcd.bias'
    add(f'opes: OPES_METAD ARG=rmsd_rc,crcd SIGMA=0.10,{sigma:g} PACE=200 BARRIER={barrier:g} BIASFACTOR=10 TEMP=300.0 WALKERS_MPI FILE=KERNELS_PREORG_OPES STATE_WFILE=STATE_PREORG_OPES STATE_WSTRIDE=1000 RESTART=NO{extra}')
    diag=['rmsd_rc','crcd','crcd_a','crcd_b']+[f'crcd_{f}_{s}' for s in ('a','b') for f in ('attack','acid','relay','aux')]+['opes.bias','opes.rct','opes.zed','opes.neff','opes.nker']
    if walls: diag += ['uw_rmsd.bias','uw_crcd.bias']
    add('PRINT ARG='+','.join(diag)+' STRIDE=10 FILE=COLVAR_OPES')
    add('PRINT ARG='+','.join(cache.values())+' STRIDE=50 FILE=COLVAR_OPES_LOSSES')
    for l in new:
        m=re.match(r'^(\w+):',l)
        if m and m[1] in labels and m[1]!=oldlabel: raise ValueError(f'New label conflicts: {m[1]}')
    result=[]
    for j,l in enumerate(lines):
        if j==i:
            result.extend(new)
            continue
        if re.search(r'\bPRINT\b',active[j]):
            if '...' in active[j]: raise ValueError('Multiline PRINT found: inspect manually.')
            l=re.sub(r'(?<!\w)'+re.escape(oldlabel)+r'\.', 'opes.',l)
            l=re.sub(r'(?<!\w)FILE=([^\s#]+)',lambda m:'FILE=OPES_'+Path(m[1]).name,l)
        elif re.search(r'(?<!\w)'+re.escape(oldlabel)+r'\.',active[j]):
            raise ValueError('Unexpected dependency on old bias: '+l)
        result.append(l)
    return '\n'.join(result)+'\n'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''): h.update(x)
    return h.hexdigest()

def update_amber(text, seed):
    # Preserve the original coordinate/velocity restart mode.
    t=re.sub(r'!.*','',text)
    dt=re.findall(r'(?i)\bdt\s*=\s*([0-9.eEdD+-]+)',t)
    if len(dt)!=1 or abs(float(dt[0].lower().replace('d','e'))-.001)>1e-10:
        raise ValueError('Expected dt=0.001 ps, so PACE=200 steps is 200 fs.')
    if not re.search(r"(?i)\bplumedfile\s*=\s*['\"]plumed\.dat['\"]",t):
        raise ValueError("Expected plumedfile='plumed.dat'.")
    if not re.search(r'(?i)\bplumed\s*=\s*1\b',t):
        raise ValueError('Expected plumed=1.')
    text,n=re.subn(r'(?im)\bnstlim\s*=\s*\d+', 'nstlim=20000',text)
    if n!=1: raise ValueError('Expected one nstlim.')
    # Distinct random seeds when new velocities or a stochastic thermostat are used.
    text,n=re.subn(r'(?im)\big\s*=\s*-?\d+', f'ig={seed}',text)
    if n!=1: raise ValueError('Expected one explicit AMBER ig setting.')
    return 'PeOpgD PREORG OPES - 20 ps\n'+'\n'.join(text.splitlines()[1:])+'\n'

def canonical(s):
    # Both original input definitions must agree, not just the list of CV labels.
    return [' '.join(l.split('#',1)[0].split()) for l in s.splitlines()
            if l.split('#',1)[0].strip() and not re.search(r'\b(?:METAD|PRINT|FLUSH)\b',l.split('#',1)[0])]

def main():
    ap=argparse.ArgumentParser(description='Create PREORG/W1 and W2 from stopped PREORGANIZATION runs.')
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--barrier',type=float,default=10.)
    ap.add_argument('--sigma',type=float,default=.75)
    ap.add_argument('--no-walls',action='store_true')
    a=ap.parse_args()
    root=a.root.resolve(); final=root/'PREORG'
    if a.sigma<=0 or a.barrier<=0: ap.error('BARRIER and SIGMA must be positive')
    if final.exists(): raise SystemExit(f'{final} exists; refusing to overwrite.')
    dirs=[root/n for n in ('PREORGANIZATION','PREORGANIZATION_ALT')]
    required=('system.prmtop','start.rst7','qmmm.in','plumed.dat','RC_reference.pdb','PATH_3CV_REFERENCE.dat','run.sbatch')
    for d in dirs:
        for f in required:
            if not (d/f).is_file() or not (d/f).stat().st_size:
                raise SystemExit(f'Missing or empty: {d/f}')
    for f in ('system.prmtop','RC_reference.pdb','PATH_3CV_REFERENCE.dat'):
        if sha(dirs[0]/f)!=sha(dirs[1]/f): raise SystemExit(f'Walkers have different {f}; inspect before proceeding.')
    source=[(d/'plumed.dat').read_text() for d in dirs]
    if canonical(source[0])!=canonical(source[1]):
        raise SystemExit('Different original PLUMED definitions; inspect with diff before proceeding.')
    p=[build(t,a.barrier,a.sigma,not a.no_walls) for t in source]
    q=[update_amber((d/'qmmm.in').read_text(),1001+1001*i) for i,d in enumerate(dirs)]
    # The same QM/MM Hamiltonian is required; refuse differing qmmm or tc namelists.
    def qmblocks(t):
        return [re.sub(r'\s+','',m.group(0)).lower() for m in re.finditer(r'(?ims)^\s*&(?:qmmm|tc)\b.*?^\s*/',re.sub(r'!.*','',t))]
    if not qmblocks(q[0]) or qmblocks(q[0])!=qmblocks(q[1]):
        raise SystemExit('QM/MM or TC namelists differ or cannot be parsed; inspect manually.')
    stage=Path(tempfile.mkdtemp(prefix='.PREORG_setup_',dir=root))
    try:
        for i,d in enumerate(dirs):
            w=stage/f'W{i+1}'; w.mkdir()
            for f in ('system.prmtop','start.rst7','RC_reference.pdb','PATH_3CV_REFERENCE.dat'):
                shutil.copy2(d/f,w/f)
            shutil.copy2(d/'run.sbatch',w/'run_single.reference.sbatch')
            for f in ('auxiliary_contacts.csv','seed.json','preorg_settings.json'):
                if (d/f).is_file(): shutil.copy2(d/f,w/f)
            (w/'plumed.dat').write_text(p[i])
            (w/'qmmm.in').write_text(q[i])
        (stage/'setup.json').write_text(json.dumps({'sources':[str(d) for d in dirs],'wall_enabled':not a.no_walls,'barrier':a.barrier,'sigma':[.1,a.sigma],'steps':20000,'seeds':[1001,2002],'topology_sha256':sha(dirs[0]/'system.prmtop'),'reference_sha256':sha(dirs[0]/'RC_reference.pdb'),'mode':'OPES_METAD WALKERS_MPI (requires multi-replica MPI launcher)'},indent=2)+'\n')
        stage.rename(final)
    except BaseException:
        print('Partial setup preserved at',stage)
        raise
    print('Prepared:',final/'W1',final/'W2')
    print('No original files modified and no job submitted.')
    print('No old bias, generated TC transport files, or trajectories copied.')
    print('IMPORTANT: use a verified AMBER multi-replica MPI launcher; two background serial jobs do NOT share OPES.')
if __name__=='__main__': main()
