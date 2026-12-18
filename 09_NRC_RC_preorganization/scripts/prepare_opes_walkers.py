#!/usr/bin/env python3
"""Generate fresh OPES input files for the two existing PREORG walkers."""
import argparse
import re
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

def build(text, barrier=10., sigma=0.75):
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
    add(f'opes: OPES_METAD ARG=rmsd_rc,crcd SIGMA=0.10,{sigma:g} PACE=200 BARRIER={barrier:g} BIASFACTOR=10 TEMP=300.0 WALKERS_MPI FILE=KERNELS_PREORG_OPES STATE_WFILE=STATE_PREORG_OPES STATE_WSTRIDE=1000 RESTART=NO')
    diag=['rmsd_rc','crcd','crcd_a','crcd_b']+[f'crcd_{f}_{s}' for s in ('a','b') for f in ('attack','acid','relay','aux')]+['opes.bias','opes.rct','opes.zed','opes.neff','opes.nker']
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

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path.cwd())
    ap.add_argument('--barrier',type=float,default=10.)
    ap.add_argument('--sigma',type=float,default=.75)
    a=ap.parse_args()
    if a.barrier<=0 or a.sigma<=0: ap.error('BARRIER and SIGMA must be positive')
    dirs=[a.root/n for n in ('PREORGANIZATION','PREORGANIZATION_ALT')]
    refs=[d/'RC_reference.pdb' for d in dirs]
    if not all(p.is_file() for p in refs) or refs[0].read_bytes()!=refs[1].read_bytes():
        raise SystemExit('Both walkers must have identical RC_reference.pdb files.')
    outputs=[d/'plumed_opes.dat' for d in dirs]
    if any(p.exists() for p in outputs):
        raise SystemExit('plumed_opes.dat already exists; preserve or rename it before regenerating.')
    sources=[(d/'plumed.dat').read_text() for d in dirs]
    # Require identical definitions of the input CVs (comments and spacing may differ).
    def definitions(s):
        return {m[1]:re.sub(r'\s+',' ',l.split('#',1)[0].strip())
                for l in s.splitlines() if (m:=re.match(r'^\s*(\w+):\s+(?!METAD\b|PRINT\b)\w+',l))}
    x,y=map(definitions,sources)
    different=[k for k in x.keys()&y.keys() if x[k]!=y[k]]
    if different: raise SystemExit('Different definitions between walkers: '+', '.join(sorted(different)))
    generated=[build(t,a.barrier,a.sigma) for t in sources]
    for target,txt in zip(outputs,generated):
        with target.open('x') as f: f.write(txt)
        print('Prepared:',target)
    print('Original plumed.dat and all old trajectories untouched.')
    print('Two MPI walkers must run together using the same OPES settings.')
    print('Use fresh AMBER output names and initial restarts; see instructions in chat.')

if __name__=='__main__': main()
