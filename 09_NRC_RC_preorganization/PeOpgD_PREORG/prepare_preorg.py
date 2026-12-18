#!/usr/bin/env python3
"""Build a wall-free 20 ps PeOpgD WTMetaD input from US/04. No jobs submitted."""
from pathlib import Path
import argparse, csv, json, re, shutil, tempfile, hashlib
import numpy as np
from scipy.io import netcdf_file

WATER={'WAT','HOH','TIP3','TIP3P','SOL','SPC','SPCE'}
# 1-based AMBER indices from the verified US inputs.
ACID=(5475,5476,7985)
O6,H6=8414,8415
C1,LEAVING=7986,7985
W1,W2=9323,9110
O4,H4=7998,7999
BASE=(4103,4104)
CORE_RES={258,346,500,501,502,503,520,521,522,715,786}

def sections(path):
    flags={}; key=None; fmt=None
    for line in path.read_text().splitlines():
        if line.startswith('%FLAG '): key=line.split()[1]; flags[key]=[]; fmt=None
        elif line.startswith('%FORMAT'):
            m=re.search(r'\((\d+)([aAiIeEfF])(\d+)',line)
            if not m: raise ValueError(f'Unsupported prmtop format {line}')
            fmt=(m[2].lower(),int(m[3]))
        elif line.startswith('%') or key is None or fmt is None: continue
        else:
            kind,width=fmt
            for i in range(0,len(line),width):
                v=line[i:i+width].strip()
                if not v: continue
                flags[key].append(v if kind=='a' else int(v) if kind=='i' else float(v.replace('D','E')))
    return flags

class Top:
    def __init__(self,path):
        f=sections(path); self.n=int(f['POINTERS'][0])
        self.name=np.array(['']+f['ATOM_NAME']); self.mass=np.array([0.]+f['MASS'])
        self.z=np.array([0]+f.get('ATOMIC_NUMBER',[1 if m<2 else 8 if 15.5<m<17 else 7 if 13.5<m<15 else 6 if 11<m<13 else 0 for m in f['MASS']]))
        rp=f['RESIDUE_POINTER']+[self.n+1]; self.rname=['']+f['RESIDUE_LABEL']
        self.res=np.zeros(self.n+1,int)
        for i,(l,r) in enumerate(zip(rp,rp[1:]),1): self.res[l:r]=i
        self.bonds=[set() for _ in range(self.n+1)]
        for flag in ('BONDS_INC_HYDROGEN','BONDS_WITHOUT_HYDROGEN'):
            for a,b,_ in np.array(f[flag]).reshape(-1,3):
                a=a//3+1;b=b//3+1;self.bonds[a].add(b);self.bonds[b].add(a)
        assert len(self.name)==len(self.z)==self.n+1
    def hydrogens(self,i): return sorted(j for j in self.bonds[i] if self.z[j]==1)
    def label(self,i):return f'{self.res[i]}:{self.rname[self.res[i]]}:{self.name[i]}'

def read_rst(p,n):
    if p.read_bytes()[:3]==b'CDF':
        with netcdf_file(p,'r',mmap=False) as f:
            x=np.array(f.variables['coordinates'].data,float).reshape(-1,3)
            b=np.r_[np.array(f.variables['cell_lengths'].data).ravel(),np.array(f.variables['cell_angles'].data).ravel()]
    else:
        lines=p.read_text().splitlines()
        assert int(lines[1].split()[0])==n
        vals=[]
        for l in lines[2:]:
            vals.extend(float(l[i:i+12]) for i in range(0,len(l),12) if l[i:i+12].strip())
        x=np.array(vals[:3*n]).reshape(n,3)
        if len(vals) not in (3*n+6,6*n+6):raise ValueError('Expected periodic AMBER restart with 6 box values')
        b=np.array(vals[-6:])
    assert x.shape==(n,3) and np.isfinite(x).all()
    a,c,d=b[:3]; al,be,ga=np.deg2rad(b[3:])
    B=np.array([[a,0,0],[c*np.cos(ga),c*np.sin(ga),0],[d*np.cos(be),d*(np.cos(al)-np.cos(be)*np.cos(ga))/np.sin(ga),0.]])
    B[2,2]=np.sqrt(d*d-B[2,0]**2-B[2,1]**2)
    assert np.isfinite(B).all() and np.linalg.det(B)>0
    return np.vstack([np.zeros((1,3)),x]),B

class Geo:
    def __init__(self,x,B):self.x=x;self.B=B;self.inv=np.linalg.inv(B)
    def delta(self,a,b):
        f=(self.x[a]-self.x[b])@self.inv
        return (f-np.rint(f))@self.B
    def dist(self,a,b):return float(np.linalg.norm(self.delta(a,b)))
    def angle(self,a,b,c):
        u=self.delta(a,b);v=self.delta(c,b)
        return float(np.degrees(np.arccos(np.clip(u@v/(np.linalg.norm(u)*np.linalg.norm(v)),-1,1))))

def extract_qm(top,qmmm):
    mask=re.search(r"(?im)\bqmmask\s*=\s*'([^']+)'",qmmm)[1]
    result=set()
    for clause in mask.split('|'):
        m=re.fullmatch(r'\(:(\d+)(?:@([A-Za-z0-9,]+))?\)',clause.strip())
        if not m:raise ValueError('Unsupported qmmask; inspect exact AMBER mask')
        rid=int(m[1]); ids=np.where(top.res==rid)[0]; names=m[2].split(',') if m[2] else None
        if names:
            chosen=[i for i in ids if top.name[i] in names]
            if len(chosen)!=len(names):raise ValueError(f'Mask atom mismatch in {clause}')
        else:chosen=ids
        result.update(map(int,chosen))
    if set(top.res[list(result)])!=CORE_RES:raise ValueError('Unexpected QM residue set')
    return result

def validate_reference(t,g,seed,qm):
    expect={5475:(346,'OD2'),5476:(346,'HD2'),7985:(501,'O2'),7986:(502,'C1'),8414:(522,'O6'),8415:(522,'H6O'),7998:(502,'O4'),7999:(502,'H4O'),4104:(258,'OD2'),4103:(258,'OD1'),9323:(786,'O'),9110:(715,'O')}
    for i,(r,n) in expect.items():
        if i not in qm or t.res[i]!=r or t.name[i]!=n:raise ValueError(f'Unexpected atom {i}: {t.label(i)} expected {r}:{n}')
    for w in (W1,W2):
        assert len(t.hydrogens(w))==2 and all(h in qm for h in t.hydrogens(w))
    checks={'d1':(5475,5476),'d2':(5476,7985),'d3':(7985,7986),'d4':(7986,8414)}
    for k,(i,j) in checks.items():
        if abs(g.dist(i,j)-seed[k])>.002:raise ValueError(f'US/04 restart does not match seed geometry: {k}')
    return {k:g.dist(*ij) for k,ij in checks.items()}

def reference_pdb(t,g,qm,path):
    # Local anchors only; measure real QM heavy atoms excluding water, not link atoms.
    ca=[i for i in range(1,t.n+1) if t.name[i]=='CA' and t.res[i] not in CORE_RES]
    ca=sorted(ca,key=lambda i:g.dist(i,C1))
    residues={int(t.res[i]) for i in ca[:12]}
    anchors=[i for i in range(1,t.n+1) if t.res[i] in residues and t.name[i] in ('N','CA','C')]
    heavy=sorted(i for i in qm if t.z[i]>1 and t.res[i] not in (715,786))
    assert len(anchors)>=24 and len(heavy)>20 and not set(anchors)&set(heavy)
    sel=anchors+heavy; coords={i:g.x[C1]+g.delta(i,C1) for i in sel}
    # Nearest-neighbor PDB ordering keeps PLUMED's local PBC reconstruction coherent.
    order=[C1]; remaining=set(sel)-{C1}
    while remaining:
        j=min(remaining,key=lambda i:(np.linalg.norm(coords[i]-coords[order[-1]]),i))
        order.append(j);remaining.remove(j)
    # PDB coordinates translated near origin to avoid field overflow. RMSD removes translation.
    offset=g.x[C1]
    maxstep=max(np.linalg.norm(coords[j]-coords[i]) for i,j in zip(order,order[1:]))
    if maxstep>min(np.linalg.norm(g.B,axis=1))/2:raise ValueError('RMSD reference not local under PBC')
    with path.open('w') as f:
        for i in order:
            if i>99999:raise ValueError('PDB serial overflow')
            a,b,c=coords[i]-offset; elem={6:'C',7:'N',8:'O',16:'S'}.get(t.z[i],'')
            f.write(f'ATOM  {i:5d} {t.name[i]:<4s} {t.rname[t.res[i]][:3]:>3s} A{t.res[i]:4d}    {a:8.3f}{b:8.3f}{c:8.3f}{float(i in anchors):6.2f}{float(i in heavy):6.2f}          {elem:>2s}\n')
        f.write('END\n')
    return {'anchor_residues':sorted(residues),'n_alignment':len(anchors),'n_displacement':len(heavy),'max_PDB_neighbor_step_A':float(maxstep)}

def aux_contacts(t,g):
    # Only interactions of core residues with one another or with non-water surroundings.
    # Donors O/N with bonded H; oxygen acceptors, not protonated carboxylate OH.
    near=[i for i in range(1,t.n+1) if t.z[i] in (7,8) and (t.rname[t.res[i]] not in WATER or i in (W1,W2))]
    core=[i for i in near if t.res[i] in CORE_RES]
    essential={(ACID[0],ACID[2]),(O6,W1),(O6,W2),(W1,W2),(W2,W1),(W1,O4),(W2,O4),(O4,BASE[0]),(O4,BASE[1])}
    # Candidate pairs using vectorized distance prescreen for core heteroatoms.
    near_arr=np.array(near); rows=[]; seen=set()
    for i in core:
        vec=g.delta(near_arr,i); ns=near_arr[np.linalg.norm(vec,axis=1)<=3.5]
        for j in ns:
            for d,a in ((i,int(j)),(int(j),i)):
                if d==a or (d,a) in seen or t.res[d]==t.res[a] or (d,a) in essential:continue
                seen.add((d,a))
                if t.z[a]!=8 or a==ACID[0] or a in t.bonds[d] or any(a in t.bonds[k] for k in t.bonds[d]):continue
                hs=t.hydrogens(d)
                if not hs:continue
                vals=[(g.angle(d,h,a),g.dist(h,a),h) for h in hs]
                good=[v for v in vals if v[0]>=120 and v[1]<=2.6]
                if not good:continue
                ang,ha,h=max(good,key=lambda q:q[0])
                rows.append(dict(donor=d,acceptor=a,hydrogens=';'.join(map(str,hs)),donor_label=t.label(d),acceptor_label=t.label(a),r_DA_A=g.dist(d,a),r_HA_A=ha,theta_deg=ang))
    if not rows:raise ValueError('No auxiliary contacts detected; inspect geometry before launch')
    return sorted(rows,key=lambda r:(r['donor'],r['acceptor']))

class Plumed:
    def __init__(self,t):self.t=t;self.lines=[];self.cache={};self.prints=[]
    def add(self,l):self.lines.append(l)
    def hb(self,d,a):
        if (d,a) in self.cache:return self.cache[d,a]
        hs=self.t.hydrogens(d)
        if not hs:raise ValueError(f'No donor hydrogen: {self.t.label(d)}')
        lab=f'hb_{d}_{a}'; dist=f'{lab}_r';self.add(f'{dist}: DISTANCE ATOMS={d},{a}')
        self.add(f'{lab}_sd: CUSTOM ARG={dist} FUNC=1/(1+exp((x-3.3)/0.15)) PERIODIC=NO')
        scores=[]
        for h in hs:
            q=f'{lab}_{h}';self.add(f'{q}_a: ANGLE ATOMS={d},{h},{a}')
            self.add(f'{q}_dh: DISTANCE ATOMS={d},{h}')
            # Angle in radians; covalent donor gate prevents transferred H from scoring highly.
            self.add(f'{q}: CUSTOM ARG={lab}_sd,{q}_a,{q}_dh FUNC=x/(1+exp((2.35619449-y)/0.17453293))/(1+exp((z-1.25)/0.08)) PERIODIC=NO')
            scores.append(q)
        self.union(lab,scores); self.cache[d,a]=lab;self.prints.append(lab);return lab
    def union(self,lab,scores):
        if len(scores)==1:self.add(f'{lab}: COMBINE ARG={scores[0]} COEFFICIENTS=1 PERIODIC=NO')
        else:
            v=[f'a{i}' for i in range(len(scores))]
            self.add(f"{lab}: CUSTOM ARG={','.join(scores)} VAR={','.join(v)} FUNC=1-"+'*'.join(f'(1-{q})' for q in v)+' PERIODIC=NO')
        return lab
    def avg(self,lab,labels):
        self.add(f"{lab}: COMBINE ARG={','.join(labels)} COEFFICIENTS="+','.join([f'{1/len(labels):.12g}']*len(labels))+' PERIODIC=NO')
    def relay(self,lab,x,y):
        scores=[self.hb(O6,x),self.hb(x,y),self.hb(y,O4)]
        b=self.union(lab+'_base',[self.hb(O4,k) for k in BASE])
        scores.append(b);v=[f'a{i}' for i in range(4)]
        self.add(f"{lab}: CUSTOM ARG={','.join(scores)} VAR={','.join(v)} FUNC=("+ '*'.join(f'({q}+0.0001)' for q in v)+')^0.25/1.0001 PERIODIC=NO')
        return lab

def generate_plumed(t,g,aux,old):
    p=Plumed(t);p.add('UNITS LENGTH=A ENERGY=kcal/mol TIME=ps')
    p.add('# No walls, restraints, or old metadynamics bias. Original reaction coordinates are diagnostics.')
    diagnostics=[]
    for l in old.splitlines():
        l=l.strip()
        if not l or l.startswith('#'):continue
        if re.search(r':\s+(DISTANCE|ANGLE|COMBINE|FUNCPATHGENERAL|CUSTOM|PUCKERING)\b',l):
            p.add(l);diagnostics.append(l.split(':')[0])
    # old s/spath and puck etc remain unrestrained.
    p.add('rmsd_rc: RMSD REFERENCE=RC_reference.pdb TYPE=OPTIMAL')
    p.add(f'attack_angle: ANGLE ATOMS={O6},{C1},{LEAVING}')
    # Gaussian around the RC near-attack separation, preventing shorter product bond from scoring maximally.
    r0=g.dist(C1,O6)
    p.add(f'q_attack: CUSTOM ARG=d4,attack_angle FUNC=exp(-0.5*((x-{r0:.6f})/0.55)^2)/(1+exp((2.35619449-y)/0.17453293)) PERIODIC=NO')
    acid=p.hb(ACID[0],ACID[2])
    p.add(f'q_acid: COMBINE ARG={acid} COEFFICIENTS=1 PERIODIC=NO')
    # Evaluate both complete assignments of QM waters, including the auxiliary contact map.
    for suffix,x,y in [('a',W1,W2),('b',W2,W1)]:
        rel=p.relay('q_relay_'+suffix,x,y)
        swap={} if suffix=='a' else {W1:W2,W2:W1}
        labs=[p.hb(swap.get(r['donor'],r['donor']),swap.get(r['acceptor'],r['acceptor'])) for r in aux]
        p.avg('q_aux_'+suffix,labs)
        p.add(f'q_rc_{suffix}: COMBINE ARG=q_attack,q_acid,{rel},q_aux_{suffix} COEFFICIENTS=0.25,0.20,0.35,0.20 PERIODIC=NO')
    # Differentiable max without overshoot: subtract epsilon before averaging.
    p.add('q_rc: CUSTOM ARG=q_rc_a,q_rc_b FUNC=0.5*(x+y+sqrt((x-y)^2+0.0001)-0.01) PERIODIC=NO')
    p.add('meta: METAD ARG=rmsd_rc,q_rc SIGMA=0.10,0.04 HEIGHT=0.20 PACE=200 BIASFACTOR=10 TEMP=300.0 FILE=HILLS_PREORG RESTART=NO')
    main=['rmsd_rc','q_rc','q_attack','q_acid','q_relay_a','q_relay_b','q_aux_a','q_aux_b','q_rc_a','q_rc_b','attack_angle','meta.bias']
    diag=['d1','d2','d3','d4','d5','d6','d11','d12','q6','qasp','cv3new','cv1','spath','path.z','puck.phi','puck.theta','puck.amplitude','d_alt','d_O4_H4O_0GB','ow1_h_w2a','ow1_h_w2b','ow2_h_w1a','ow2_h_w1b','ow2_h_relay','ow1_h_relay','ow1_h6','ow2_h6']
    # 'puck.amplitude' not printed in old input but exists for six-membered ring.
    p.add('PRINT ARG='+','.join(main+diag)+' STRIDE=10 FILE=COLVAR_PREORG')
    p.add('PRINT ARG='+','.join(p.prints)+' STRIDE=50 FILE=COLVAR_CONTACTS')
    p.add('FLUSH STRIDE=100')
    txt='\n'.join(p.lines)+'\n'
    assert not re.search(r':\s+(?:UPPER_WALLS|LOWER_WALLS|RESTRAINT|MOVINGRESTRAINT|PBMETAD)\b',txt)
    assert len(re.findall(r':\s+METAD\b',txt))==1
    assert len(set(l.split(':')[0] for l in p.lines if re.match(r'^\w+:',l)))==len([l for l in p.lines if re.match(r'^\w+:',l)])
    return txt

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.cwd());ap.add_argument('--out',default='PREORGANIZATION');args=ap.parse_args()
    root=args.root.resolve(); src=root/'US'/'04';out=root/args.out
    if out.exists():raise SystemExit(f'{out} already exists; choose a fresh --out')
    for f in ('start.rst7','system.prmtop','qmmm.in','plumed.dat','seed.json','run.sbatch','PATH_3CV_REFERENCE.dat'):
        if not (src/f).is_file():raise SystemExit(f'Missing {src/f}')
    qmtext=(src/'qmmm.in').read_text();seed=json.loads((src/'seed.json').read_text())
    t=Top(src/'system.prmtop');x,B=read_rst(src/'start.rst7',t.n);g=Geo(x,B)
    qm=extract_qm(t,qmtext); check=validate_reference(t,g,seed,qm)
    aux=aux_contacts(t,g);plumed=generate_plumed(t,g,aux,(src/'plumed.dat').read_text())
    if not re.search(r'(?im)\bntx\s*=\s*1\s*,',qmtext) or not re.search(r'(?im)\birest\s*=\s*0\s*,',qmtext):raise ValueError('Expected new velocities from US/04 snapshot')
    if not re.search(r'(?im)\bdt\s*=\s*0.001\s*,',qmtext) or not re.search(r'(?im)\btemp0\s*=\s*300(?:\.0)?\s*,',qmtext):raise ValueError('Unexpected dt or temperature')
    if not re.search(r'(?im)\bntr\s*=\s*0\s*,',qmtext):raise ValueError('Unexpected AMBER positional restraints')
    qmtext,n=re.subn(r'(?im)\bnstlim\s*=\s*\d+', 'nstlim=20000',qmtext)
    assert n==1
    qmtext='PeOpgD catalytic preorganization — 20 ps WTMetaD\n'+'\n'.join(qmtext.splitlines()[1:])+'\n'
    stage=Path(tempfile.mkdtemp(prefix='.PREORG_',dir=root))
    try:
        for name in ('start.rst7','system.prmtop','run.sbatch','PATH_3CV_REFERENCE.dat','seed.json'):shutil.copy2(src/name,stage/name)
        summary=reference_pdb(t,g,qm,stage/'RC_reference.pdb')
        (stage/'qmmm.in').write_text(qmtext.replace('—','-'))
        (stage/'plumed.dat').write_text(plumed)
        with (stage/'auxiliary_contacts.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(aux[0]));wr.writeheader();wr.writerows(aux)
        summary.update({'source':str(src),'N_real_QM_atoms':len(qm),'N_aux_contacts':len(aux),'seed_distances_A':check,'reference_qasp_A':g.dist(O4,H4)-g.dist(H4,BASE[1]),'reference_attack_angle_deg':g.angle(O6,C1,LEAVING),'biasfactor':10,'pace_steps':200,'nstlim':20000,'walls':False,'topology_sha256':hashlib.sha256((src/'system.prmtop').read_bytes()).hexdigest()})
        (stage/'preorg_settings.json').write_text(json.dumps(summary,indent=2)+'\n')
        shutil.copy2(Path(__file__).with_name('submit_preorg.sh'),stage/'submit_preorg.sh')
        stage.rename(out)
    except BaseException:
        print(f'Partial setup kept at {stage}');raise
    print(json.dumps(summary,indent=2));print(f'Prepared {out}; no job submitted. Inspect auxiliary_contacts.csv and run.sbatch.')
if __name__=='__main__':main()
