#!/usr/bin/env python3
"""Select a reproducible, state-stratified AIM subset from validated V3 captures.
Invoke beside pbmetad_finish.py from PeOpgD_electronic_v3.
No new SCF, no charges used for selection, no overwriting existing manifests.
"""
import argparse, csv, io, math, random, re
from collections import Counter, defaultdict
from pathlib import Path
import pbmetad_finish as pb

QUOTAS={'RC':25,'Approach':30,'TS_region':40,'Departure':30,
        'PC_Chair':25,'PC_Distorted':25,'Alternative_O4':15,'Unassigned_O4':5}
def field(row, names):
    for k in names:
        if k in row and row[k] not in ('',None):
            x=float(row[k])
            if not math.isfinite(x):raise ValueError(f'Nonfinite {k}')
            return x
    raise ValueError(f'No column among {names}; inspect relay_electronic.csv')

def label(s,theta,owner):
    if owner=='unassigned': return 'Unassigned_O4'
    if owner!='Alt4': return 'Alternative_O4'
    if s<1.0: return 'RC'
    if s<1.85:return 'Approach'
    if s<2.60:return 'TS_region'
    if s<3.50:return 'Departure'
    return 'PC_Chair' if theta<=50 else 'PC_Distorted'

def directions(rows):
    # 01–09 are original ordered PBMetaD trajectory; 10 is a branch/reset.
    # This labels CV crossing direction, not chemically verified reaction events.
    groups=defaultdict(list)
    for r in rows: groups['10' if r['segment']=='10' else '01-09'].append(r)
    for g in groups.values():
        g.sort(key=lambda r:(r['segment'],r['frame']))
        def endpoint(r):
            return 'RC' if r['spath']<=1.0 else ('PC' if r['spath']>=3.5 else '')
        prev=''; before=[]
        for r in g:
            if endpoint(r):prev=endpoint(r)
            before.append(prev)
        after=['']*len(g); nex=''
        for i in range(len(g)-1,-1,-1):
            if endpoint(g[i]):nex=endpoint(g[i])
            after[i]=nex
        for r,p,n in zip(g,before,after):
            if endpoint(r):d=endpoint(r)+'_side'
            elif p=='RC' and n=='PC':d='forward'
            elif p=='PC' and n=='RC':d='reverse'
            elif p and p==n:d=p+'_excursion'
            else:d='unresolved'
            r['direction']=d

def subgroup(r):
    # Balance spath sub-bins and crossing direction; separate product puckering.
    return (int(math.floor(r['spath']/0.25)),r['direction'])

def select(rows,scale,seed,min_gap):
    rng=random.Random(seed)
    selected={r['id']:r for r in rows if r['aim']}
    bystate=defaultdict(list)
    for r in sorted(rows,key=lambda x:(x['segment'],x['frame'])):bystate[r['state']].append(r)
    # Rare transition/protonation strata first; spacing applies across all strata.
    for state in ('TS_region','Alternative_O4','Unassigned_O4','Approach','Departure','PC_Distorted','PC_Chair','RC'):
        target=QUOTAS[state]*scale
        counts=Counter(subgroup(r) for r in selected.values() if r['state']==state)
        pools=defaultdict(list)
        for r in bystate[state]:
            if r['id'] not in selected:pools[subgroup(r)].append(r)
        for a in pools.values():rng.shuffle(a)
        def eligible(r):
            return all(q['segment']!=r['segment'] or abs(q['time_ps']-r['time_ps'])>=min_gap-1e-6 for q in selected.values())
        while sum(counts.values())<target:
            possible=sorted((k for k in pools if pools[k]),key=lambda k:(counts[k],k))
            found=False
            for k in possible:
                while pools[k]:
                    r=pools[k].pop()
                    if not eligible(r):continue
                    selected[r['id']]=r;counts[k]+=1;found=True;break
                if found:break
            if not found:break
    return sorted(selected.values(),key=lambda r:(r['segment'],r['frame']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',default='aim_stratified_175')
    p.add_argument('--scale',type=int,choices=(1,2),default=1)
    p.add_argument('--min-gap-ps',type=float,default=.4)
    p.add_argument('--seed',type=int,default=186)
    p.add_argument('--base',type=Path,default=Path.cwd().parent)
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.name) or a.min_gap_ps<0:p.error('Invalid name or minimum gap')
    info=pb.audit(a.base,[f'{i:02}' for i in range(1,11)])
    rows=[]; excluded=[]
    for seg,(path,n,recs,issues,missing) in info.items():
        if issues or missing:raise SystemExit(f'{seg}: incomplete SCF coverage or changed sources')
        for i,v in sorted(recs.items()):
            r=v['r']; ident=f'{seg}_{i:03d}'
            if not v['strict']:excluded.append(ident);continue
            if not v['wf'].is_file() and not v['aim']:raise SystemExit(f'Missing strict checkpoint {ident}')
            s=field(r,('cv_spath','cv_path.spath','cv_path.s','cv_spath.spath'))
            theta=field(r,('cv_puck.theta','cv_puckering.theta','cv_theta'))
            # PLUMED PUCKERING theta radians. Reject a degrees-valued unexpected column.
            if not 0<=theta<=math.pi+1e-5 or not -0.02<=s<=4.5:raise ValueError(f'Unexpected units/range {ident}: {s}, {theta}')
            theta=math.degrees(theta)
            owner=r['owner_HAlt4']
            if owner not in ('Alt4','N','W1','W2','S4','Asp1','Asp2','unassigned'):raise ValueError(f'Unexpected owner {owner}')
            rows.append(dict(id=ident,segment=seg,frame=i,time_ps=float(r['nc_time_ps']),spath=s,
                    theta_deg=theta,alt_O4_owner=owner,state=label(s,theta,owner),aim=v['aim']))
    directions(rows)
    chosen=select(rows,a.scale,a.seed,a.min_gap_ps)
    for r in chosen:
        if not r['aim'] and (pb.AIM/r['id']/'multiwfn_medium'/'COMPLETE').exists():
            raise SystemExit(f'Invalid pre-existing AIM COMPLETE: {r["id"]}')
    pending=[r for r in chosen if not r['aim']]
    for suffix,data in [('all',[r['id'] for r in chosen]),('pending',[r['id'] for r in pending]),('excluded_nonstrict',excluded)]:
        pb.save_new(Path(f'{a.name}_{suffix}.txt'),''.join(x+'\n' for x in data))
    out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(chosen)
    pb.save_new(Path(f'{a.name}_selection.csv'),out.getvalue())
    eligible=Counter(r['state'] for r in rows); selected=Counter(r['state'] for r in chosen)
    print('STATE                     CANDIDATES  TARGET  SELECTED   FORWARD REVERSE')
    for s,q in QUOTAS.items():
        ds=Counter(r['direction'] for r in chosen if r['state']==s)
        print(f'{s:25s} {eligible[s]:10d} {q*a.scale:7d} {selected[s]:9d} {ds["forward"]:9d} {ds["reverse"]:7d}')
    print(f'{len(chosen)} selected, {len(pending)} pending, {len(chosen)-len(pending)} existing AIM, {len(excluded)} nonstrict excluded')
    print('Short strata are reported rather than backfilled; existing AIM may violate min gap or exceed quotas.')
    print('Unweighted summaries of the stratified subset are conditional/descriptive, not equilibrium populations.')
if __name__=='__main__':main()
