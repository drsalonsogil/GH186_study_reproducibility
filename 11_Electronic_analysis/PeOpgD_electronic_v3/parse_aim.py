#!/usr/bin/env python3
"""Parse one Multiwfn mixed-grid integration; no external Python dependencies."""
import argparse, csv, json, math, re
from pathlib import Path

NUM = r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?'
def number(s):
    v = float(s.replace('D','E').replace('d','e'))
    if not math.isfinite(v): raise ValueError('Nonfinite value')
    return v

def require(condition, msg):
    if not condition: raise ValueError(msg)

def unique(rows, label):
    d = {}
    for key, value in rows:
        require(key not in d, 'Duplicate '+label+': '+str(key)); d[key]=value
    return d

def parse(log, mapping, meta):
    text = log.read_text(errors='replace')
    m = json.loads(meta.read_text())
    n, ne, charge = int(m['natoms']), int(m['electrons']), int(m['charge'])
    require((n,ne,charge)==(113,436,-1) and m['scf_status']=='converged', 'Unexpected QM system or SCF status')
    with mapping.open(newline='') as f: atoms=list(csv.DictReader(f))
    amap=unique(((int(r['qm_index_assumed_1based']),r) for r in atoms),'QM index')
    expected=set(range(1,n+1)); require(set(amap)==expected,'Atom map incomplete')
    require(sum(int(r['Z']) for r in atoms)==ne+charge,'Nuclear charge mismatch')
    # Use the final mixed-grid result, not the preceding trust-sphere integrals.
    require(text.count('Total result:')==1,'Expected one final integration table')
    before,tail=text.split('Total result:',1)
    require('Integrating grids at basin boundary' in before and 'Basin boundary has been updated' in before,'Refined boundary integration not confirmed')
    maps=unique(((int(a),(int(b),c.strip())) for a,b,c in re.findall(r'Attractor\s+(\d+)\s+corresponds to atom\s+(\d+)\s+\(\s*([A-Za-z]+)\s*\)',before)), 'attractor')
    require(set(maps)==expected and {x[0] for x in maps.values()}==expected,'Attractors not in one-to-one correspondence with atoms')
    require('Sum of above integrals:' in tail,'No total integral')
    table,rest=tail.split('Sum of above integrals:',1)
    basins=unique(((int(a),(number(b),number(c),number(d))) for a,b,c,d in re.findall(r'^\s*(\d+)\s+('+NUM+r')\s+('+NUM+r')\s+('+NUM+r')\s*$',table,re.M)), 'basin')
    require(set(basins)==expected,'Incomplete basin table')
    total=number(re.match(r'\s*('+NUM+r')',rest)[1])
    unassigned=re.search(r'Integral of unassigned grids:\s*('+NUM+r')',rest)
    factor=re.search(r'Normalization factor of the integral of electron density is\s*('+NUM+r')',rest)
    require(unassigned is not None and factor is not None,'Missing normalization or unassigned integral')
    unassigned=number(unassigned[1]); factor=number(factor[1])
    require(abs(sum(v[0] for v in basins.values())-total)<1e-5,'Basin population sum mismatch')
    require(abs(factor-total/ne)<2e-6,'Unexpected normalization convention')
    require('The atomic charges after normalization and atomic volumes:' in rest,'No normalized charge table')
    normpart=rest.split('The atomic charges after normalization and atomic volumes:',1)[1]
    reported=unique(((int(a),(b.strip(),number(c),number(d))) for a,b,c,d in re.findall(r'^\s*(\d+)\s*\(\s*([A-Za-z]+)\s*\)\s*Charge:\s*('+NUM+r')\s+Volume:\s*('+NUM+r')\s+Bohr\^3\s*$',normpart,re.M)), 'reported atom')
    require(set(reported)==expected,'Incomplete normalized charge table')
    elements={1:'H',6:'C',8:'O'}; rows=[]
    for basin,(idx,symbol) in maps.items():
        atom=amap[idx]; z=int(atom['Z']); pop,vol,volcut=basins[basin]; el,qn,reported_vol=reported[idx]
        require(elements[z]==symbol==el,'Element mismatch at atom '+str(idx))
        require(pop>=0 and vol>=0 and volcut>=0 and volcut<=vol+0.002,'Invalid population or volume')
        require(abs(qn-(z-pop*ne/total))<3e-6,'Normalized charge mismatch at atom '+str(idx))
        require(abs(reported_vol-volcut)<0.002,'Volume mismatch')
        rows.append(dict(segment=m['segment'],frame=m['frame'],**atom,attractor=basin,element=el,population_raw=pop,aim_charge_raw=z-pop,aim_charge_normalized=qn,volume_bohr3=vol,volume_rho_gt_0p001_bohr3=volcut))
    rows.sort(key=lambda r:int(r['qm_index_assumed_1based']))
    raw=sum(r['aim_charge_raw'] for r in rows); norm=sum(r['aim_charge_normalized'] for r in rows)
    require(abs(norm-charge)<0.0001,'Normalized charge sum mismatch')
    # Proposed acceptance limits; not a substitute for individual grid convergence.
    ok=abs(total-ne)<=0.01 and abs(unassigned)<=0.01
    quality=dict(segment=m['segment'],frame=m['frame'],status='PASS' if ok else 'REVIEW',natoms=n,basins=len(basins),expected_electrons=ne,integrated_electrons=total,electron_error=total-ne,unassigned_integral=unassigned,normalization_factor_reported=factor,charge_raw_sum=raw,charge_normalized_sum=norm,grid_convergence='not_tested')
    for key,pattern in [('integration_seconds',r'Integrating basins took up wall clock time\s+(\d+)\s*s'),('grid_seconds',r'Calculation of grid data took up wall clock time\s+(\d+)\s*s'),('basin_seconds',r'Generating basins took up wall clock time\s+(\d+)\s*s')]:
        hit=re.search(pattern,text); quality[key]=int(hit[1]) if hit else None
    spacing=re.search(r'Grid spacing in X,Y,Z is\s+('+NUM+r')\s+('+NUM+r')\s+('+NUM+r')',text)
    quality['spacing_bohr']=[number(x) for x in spacing.groups()] if spacing else None
    return rows,quality

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('log',type=Path); p.add_argument('--mapping',type=Path,required=True); p.add_argument('--metadata',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--expect-spacing',type=float)
    a=p.parse_args(); rows,q=parse(a.log,a.mapping,a.metadata)
    if a.expect_spacing is not None: require(q['spacing_bohr'] is not None and all(abs(x-a.expect_spacing)<1e-6 for x in q['spacing_bohr']),'Unexpected grid spacing')
    a.out.mkdir(parents=True,exist_ok=True); write_csv(a.out/'aim_charges.csv',rows); (a.out/'aim_quality.json').write_text(json.dumps(q,indent=2)+'\n')
    print(q['status'],q['segment'],q['frame'],'integrated electrons:',q['integrated_electrons'],'raw charge:',q['charge_raw_sum'],flush=True)
    if q['status']!='PASS': raise SystemExit(2)
if __name__=='__main__': main()
