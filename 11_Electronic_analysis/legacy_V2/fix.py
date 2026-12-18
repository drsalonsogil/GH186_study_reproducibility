#!/usr/bin/env python3
"""Patch PeOpgD catalysis v2 in place, without changing electronic calculations."""
from pathlib import Path
import hashlib, shutil, subprocess

root = Path.cwd()
r = root / 'relay.py'
s = root / 'run_relay.sbatch'
old = r.read_text(); job = s.read_text()
if 'def select_captures(' in old:
    raise SystemExit('Already patched; nothing changed')
helper = '''def select_captures(caps, count):
    # AMBER imin=5 may call EXTERN twice on each identical frame.
    if len(caps) not in (count, 2*count):
        raise RuntimeError(f'Unexpected SCF count: {len(caps)} for {count} frames')
    stride = len(caps)//count
    selected=[]; audit=[]
    for k in range(count):
        group=caps[k*stride:(k+1)*stride]
        info={'selected':group[0].name,'duplicate':'','max_dE_Eh':0.0,
              'max_dcoords_A':0.0,'max_dpopulation':0.0}
        if stride==2:
            with np.load(group[0]) as a,np.load(group[1]) as b:
                if not np.array_equal(a['Z'],b['Z']):
                    raise RuntimeError(f'Duplicate element mismatch: {group}')
                if set(a.files)!=set(b.files):
                    raise RuntimeError(f'Duplicate property set mismatch: {group}')
                if int(a['qm_charge'])!=int(b['qm_charge']):
                    raise RuntimeError(f'Duplicate QM charge mismatch: {group}')
                ca=a['coords_A']; cb=b['coords_A']
                dr=float(np.max(np.linalg.norm((ca-ca[0])-(cb-cb[0]),axis=1)))
                de=abs(float(a['energy_Eh'])-float(b['energy_Eh']))
                dp=0.0
                for key in ('mulliken','meta_lowdin','mayer','wiberg','hirshfeld','cm5','dipole_eA_origin_first_QM'):
                    if key not in a: continue
                    u,v=a[key],b[key]
                    if u.shape!=v.shape or not np.isfinite(u).all() or not np.isfinite(v).all():
                        raise RuntimeError(f'Invalid duplicate {key}: {group}')
                    dp=max(dp,float(np.max(np.abs(u-v))))
                if not np.isfinite([dr,de,dp]).all() or dr>1e-5 or de>1e-7 or dp>1e-4:
                    raise RuntimeError(f'Non-equivalent duplicate {group}: dr={dr} dE={de} dprop={dp}')
                info.update(duplicate=group[1].name,max_dE_Eh=de,max_dcoords_A=dr,max_dpopulation=dp)
        selected.append(group[0]); audit.append(info)
    return selected,audit

'''
changes=[('def finish(chunk,source,start,stop,seg):',helper+'def finish(chunk,source,start,stop,seg):'),
("caps=sorted((chunk/'capture').glob('*.npz'))", "caps=sorted(p for p in (chunk/'capture').glob('*.npz') if re.fullmatch(r'\\d{8}\\.npz',p.name))"),
("    if len(geo)!=count or len(cv)!=count or len(caps)!=count: raise RuntimeError(f'Frame count mismatch requested={count} relay={len(geo)} CV={len(cv)} SCF={len(caps)}')", "    if len(geo)!=count or len(cv)!=count: raise RuntimeError(f'Frame count mismatch requested={count} relay={len(geo)} CV={len(cv)} SCF={len(caps)}')\n    caps,audit=select_captures(caps,count)\n    print(f'Validated {len(caps)} selected electronic captures; duplicate audit enabled',flush=True)"),
("    with (chunk/'atom_mapping.csv').open() as f: atomrows=list(csv.DictReader(f))", "    with (chunk/'atom_mapping.csv').open() as f: all_atomrows=list(csv.DictReader(f))\n    atomrows=[ar for ar in all_atomrows if ar['amber_index']]\n    if len(atomrows)!=nreal: raise RuntimeError('Physical atom mapping count mismatch')"),
("                    with (chunk/'atom_mapping.csv').open('a') as f:\n                        w=csv.writer(f)\n                        for ii in range(nreal,len(qm)): w.writerow([ii+1,'','', 'LINK','LINK',int(d['Z'][ii])])", "                    # Rebuild mapping idempotently on a resumed validation.\n                    with (chunk/'atom_mapping.csv').open('w') as f:\n                        w=csv.DictWriter(f,fieldnames=list(atomrows[0])); w.writeheader(); w.writerows(atomrows)\n                        for ii in range(nreal,len(qm)): w.writerow(dict(qm_index_assumed_1based=ii+1,amber_index='',resid='',resname='LINK',atom='LINK',Z=int(d['Z'][ii])))"),
("    (chunk/'COMPLETE').write_text(f'{count}\\n')", "    with (chunk/'capture_audit.csv').open('w') as f:\n        w=csv.DictWriter(f,fieldnames=['frame']+list(audit[0]));w.writeheader()\n        for k,info in enumerate(audit):w.writerow(dict(frame=start+k,**info))\n    (chunk/'COMPLETE').write_text(f'{count}\\n')")]
new=old
for a,b in changes:
    if new.count(a)!=1: raise SystemExit(f'Unexpected relay.py structure: {a[:90]}')
    new=new.replace(a,b,1)
# A segment-only smoke must not authorize all-segment production.
a='if [[ "$MODE" == smoke ]]; then printf \'%s\\n\' "$SLURM_JOB_ID" > "$RESULTS/SMOKE_OK"; fi'
b='''if [[ "$MODE" == smoke ]]; then
  all_ok=1
  for seg in 01 02 03 04 05 06 07; do
    if ! compgen -G "$RESULTS/$seg/0000001_*/COMPLETE" > /dev/null; then all_ok=0; fi
  done
  if [[ "$all_ok" == 1 ]]; then printf '%s\\n' "$SLURM_JOB_ID" > "$RESULTS/SMOKE_OK"; fi
fi'''
if job.count(a)!=1: raise SystemExit('Unexpected sbatch structure')
newjob=job.replace(a,b,1)
compile(new,str(r),'exec')
subprocess.run(['bash','-n'],input=newjob,text=True,check=True)
# Verify pre-patch provenance. Only smoke sets may be migrated by this script.
records=[]
for record in root.glob('results_smoke_h*/code_hashes.txt'):
    subprocess.run(['sha256sum','--quiet','-c',str(record)],check=True)
    records.append(record)
if list(root.glob('results_production_h*/code_hashes.txt')):
    raise SystemExit('Production already exists: use a separate directory to avoid mixing protocols')
for f in [r,s,*records]:
    backup=f.with_name(f.name+'.pre_duplicate_fix')
    if backup.exists(): raise SystemExit(f'Backup already exists: {backup}')
for f in [r,s,*records]: shutil.copy2(f,f.with_name(f.name+'.pre_duplicate_fix'))
r.write_text(new); s.write_text(newjob)
# Refresh only hashes of the two files changed by this validated patch.
for record in records:
    lines=[]
    for line in record.read_text().splitlines():
        digest,name=line.split(None,1); path=Path(name.lstrip('*'))
        if path.resolve() in (r.resolve(),s.resolve()):
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(digest+'  '+name.lstrip('*'))
    record.write_text('\n'.join(lines)+'\n')
    (record.parent/'SMOKE_OK').unlink(missing_ok=True)
print('Patched relay.py and run_relay.sbatch; backups saved. No GPU calculations run.')

