#!/usr/bin/env python3
"""Opt-in migration of the existing PeOpgD V2 production to flagged SCF fallback.
Run only with all relay jobs stopped. No original QM_eMMa source is modified.
"""
from pathlib import Path
import hashlib, shutil, subprocess, datetime
root=Path.cwd(); stamp=datetime.datetime.now().strftime('%Y%m%dT%H%M%S')
paths={n:root/n for n in ('electronic_hook.py','relay.py','merge.py','run_relay.sbatch')}
old={n:p.read_text() for n,p in paths.items()}; new=old.copy()
def replace(n,a,b):
    if new[n].count(a)!=1: raise SystemExit(f'Unexpected {n} structure: {a[:100]}')
    new[n]=new[n].replace(a,b,1)
replace('electronic_hook.py',"    if not mf.converged: raise RuntimeError('Population analysis requires strict SCF convergence')",'''    converged=bool(mf.converged)
    if not converged:
        print('RELAY_SCF_FLAG nonconverged density; provisional electronic properties',flush=True)
    if not np.isfinite(float(energy)): raise RuntimeError('Nonfinite SCF energy')''')
replace('electronic_hook.py','    p=host(dm); s=host(mf.get_ovlp()); mol=mf.mol','    p=host(dm); s=host(mf.get_ovlp()); mol=mf.mol\n    if not np.isfinite(p).all() or not np.isfinite(s).all(): raise RuntimeError("Nonfinite density or overlap")')
replace('electronic_hook.py',"    data['basic_seconds']=tbase;", "    data['scf_converged']=np.bool_(converged)\n    for key,value in data.items():\n        if not np.isfinite(value).all(): raise RuntimeError(f'Nonfinite electronic property: {key}')\n    data['basic_seconds']=tbase;")
# Replace only the known duplicate selector, preserving all frame geometry checks in finish().
n='relay.py'; start=new[n].find('def select_captures(caps, count):'); end=new[n].find('def finish(chunk,source,start,stop,seg):',start)
if start<0 or end<0 or 'Non-equivalent duplicate' not in new[n][start:end]: raise SystemExit('Expected installed duplicate-audit patch not found')
new[n]=new[n][:start]+'''def capture_converged(d):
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

'''+new[n][end:]
replace('relay.py',"                if 'dipole_eA_origin_first_QM' in d:","                row['scf_status']=audit[k]['scf_status']\n                if 'dipole_eA_origin_first_QM' in d:")
# Merge status for old validated chunks; preserve full atomic CSV and tag its rows too.
replace('merge.py',"            seen.add(key);row['population_file']", "            row.setdefault('scf_status','converged')\n            seen.add(key);row['population_file']")
replace('merge.py',"rows.sort(key=lambda r:(int(r['segment']),int(r['frame'])))", "rows.sort(key=lambda r:(int(r['segment']),int(r['frame'])))\nif 'scf_status' not in fields: fields.append('scf_status')\nstatus={(r['segment'],r['frame']):r['scf_status'] for r in rows}\nwith (a.results/'SCF_RETRY.csv').open('w') as h:\n    w=csv.DictWriter(h,fieldnames=['segment','frame','nc_time_ps','scf_status','population_file']);w.writeheader()\n    for r in rows:\n        if r['scf_status']!='converged': w.writerow({k:r[k] for k in w.fieldnames})\nprint('Strictly converged selected frames:',sum(v=='converged' for v in status.values()),' / ',len(rows))")
replace('merge.py',"writer=csv.DictWriter(h,fieldnames=reader.fieldnames);writer.writeheader()\n            for row in reader: writer.writerow(row)","writer=csv.DictWriter(h,fieldnames=reader.fieldnames+['scf_status']);writer.writeheader()\n            for row in reader:\n                row['scf_status']=status[(row['segment'],row['frame'])]; writer.writerow(row)")
for n in ('electronic_hook.py','relay.py','merge.py'): compile(new[n],n,'exec')
records=list(root.glob('results_production_h*/code_hashes.txt'))+list(root.glob('results_smoke_h*/code_hashes.txt'))
prod=root/'results_production_h0'/'code_hashes.txt'
if prod not in records: raise SystemExit('Missing existing production provenance')
# Only migrate h0 production. Other modes retain old hashes, requiring a separate workflow.
subprocess.run(['sha256sum','--quiet','-c',str(prod)],check=True)
# Acquire the same lock as sbatch before editing. User must also cancel pending jobs.
import fcntl
with (prod.parent/'.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    backup=root/f'backup_before_flagged_scf_{stamp}'; backup.mkdir()
    for n,p in paths.items(): shutil.copy2(p,backup/n)
    shutil.copy2(prod,backup/'code_hashes.txt')
    for n in ('electronic_hook.py','relay.py','merge.py'): paths[n].write_text(new[n])
    lines=[]
    for line in prod.read_text().splitlines():
        digest,name=line.split(None,1); name=name.lstrip('*'); p=Path(name)
        if p.resolve() in (paths['electronic_hook.py'],paths['relay.py']): digest=hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(digest+'  '+name)
    prod.write_text('\n'.join(lines)+'\n')
    subprocess.run(['sha256sum','--quiet','-c',str(prod)],check=True)
    (prod.parent/f'protocol_migration_{stamp}.txt').write_text('Legacy COMPLETE chunks used original strict SCF gate. New chunks permit provisional finite nonconverged captures, tagged scf_status. Converged duplicate preferred. Strict duplicate and geometry tolerances unchanged. Backup: '+str(backup)+'\n')
print('Patched h0 production. Backups:',backup)
print('Do not interpret provisional frames as converged; see SCF_RETRY.csv after merge.')
