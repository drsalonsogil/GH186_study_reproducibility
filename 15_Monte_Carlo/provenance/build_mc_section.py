#!/usr/bin/env python3
"""Stage and optionally install the audited MC section; no simulations or Git writes."""
import argparse, csv, hashlib, json, os, shutil, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECTION = '15_Monte_Carlo'
V2 = Path('GlucanMC_V2/GlucanMC_GPU_v2')

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()

def table(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))

def read_hashes(p):
    return {r['path']:r['sha256'] for r in table(p)}

def manifest(p):
    m = {}
    for line in p.read_text().splitlines():
        if line.strip():
            h, r = line.split('  ', 1)
            q = Path(r)
            require(len(h)==64 and not q.is_absolute() and '..' not in q.parts and r not in m, 'Invalid checksum entry: '+r)
            m[r] = h
    return m

def write_manifest(p,m):
    p.write_text(''.join(f'{h}  {r}\n' for r,h in sorted(m.items())))

def verify_stage(stage):
    m=manifest(stage/'SHA256SUMS')
    actual={p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file() and p!=stage/'SHA256SUMS'}
    require(actual==set(m), 'Stage inventory mismatch')
    for r,h in m.items():
        p=stage/r
        require(not p.is_symlink() and p.resolve().is_relative_to(stage) and sha(p)==h, 'Stage hash mismatch: '+r)
    return m

def validate_science(source):
    v=source/V2
    code=hashlib.sha256((v/'glucan_mc_v2.py').read_bytes()+(v/'torsion_model.py').read_bytes()).hexdigest()
    model=sha(v/'model.npz')
    require(sha(source/'GlucanMC/model.npz')==model,'V1/V2 model mismatch')
    for run,n,s,passed in [('pilot_v2',177,64,39),('guided_X29',9,64,9),('smoke_v2',177,4,0)]:
        d=v/run
        meta=json.loads((d/'metadata.json').read_text())
        summary=json.loads((d/'run_summary.json').read_text())
        require(meta['code_sha256']==code and meta['model_sha256']==model,'Run hash mismatch: '+run)
        require(meta['replicas']==s and summary['replicas_completed']==s and summary['pairs']==n and summary['screen_pass']==passed,'Run summary mismatch: '+run)
        rows=list(csv.DictReader((d/'populations.csv').open()))
        pairs={(int(r['X']),int(r['y'])) for r in rows}
        require(len(rows)==len(pairs)==n and pairs==set(map(tuple,meta['pairs_resolved'])),'Pair mismatch: '+run)
        require(sum(r['quality']=='screen_pass' for r in rows)==passed,'Screen mismatch: '+run)
        checkpoints={p.name for p in (d/'checkpoints').glob('*.npz')}
        require(checkpoints=={f'replica_{i:05d}.npz' for i in range(1,s+1)},'Checkpoint inventory mismatch: '+run)
        print(f'VERIFIED {run}: {n} pairs, {s} checkpoints, {passed} screen passes')
    for run in ['pilot_10M','smoke_gpu']:
        data=json.loads((source/'GlucanMC'/run/'metadata.json').read_text())
        require(data['model_sha256']==model,'V1 run model mismatch: '+run)

def stage_sources(root,stage):
    known=read_hashes(HERE/'input_checksums.tsv')
    for p,h in read_hashes(HERE/'audited_text_sha256.tsv').items():
        require(p not in known or known[p]==h,'Conflicting audit hashes: '+p)
        known[p]=h
    rows=table(HERE/'inventory.tsv')
    seen=set()
    prov=stage/'provenance'; prov.mkdir()
    with (prov/'source_files.tsv').open('w',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(['source_relative','staged_relative','bytes','sha256','audit_hash_verified'])
        for row in rows:
            r=row['path']; q=Path(r)
            require(not q.is_absolute() and '..' not in q.parts and r not in seen,'Invalid path: '+r)
            seen.add(r)
            p=root/q
            require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root),'Missing or unsafe source: '+r)
            size=int(row['size_bytes'])
            require(p.stat().st_size==size,'Size changed: '+r)
            h=sha(p)
            require(r not in known or known[r]==h,'Audit hash changed: '+r)
            dest=stage/'source'/q;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest)
            require(sha(dest)==h,'Copy mismatch: '+r)
            w.writerow([r,'source/'+r,size,h,r in known])
    require(set(known)<=seen,'Audit hash path absent from inventory')
    validate_science(stage/'source')
    for name in ['inventory.tsv','input_checksums.tsv','audited_text_sha256.tsv']:
        shutil.copy2(HERE/name,prov/name)
    shutil.copy2(HERE/'README_SECTION.md',stage/'README.md')
    shutil.copy2(HERE/'REPLAY.md',stage/'REPLAY.md')
    shutil.copy2(__file__,prov/'build_mc_section.py')
    # Preserve the builder's needed inputs/docs in one directory for reuse.
    shutil.copy2(HERE/'README_SECTION.md',prov/'README_SECTION.md')
    shutil.copy2(HERE/'REPLAY.md',prov/'REPLAY.md')
    m={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}
    write_manifest(stage/'SHA256SUMS',m)
    verify_stage(stage)
    print(f'Staged {len(rows)} original files; {len(known)} matched audit hashes; {sum(int(r["size_bytes"]) for r in rows)/1024**2:.2f} MiB original data.')

def install(stage,repo):
    m=verify_stage(stage)
    dest=repo/SECTION
    checksum=repo/'00_Provenance/SHA256SUMS'
    require((repo/'.git').exists() and checksum.is_file() and not checksum.is_symlink(),'Expected GH186 Git working tree and root checksum')
    old=manifest(checksum)
    prefix=SECTION+'/'
    if dest.exists():
        require(dest.is_dir() and not dest.is_symlink(),'Unsafe section path')
        entries=list(dest.iterdir())
        require(not entries or (len(entries)==1 and entries[0].name=='README.md' and entries[0].is_file() and not entries[0].is_symlink() and 'Pending: Monte Carlo study.' in entries[0].read_text()),'Existing non-placeholder MC section: refusing overwrite')
    for r,h in old.items():
        if r.startswith(prefix):
            p=repo/r
            require(p.is_file() and not p.is_symlink() and sha(p)==h,'Original section checksum mismatch: '+r)
    backup=Path(tempfile.mkdtemp(prefix='GH186_MC_backup_',dir=repo.parent))
    shutil.copy2(checksum,backup/'SHA256SUMS')
    new={r:h for r,h in old.items() if not r.startswith(prefix)}
    new.update({prefix+r:h for r,h in m.items()})
    new[prefix+'SHA256SUMS']=sha(stage/'SHA256SUMS')
    tmp=Path(tempfile.mkdtemp(prefix='GH186_MC_install_',dir=repo.parent))
    had_dest=dest.exists()
    installed=False
    try:
        shutil.copytree(stage,tmp/SECTION)
        verify_stage(tmp/SECTION)
        write_manifest(tmp/'root_SHA256SUMS',new)
        if had_dest:
            dest.rename(backup/SECTION)
        (tmp/SECTION).rename(dest)
        installed=True
        os.replace(tmp/'root_SHA256SUMS',checksum)
        print('Installed:',dest)
        print('Backup:',backup)
        print('Only section and its root checksum entries changed. No Git commit or push.')
    except Exception:
        if installed:
            shutil.rmtree(dest)
        if had_dest and (backup/SECTION).exists():
            (backup/SECTION).rename(dest)
        shutil.copy2(backup/'SHA256SUMS',checksum)
        raise
    finally:
        shutil.rmtree(tmp)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--apply',action='store_true',help='Install after review of scope and limitations')
    a=p.parse_args()
    root=a.source.resolve();repo=a.repo.resolve()
    require(root.is_dir() and repo.is_dir() and root!=repo and root not in repo.parents and repo not in root.parents,'Expected separate source and repository directories')
    stage=Path(tempfile.mkdtemp(prefix='GH186_MC_stage_',dir=repo.parent))/SECTION
    stage.mkdir()
    stage_sources(root,stage)
    print('Stage:',stage)
    if a.apply:
        install(stage,repo)
    else:
        print('Dry run only. Repeat with --apply to install.')
if __name__=='__main__':
    main()
