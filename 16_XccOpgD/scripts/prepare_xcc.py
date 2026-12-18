#!/usr/bin/env python3
"""Lossless content-addressed selection, scalar audit, and installation."""
import argparse,csv,gzip,hashlib,io,json,os,re,shutil,tempfile,zipfile
from pathlib import Path,PurePosixPath
from collections import defaultdict,Counter
MIB=2**20
HERE=Path(__file__).resolve().parent
SECTION='16_XccOpgD'
LABELS=('methionine','laptop')

def req(condition,msg):
    if not condition:raise RuntimeError(msg)
def rel(s):
    q=PurePosixPath(s);req(s and s!='.' and q.as_posix()==s and not q.is_absolute() and '..' not in q.parts and '\\' not in s and ':' not in s,'Unsafe path '+s);return q
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(MIB),b''):h.update(x)
    return h.hexdigest()
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def tsv(p,data,fields):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fields,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(data)
def manifest(p):
    m={}
    for l in p.read_text(encoding='utf-8').splitlines():
        if l:
            h,n=l.split('  ',1);rel(n);req(n not in m and len(h)==64,'Bad checksum entry');m[n]=h
    return m
def write_manifest(p,m):
    p.write_text(''.join(f'{h}  {r}\n' for r,h in sorted(m.items())),encoding='utf-8')
def verify(root):
    m=manifest(root/'SHA256SUMS')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'SHA256SUMS'}
    req(actual==set(m),'Inventory mismatch: '+str(root))
    for n,h in m.items():
        p=root/n;req(not p.is_symlink() and sha(p)==h,'Hash mismatch: '+n)
    return m
def source_path(root,r):
    p=root/rel(r);req(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root),'Missing or unsafe source '+r);return p

def series_data(p):
    fields=[];data=[];bad=0;resets=0;previous=None
    with p.open('r',encoding='utf-8',errors='replace') as f:
        for line in f:
            s=line.strip()
            if s.startswith('#! FIELDS'):fields.append(' '.join(s.split()[2:]));continue
            if not s or s.startswith('#'):continue
            parts=s.split()
            try:
                vals=tuple(float(i) for i in parts)
            except ValueError:bad+=1;continue
            if previous is not None and vals[0]<=previous:resets+=1
            previous=vals[0];data.append(vals)
    return fields,data,bad,resets
def series_audit(root,mapping,out):
    summaries=[];primary={};aggregates=[]
    for r in mapping:
        p=PurePosixPath(r['path'])
        if p.name!='US' and r['role']!='historical_analysis_series' and p.name not in {'PUCK','HILLS','HILLS_conv','META'}:continue
        fields,data,bad,resets=series_data(root/p)
        summaries.append(dict(path=r['path'],fields=' | '.join(dict.fromkeys(fields)),rows=len(data),first_time=data[0][0] if data else '',last_time=data[-1][0] if data else '',nonincreasing_time=resets,malformed_rows=bad))
        if p.name=='US':primary.setdefault(p.parent.name,[]).append((r['path'],r['sha256'],data))
        if r['role']=='historical_analysis_series':aggregates.append((r['path'],r['sha256'],data,p.name.rsplit('-',1)[-1]))
    compare=[]
    for path,h,data,wid in aggregates:
        for candidate,ch,cd in primary.get(wid,[]):
            # Ignore time only for the diagnostic equality of sampled CV tuples.
            common=sum((Counter(x[1:] for x in data)&Counter(x[1:] for x in cd)).values())
            compare.append(dict(path=path,candidate=candidate,exact_bytes=h==ch,rows=len(data),candidate_rows=len(cd),matching_cv_rows=common))
    tsv(out/'series_summary.tsv',summaries,['path','fields','rows','first_time','last_time','nonincreasing_time','malformed_rows'])
    tsv(out/'analysis_series_matches.tsv',compare,['path','candidate','exact_bytes','rows','candidate_rows','matching_cv_rows'])

def amber_labels(p):
    arrays={};key=None;width=None
    for line in p.open(encoding='ascii',errors='replace'):
        if line.startswith('%FLAG '):key=line.split()[1];width=None
        elif line.startswith('%FORMAT') and key in {'ATOM_NAME','RESIDUE_LABEL','RESIDUE_POINTER'}:
            m=re.search(r'[aAiI](\d+)',line);width=int(m.group(1)) if m else None;arrays[key]=[]
        elif line.startswith('%'):continue
        elif width and key in arrays:
            s=line.rstrip('\r\n');arrays[key].extend(s[i:i+width].strip() for i in range(0,len(s),width) if s[i:i+width].strip())
    names=arrays.get('ATOM_NAME',[]);labels=arrays.get('RESIDUE_LABEL',[]);ptr=[int(x) for x in arrays.get('RESIDUE_POINTER',[])]
    req(len(labels)==len(ptr) and names and ptr,'Could not parse Amber atoms/residues: '+str(p))
    return names,labels,ptr
def atom_report(root,mapping,out):
    # Parse each distinct topology only once and identify all atoms explicitly used in PLUMED.
    import bisect
    top={};by_dir={str(PurePosixPath(r['path']).parent):r for r in mapping if r['role']=='topology'}
    result=[];qms=[]
    for r in mapping:
        p=PurePosixPath(r['path'])
        if p.name=='qmmm_region.pdb':
            lines=[l for l in (root/p).read_text(errors='replace').splitlines() if l.startswith(('ATOM  ','HETATM'))]
            qms.append(dict(path=r['path'],pdb_atom_records=len(lines),residues=';'.join(sorted({l[17:27].strip() for l in lines}))))
        if p.name!='plumed.dat':continue
        t=by_dir.get(str(p.parent))
        if t is None:continue
        h=t['sha256']
        if h not in top:top[h]=amber_labels(root/t['path'])
        names,labels,ptr=top[h]
        ids=set()
        for line in (root/p).read_text().splitlines():
            if line.lstrip().startswith('#'):continue
            for m in re.finditer(r'\b(?:ATOMS|GROUPA|GROUPB)=([\d,]+)',line):
                ids.update(int(x) for x in m.group(1).split(',') if x)
        for i in sorted(ids):
            req(1<=i<=len(names),'PLUMED atom out of bounds')
            j=bisect.bisect_right(ptr,i)-1
            result.append(dict(plumed_path=r['path'],atom=i,atom_name=names[i-1],amber_residue_index=j+1,amber_residue_label=labels[j],topology_sha256=h))
    tsv(out/'plumed_atom_labels.tsv',result,['plumed_path','atom','atom_name','amber_residue_index','amber_residue_label','topology_sha256'])
    tsv(out/'qm_pdb_records.tsv',qms,['path','pdb_atom_records','residues'])

def pack(a):
    root=a.root.resolve();out=a.out.resolve();req(root.is_dir() and not out.exists() and root not in out.parents,'Use a new ZIP outside source')
    selected=[r for r in rows(a.selection) if r['dataset']==a.label];req(selected,'No selected paths')
    # Detect scripts which explicitly name the nominal final restart as an input.
    scripts=defaultdict(list)
    for r in selected:
        p=PurePosixPath(r['path'])
        if p.suffix=='.sub':
            s=source_path(root,r['path']).read_text(errors='replace')
            scripts[str(p.parent)].append(s)
    with tempfile.TemporaryDirectory(prefix='Xcc_pack_',dir=out.parent) as tmp:
        base=Path(tmp)/a.label;base.mkdir();(base/'objects').mkdir()
        mapping=[];omitted=[];seen=set();total=0
        for r in selected:
            path=r['path'];p=source_path(root,path);q=PurePosixPath(path);role=r['role']
            req(path not in seen and p.stat().st_size==int(r['bytes']),'Source changed: '+path);seen.add(path)
            if role=='umbrella_final_optional':
                # Preserve terminal branch and product representatives and any literal -c input.
                uses=any(re.search(r'(?m)(?:^|\s)-c\s+["\']?(?:\./)?'+re.escape(q.name)+r'(?:["\']|\s|$)',s) for s in scripts[str(q.parent)])
                if q.parent.name not in {'01','26','34'} and not uses:
                    omitted.append(dict(path=path,reason='nominal final restart; seed candidates archived; not literal -c input in available scripts'));continue
                role='selected_final_restart'
            h=sha(p);req(not r['sha256'] or h==r['sha256'],'Audit SHA changed: '+path)
            obj='objects/'+h+'.gz';dest=base/obj
            if not dest.exists():
                with p.open('rb') as f,dest.open('wb') as raw,gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=5) as gz:shutil.copyfileobj(f,gz)
                with gzip.open(dest,'rb') as f:
                    v=hashlib.sha256()
                    for chunk in iter(lambda:f.read(MIB),b''):v.update(chunk)
                req(v.hexdigest()==h,'Compressed bytes verification failed')
                total+=dest.stat().st_size
                req(total<=a.max_mib*MIB,f'Compressed selection exceeds {a.max_mib} MiB; no ZIP written. Review scope.')
            mapping.append(dict(path=path,bytes=p.stat().st_size,sha256=h,role=role,object=obj))
            if role=='simulation_input' or q.name=='qmmm_region.pdb':
                # Accessible human-readable original inputs; small duplication intentional.
                dst=base/'inputs'/q;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dst)
        tsv(base/'source_map.tsv',mapping,['path','bytes','sha256','role','object'])
        tsv(base/'not_retained.tsv',omitted,['path','reason'])
        series_audit(root,mapping,base)
        atom_report(root,mapping,base)
        report={'dataset':a.label,'selected_files':len(mapping),'unique_objects':len(list((base/'objects').iterdir())),'compressed_objects_mib':total/MIB,'omitted_nominal_finals':len(omitted),'trajectories':0}
        (base/'pack_summary.json').write_text(json.dumps(report,indent=2)+'\n')
        write_manifest(base/'SHA256SUMS',{p.relative_to(base).as_posix():sha(p) for p in base.rglob('*') if p.is_file()});verify(base)
        with zipfile.ZipFile(out,'x',zipfile.ZIP_STORED) as z:
            for p in sorted(base.rglob('*')):
                if p.is_file():z.write(p,a.label+'/'+p.relative_to(base).as_posix())
        with zipfile.ZipFile(out) as z:req(z.testzip() is None,'ZIP CRC error')
        print(json.dumps(report,indent=2));print('PACK:',out,round(out.stat().st_size/MIB,2),'MiB')
        # Compact scientific review without uploading the heavy pack to ChatGPT.
        review=out.with_name(out.stem+'_review.zip')
        with zipfile.ZipFile(review,'x',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(base.glob('*')):
                if p.is_file():z.write(p,p.name)
        print('REVIEW:',review)

def install(a):
    repo=a.repo.resolve();dest=repo/SECTION;checksum=repo/'00_Provenance/SHA256SUMS'
    req((repo/'.git').exists() and checksum.is_file() and not checksum.is_symlink(),'Expected GH186 working repository')
    if dest.exists():
        entries=list(dest.iterdir());req(not dest.is_symlink() and (not entries or (len(entries)==1 and entries[0].name=='README.md' and 'Pending: XccOpgD.' in entries[0].read_text())),'Section already populated')
    old=manifest(checksum);prefix=SECTION+'/'
    for r,h in old.items():
        if r.startswith(prefix):req((repo/r).is_file() and sha(repo/r)==h,'Original section checksum mismatch')
    parent=Path(tempfile.mkdtemp(prefix='GH186_Xcc_stage_',dir=repo.parent));stage=parent/SECTION
    shutil.copytree(a.docs,stage);(stage/'objects').mkdir()
    labels=set()
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        tmp=Path(tmp)
        for pack in a.packs:
            with zipfile.ZipFile(pack) as z:
                names=z.namelist();req(len(names)==len(set(names)),'Duplicate ZIP names')
                roots={rel(n).parts[0] for n in names};req(len(roots)==1 and roots<=set(LABELS) and not roots&labels,'Wrong dataset pack')
                label=next(iter(roots));labels.add(label)
                req(sum(i.file_size for i in z.infolist())<=a.max_pack_mib*MIB,'Pack exceeds review size')
                for i in z.infolist():
                    q=tmp/rel(i.filename);q.parent.mkdir(parents=True,exist_ok=True)
                    req(not i.is_dir(),'Unexpected directory')
                    with z.open(i) as f,q.open('xb') as g:shutil.copyfileobj(f,g)
            src=tmp/label;verify(src)
            for p in (src/'objects').iterdir():
                q=stage/'objects'/p.name
                if q.exists():
                    # gzip output may vary by platform; verify decompressed identity.
                    req(gzip.open(p,'rb').read()==gzip.open(q,'rb').read(),'Object collision')
                else:shutil.copyfile(p,q)
            prov=stage/'provenance'/label;prov.mkdir(parents=True)
            for p in src.iterdir():
                if p.is_file():shutil.copyfile(p,prov/p.name)
            shutil.copytree(src/'inputs',stage/'inputs'/label)
        req(labels==set(LABELS),'Both packs required')
    write_manifest(stage/'SHA256SUMS',{p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()});m=verify(stage)
    total=sum(p.stat().st_size for p in stage.rglob('*') if p.is_file());print('STAGE:',stage,round(total/MIB,2),'MiB')
    if not a.apply: print('Dry-run only');return
    backup=parent/'backup';backup.mkdir();shutil.copy2(checksum,backup/'SHA256SUMS')
    new={r:h for r,h in old.items() if not r.startswith(prefix)};new.update({prefix+r:h for r,h in m.items()});new[prefix+'SHA256SUMS']=sha(stage/'SHA256SUMS')
    write_manifest(parent/'root_SHA256SUMS',new)
    had=dest.exists()
    try:
        if had:dest.rename(backup/SECTION)
        shutil.copytree(stage,dest);verify(dest);os.replace(parent/'root_SHA256SUMS',checksum)
    except Exception:
        if dest.exists() and (not had or (backup/SECTION).exists()):shutil.rmtree(dest)
        if had and (backup/SECTION).exists():(backup/SECTION).rename(dest)
        shutil.copy2(backup/'SHA256SUMS',checksum);raise
    print('INSTALLED:',dest,'\nBACKUP:',backup,'\nNo git commit or push.')

def restore(a):
    section=a.section.resolve();out=a.out.resolve();req(not out.exists() and section not in out.parents and out!=section,'Restore to new external directory')
    rr=rows(section/'provenance'/a.label/'source_map.tsv')
    rr=[r for r in rr if r['path'].startswith(a.prefix)] if a.prefix else rr
    req(rr,'No matching paths');out.mkdir(parents=True)
    for r in rr:
        q=out/rel(r['path']);q.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(section/rel(r['object']),'rb') as f,q.open('xb') as g:shutil.copyfileobj(f,g)
        req(sha(q)==r['sha256'],'Restored hash mismatch')
    print('Restored',len(rr),'files to',out)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    b=s.add_parser('pack');b.add_argument('--root',type=Path,required=True);b.add_argument('--label',choices=LABELS,required=True);b.add_argument('--out',type=Path,required=True);b.add_argument('--selection',type=Path,default=HERE/'selection.tsv');b.add_argument('--max-mib',type=int,default=650);b.set_defaults(func=pack)
    b=s.add_parser('install');b.add_argument('--repo',type=Path,required=True);b.add_argument('--packs',type=Path,nargs=2,required=True);b.add_argument('--docs',type=Path,default=HERE/'docs');b.add_argument('--max-pack-mib',type=int,default=700);b.add_argument('--apply',action='store_true');b.set_defaults(func=install)
    b=s.add_parser('restore');b.add_argument('--section',type=Path,required=True);b.add_argument('--label',choices=LABELS,required=True);b.add_argument('--out',type=Path,required=True);b.add_argument('--prefix',default='');b.set_defaults(func=restore)
    a=p.parse_args();a.func(a)
if __name__=='__main__':main()
