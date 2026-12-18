#!/usr/bin/env python3
"""Read-only inventory and restartable 01–10 AIM planning for installed V3.
Run from PeOpgD_electronic_v3, with the original scripts kept unchanged.
"""
import argparse, csv, hashlib, json, os, re, sys, tempfile
from pathlib import Path
from collections import Counter

ROOT=Path.cwd()
RES=ROOT/'results_production_v3'
AIM=ROOT/'aim_selected'
RESP=ROOT/'results_resp_v1'
CHUNK='[0-9]'*7+'_'+'[0-9]'*7
TAG='standard_v3fix'

def readcsv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))

def save_new(p,text):
    if p.exists():
        if p.read_text()!=text: raise ValueError(f'{p} differs; choose another name (no overwrite)')
        return
    with p.open('x') as f: f.write(text)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def mapping():
    p=ROOT/'trajectories.tsv'
    d={}
    if p.exists():
        for line in p.read_text().splitlines():
            if not line.strip():continue
            s,n=line.split('\t')
            if s in d: raise ValueError('Duplicate trajectory mapping: '+s)
            d[s]=n
    return d

def source(seg,base,mp):
    from scipy.io import netcdf_file
    d=base/seg
    if seg in mp:
        p=d/mp[seg]
    else:
        fs=sorted(d.glob('*.nc'))
        if len(fs)!=1: raise ValueError(f'{seg}: ambiguous NC; specify trajectories.tsv: {fs}')
        p=fs[0]
    p=p.resolve(strict=True)
    with netcdf_file(str(p),'r',mmap=True) as f:
        n=f.variables['coordinates'].shape[0]
        if n<1:raise ValueError(f'Empty trajectory {p}')
        t0=float(f.variables['time'][0]); t1=float(f.variables['time'][-1])
    prov=RES/seg/'provenance.txt'
    problems=[]
    if prov.exists():
        lines=prov.read_text().splitlines()
        if Path(lines[0]).resolve()!=p or lines[1]!=f'{p.stat().st_size} {int(p.stat().st_mtime)}':
            problems.append('NC provenance changed')
        for line in lines[2:]:
            old,name=line.split(maxsplit=1); name=name.strip()
            q=d/Path(name).name
            if not q.is_file() or sha(q)!=old: problems.append('input changed: '+q.name)
    elif any((RES/seg).glob(CHUNK)):
        problems.append('missing provenance')
    return p,n,t0,t1,problems

def records(seg,only_frame=None):
    rows={}
    for ch in sorted((RES/seg).glob(CHUNK)):
        if not (ch/'COMPLETE').is_file(): continue
        first,last=map(int,ch.name.split('_'))
        if only_frame is not None and not first<=only_frame<=last:continue
        rr=readcsv(ch/'relay_electronic.csv')
        if int((ch/'COMPLETE').read_text())!=len(rr): raise ValueError(f'count mismatch {ch}')
        if {int(r['frame']) for r in rr}!=set(range(first,last+1)):raise ValueError(f'chunk frame mismatch {ch}')
        advanced_file=ch/f'advanced_{TAG}'/'frames.csv'
        adv={}
        if advanced_file.is_file():
            for a in readcsv(advanced_file):
                i=int(a['frame'])
                if i in adv or int(a['segment'])!=int(seg):raise ValueError(f'advanced duplicate/mismatch {ch}')
                adv[i]=a
        for r in rr:
            i=int(r['frame'])
            if only_frame is not None and i!=only_frame:continue
            if int(r['segment'])!=int(seg) or i in rows:raise ValueError(f'duplicate/mismatch {seg}:{i}')
            n=r['population_file']
            checkpoint=ch/'wavefunctions'/n
            strict=r['scf_status']=='converged'
            spec=dict(segment=seg,frame=i,nc_time_ps=float(r['nc_time_ps']),chunk=str(ch.resolve()),population_file=n,scf_status=r['scf_status'],energy_Eh=float(r['energy_Eh']))
            rsp=RESP/'frames'/seg/f'{i:07d}.json'
            respok=False
            if rsp.is_file():
                x=json.loads(rsp.read_text());respok=x.get('status')=='PASS' and x.get('spec')==spec
            frame=f'{seg}_{i:03d}'
            ac=AIM/frame/'multiwfn_medium'
            aimok=False
            if (ac/'COMPLETE').is_file():
                try:
                    q=json.loads((ac/'aim_quality.json').read_text())
                    at=readcsv(ac/'aim_charges.csv')
                    meta=json.loads((AIM/frame/'metadata.json').read_text())
                    aimok=(q['status']=='PASS' and int(q['segment'])==int(seg) and int(q['frame'])==i
                        and len(at)==113 and {int(a['qm_index_assumed_1based']) for a in at}==set(range(1,114))
                        and meta['scf_status']=='converged' and Path(meta['checkpoint']).resolve()==checkpoint.resolve()
                        and float(meta['nc_time_ps'])==spec['nc_time_ps'])
                except (OSError,ValueError,KeyError): pass
            rows[i]=dict(r=r,chunk=ch,wf=checkpoint,strict=strict,advanced=bool(i in adv and adv[i].get('advanced_errors')=='{}'),resp=respok,aim=aimok)
    return rows

def audit(base,segments,quiet=False):
    mp=mapping(); info={}
    if not quiet:
        print('SEG  NC   SCF strict prov  WF   V3  RESP  AIM  SOURCE')
    for s in segments:
        p,n,t0,t1,issues=source(s,base,mp)
        rr=records(s)
        if set(rr)-set(range(1,n+1)):issues.append('result frame outside NC')
        missing=set(range(1,n+1))-set(rr)
        if not quiet:
            print(f'{s:3} {n:4} {len(rr):5} {sum(v["strict"] for v in rr.values()):5} '
                  f'{sum(not v["strict"] for v in rr.values()):4} {sum(v["wf"].is_file() for v in rr.values()):4} '
                  f'{sum(v["advanced"] for v in rr.values()):4} {sum(v["resp"] for v in rr.values()):5} '
                  f'{sum(v["aim"] for v in rr.values()):4}  {p.name} {t0:.3f}–{t1:.3f} ps'
                  +('  WARNING: '+ '; '.join(issues) if issues else ''))
        info[s]=(p,n,rr,issues,missing)
    if not quiet:
        print('TOTAL',sum(v[1] for v in info.values()),'NC frames; ',sum(len(v[4]) for v in info.values()),'SCF frames missing')
        print('WF counts retained selected wavefunctions; V3 counts advanced successful frames; RESP/AIM counts accepted records.')
    return info

def gpu(base):
    info=audit(base,[f'{i:02}' for i in range(1,11)])
    for s,(p,n,rr,issues,missing) in info.items():
        if issues:raise ValueError(f'{s}: {issues}; resolve before submitting')
        if int(s)<=8 and missing:raise ValueError(f'{s}: old SCF coverage incomplete; review separately')
        if int(s)>=9 and not missing:print(f'{s} already complete; do not submit unnecessary SCF task')
    old=ROOT/'run_relay.sbatch'; raw=old.read_text()
    raw,n=re.subn(r'(?m)^#SBATCH --array=1-8%8$', '#SBATCH --array=9-10%2',raw)
    if n!=1: raise ValueError('Unrecognized array directive in installed runner; inspect rather than guessing')
    raw,n=re.subn(r'\^0\[1-8\]\$',r'^(09|10)$',raw)
    if n!=1: raise ValueError('Unrecognized segment guard in installed runner')
    # The script checksum is included in provenance for 09–10 only.
    raw,n=re.subn(r'\$ROOT/run_relay\.sbatch',r'$ROOT/run_relay_0910.sbatch',raw)
    if n!=1:raise ValueError('Unrecognized runner hash rule')
    save_new(ROOT/'run_relay_0910.sbatch',raw)
    # Existing mapping must cover all segments when enabled. Extend without changing old paths.
    mp=mapping()
    if (ROOT/'trajectories.tsv').exists() and any(s not in mp for s in info):
        raise ValueError('Existing trajectories.tsv lacks entries. Add missing segment(s) explicitly, then re-run.')
    print('Prepared run_relay_0910.sbatch (original unchanged)')

def prepare_aim(base,segments,name):
    if not re.fullmatch(r'[A-Za-z0-9_-]+',name):raise ValueError('Unsafe manifest name')
    info=audit(base,segments)
    full=[];pending=[];excluded=[]
    for s,(p,n,rr,issues,missing) in info.items():
        if issues or missing:raise ValueError(f'{s}: source or SCF coverage invalid; resolve before planning AIM')
        for i,v in sorted(rr.items()):
            frame=f'{s}_{i:03d}'
            if not v['strict']:
                excluded.append(frame);continue
            full.append(frame)
            if v['aim']:continue
            if (AIM/frame/'multiwfn_medium'/'COMPLETE').exists():raise ValueError(f'Invalid pre-existing AIM COMPLETE: {frame}; inspect separately')
            if not v['wf'].is_file():raise ValueError(f'Missing strict checkpoint {frame}; do not repeat whole segment automatically')
            pending.append(frame)
    for suffix,vals in [('all',full),('pending',pending),('excluded_nonstrict',excluded)]:
        save_new(ROOT/f'{name}_{suffix}.txt',''.join(x+'\n' for x in vals))
    print(f'AIM: {len(full)} strict, {len(full)-len(pending)} existing PASS, {len(pending)} pending, {len(excluded)} provisional excluded')

def aim_export(frame):
    # The existing selected exporter checks density reconstruction, orbital orthogonality and electron count.
    if not re.fullmatch(r'\d{2}_\d{3,}',frame):raise ValueError('Invalid frame name')
    s,t=frame.split('_'); i=int(t)
    rr=records(s,i); v=rr[i]
    if not v['strict']: raise ValueError('AIM requires strict SCF')
    dest=AIM/frame
    if v['aim']:
        print('Existing validated AIM:',frame);return
    if (dest/'multiwfn_medium'/'COMPLETE').exists():raise ValueError('Invalid prior AIM COMPLETE')
    files=['embedded.molden','atom_mapping.csv','metadata.json']
    exists=[(dest/f).exists() for f in files]
    if all(exists):
        m=json.loads((dest/'metadata.json').read_text())
        if (int(m['frame'])!=i or int(m['segment'])!=int(s) or m['scf_status']!='converged'
            or Path(m['checkpoint']).resolve()!=v['wf'].resolve()
            or float(m['nc_time_ps'])!=float(v['r']['nc_time_ps'])
            or (dest/'atom_mapping.csv').read_bytes()!=(v['chunk']/'atom_mapping.csv').read_bytes()
            or not (dest/'embedded.molden').stat().st_size):
            raise ValueError(f'Existing export identity mismatch {frame}')
        print('Existing export:',frame); return
    if any(exists):raise ValueError(f'Partial previous export {frame}; inspect before retry')
    if not v['wf'].is_file():raise ValueError(f'Missing checkpoint {frame}')
    import export_qtaim
    AIM.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.export_',dir=AIM) as tmp:
        tmp=Path(tmp)
        export_qtaim.export_one(RES,tmp,f'{s}:{i}')
        produced=tmp/frame
        dest.mkdir(exist_ok=True)
        for f in produced.iterdir():
            if (dest/f.name).exists():raise ValueError(f'Unexpected existing {dest/f.name}')
            os.replace(f,dest/f.name)
    print('Exported validated Molden:',frame)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT.parent)
    sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('audit','prepare-aim'):
        q=sub.add_parser(cmd);q.add_argument('--segments',nargs='+',default=[f'{i:02}' for i in range(1,11)])
        if cmd=='prepare-aim':q.add_argument('--name',required=True)
    sub.add_parser('prepare-gpu')
    q=sub.add_parser('aim-export');q.add_argument('frame')
    a=p.parse_args()
    if hasattr(a,'segments'):
        if len(set(a.segments))!=len(a.segments) or any(s not in {f'{i:02}' for i in range(1,11)} for s in a.segments):p.error('Invalid segments')
    if a.cmd=='audit':audit(a.base,a.segments)
    elif a.cmd=='prepare-gpu':gpu(a.base)
    elif a.cmd=='prepare-aim':prepare_aim(a.base,a.segments,a.name)
    elif a.cmd=='aim-export':aim_export(a.frame)

if __name__=='__main__':main()
