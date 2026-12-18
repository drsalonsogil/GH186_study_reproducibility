#!/usr/bin/env python3
import argparse,csv,json
from pathlib import Path
from parse_aim import write_csv
p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path('aim_selected')); p.add_argument('--manifest',type=Path,default=Path('aim_frames.txt')); p.add_argument('--tag',default='medium'); p.add_argument('--allow-partial',action='store_true'); a=p.parse_args()
frames=[l.split()[0] for l in a.manifest.read_text().splitlines() if l.strip() and not l.lstrip().startswith('#')]
if len(frames)!=len(set(frames)) or not frames: raise SystemExit('Empty or duplicate frames')
rows=[]; quality=[]; missing=[]
for frame in frames:
    d=a.root/frame/f'multiwfn_{a.tag}'
    if not (d/'COMPLETE').is_file(): missing.append(frame); continue
    q=json.loads((d/'aim_quality.json').read_text()); rr=list(csv.DictReader((d/'aim_charges.csv').open()))
    if q['status']!='PASS' or len(rr)!=113 or f"{int(q['segment']):02d}_{int(q['frame']):03d}"!=frame or {int(r['qm_index_assumed_1based']) for r in rr}!=set(range(1,114)): raise SystemExit(f'Invalid result {frame}')
    quality.append(q); rows.extend(rr)
if missing and not a.allow_partial: raise SystemExit('Missing complete frames: '+', '.join(missing))
if not rows: raise SystemExit('No validated frames')
write_csv(a.root/f'AIM_ATOMIC_{a.tag}.csv',rows); write_csv(a.root/f'AIM_QUALITY_{a.tag}.csv',quality)
print(f'Validated {len(quality)}/{len(frames)} frames; {len(rows)} atomic rows. Missing: {missing}')
