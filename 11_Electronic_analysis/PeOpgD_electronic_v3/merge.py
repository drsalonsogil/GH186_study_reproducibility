import argparse,csv
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('results',type=Path);a=p.parse_args()
files=sorted(f for f in a.results.glob('[0-9][0-9]/*/relay_electronic.csv') if (f.parent/'COMPLETE').exists() and '.failed.' not in f.parent.name)
if not files: raise SystemExit('No validated chunks')
rows=[]; fields=[]; seen=set()
for f in files:
    with f.open() as h:
        r=csv.DictReader(h)
        for name in r.fieldnames:
            if name not in fields: fields.append(name)
        for row in r:
            key=(row['segment'],row['frame'])
            if key in seen: raise RuntimeError(f'Duplicate frame {key}; do not mix chunk sizes')
            row.setdefault('scf_status','converged')
            seen.add(key);row['population_file']=str((f.parent/'capture'/row['population_file']).resolve());rows.append(row)
rows.sort(key=lambda r:(int(r['segment']),int(r['frame'])))
if 'scf_status' not in fields: fields.append('scf_status')
status={(r['segment'],r['frame']):r['scf_status'] for r in rows}
with (a.results/'SCF_RETRY.csv').open('w') as h:
    w=csv.DictWriter(h,fieldnames=['segment','frame','nc_time_ps','scf_status','population_file']);w.writeheader()
    for r in rows:
        if r['scf_status']!='converged': w.writerow({k:r[k] for k in w.fieldnames})
print('Strictly converged selected frames:',sum(v=='converged' for v in status.values()),' / ',len(rows))
with (a.results/'COMBINED.csv').open('w') as h:
    w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
print('Validated frames:',len(rows),' -> ',a.results/'COMBINED.csv')

# Stream the complete per-atom charges into one independent CSV.
with (a.results/'COMBINED_ATOMIC_CHARGES.csv.tmp').open('w') as h:
    writer=None
    for f in files:
        with (f.parent/'atomic_charges.csv').open() as source:
            reader=csv.DictReader(source)
            if writer is None:
                writer=csv.DictWriter(h,fieldnames=reader.fieldnames+['scf_status']);writer.writeheader()
            for row in reader:
                row['scf_status']=status[(row['segment'],row['frame'])]; writer.writerow(row)
(a.results/'COMBINED_ATOMIC_CHARGES.csv.tmp').replace(a.results/'COMBINED_ATOMIC_CHARGES.csv')
print('Complete per-atom charges ->',a.results/'COMBINED_ATOMIC_CHARGES.csv')
