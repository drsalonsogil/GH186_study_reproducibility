"""Keep selected wavefunctions; preserve both small V2 electronic captures."""
import csv,sys
from pathlib import Path
p=Path(sys.argv[1]); assert (p/'COMPLETE').is_file()
with (p/'relay_electronic.csv').open() as f:
    keep={r['population_file'] for r in csv.DictReader(f)}
assert len(keep)==int((p/'COMPLETE').read_text())
for n in keep:
    if not (p/'wavefunctions'/n).is_file(): raise RuntimeError(f'Missing selected checkpoint {p/n}')
for f in (p/'wavefunctions').glob('*.npz'):
    if f.name not in keep: f.unlink()
