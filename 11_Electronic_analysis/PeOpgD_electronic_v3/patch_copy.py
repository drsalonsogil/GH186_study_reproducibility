import ast, shutil, sys
from pathlib import Path
src,dst=map(Path,sys.argv[1:3]); dst.mkdir(parents=True,exist_ok=False)
for name in ['qm_emma','bin']: shutil.copytree(src/name,dst/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
f=dst/'qm_emma/engine.py'; code=f.read_text(); tree=ast.parse(code)
# Known QMEMMAEngine.compute from bestSCF patch: one result return with gradients.
classes=[x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='QMEMMAEngine']
assert len(classes)==1
methods=[x for x in classes[0].body if isinstance(x,ast.FunctionDef) and x.name=='compute']; assert len(methods)==1
returns=[x for x in ast.walk(methods[0]) if isinstance(x,ast.Return) and isinstance(x.value,ast.Call) and {'energy','grad_qm','grad_mm'} <= {k.arg for k in x.value.keywords}]
if len(returns)!=1: raise RuntimeError('Unexpected engine return structure; inspect engine.py before patching')
names={x.id for x in ast.walk(methods[0]) if isinstance(x,ast.Name)}
if not {'mf','dm','energy'}<=names: raise RuntimeError('Unexpected SCF local variables')
lines=code.splitlines(keepends=True); i=returns[0].lineno-1; indent=lines[i][:returns[0].col_offset]
lines.insert(i,indent+'from qm_emma.electronic_hook import capture\n'+indent+'capture(mf, dm, energy)\n')
new=''.join(lines); compile(new,str(f),'exec'); f.write_text(new)
shutil.copy2(Path(__file__).with_name('electronic_hook.py'),dst/'qm_emma/electronic_hook.py')
print('Patched isolated copy:',f)
