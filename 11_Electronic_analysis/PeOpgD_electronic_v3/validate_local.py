import numpy as np
from advanced import cm5_fallback,constrained_fit,pyramid,occupied,shell_points
from merge_v3 import join
from pathlib import Path
import tempfile,subprocess,sys,csv
# CM5 antisymmetric pair correction: water, arbitrary coordinates.
z=np.array([8,1,1]);xyz=np.array([[0,0,0],[.96,0,0],[-.24,.93,0]]);q=np.array([-.4,.2,.2]); cm=cm5_fallback(z,xyz,q)
assert abs(cm.sum())<1e-14 and cm[0]<q[0]
print('PASS CM5 charge sum and sign')
# Exact synthetic ESP with constraint.
rng=np.random.default_rng(42);A=rng.normal(size=(500,3));v=A@q;x,rm,rel,rank,cond=constrained_fit(A,v,0)
assert np.max(abs(x-q))<1e-12 and rank==2
assert len(shell_points(xyz,z,48))>0
print('PASS constrained ESP solve and grid generation')
# Planar and tetrahedral geometry.
xy=np.array([[0,0,0],[1,0,0],[-.5,3**.5/2,0],[-.5,-3**.5/2,0]])
h,angle=pyramid(xy,0,[1,2,3]);assert abs(h)<1e-12 and abs(angle-360)<1e-10
print('PASS planar C1 metric')
class Mol:nelectron=2
s=np.eye(3);co=np.array([[1.],[0.],[0.]]);occ=np.array([2.,0,0]);dm=2*co@co.T
assert occupied(Mol(),dm,co,occ,s)[2]=='saved_MO'
co2=np.array([[0.],[1.],[0.]])
assert occupied(Mol(),dm,co2,occ,s)[2]=='density_natural_orbitals'
print('PASS occupied density consistency and fallback')
a=[dict(segment='01',frame='1',q='1'),dict(segment='01',frame='2',q='2')];b=[dict(segment='01',frame='2',esp='0.1')]
assert join(a,b)[0]['advanced_available']==0 and join(a,b)[1]['esp']=='0.1'
try:join(a,b+b);raise AssertionError('duplicate accepted')
except ValueError:pass
print('PASS frame merge, missing and duplicate records')
with tempfile.TemporaryDirectory() as d:
    p=Path(d);(p/'wavefunctions').mkdir();(p/'COMPLETE').write_text('1\n');(p/'relay_electronic.csv').write_text('population_file\n00000002.npz\n');(p/'wavefunctions'/'00000001.npz').touch();(p/'wavefunctions'/'00000002.npz').touch();subprocess.run([sys.executable,'prune_checkpoints.py',d],check=True);assert sorted(f.name for f in (p/'wavefunctions').iterdir())==['00000002.npz']
print('PASS selected-checkpoint pruning')
print('PySCF/CUDA/AMBER/SLURM integration not run in this environment.')
