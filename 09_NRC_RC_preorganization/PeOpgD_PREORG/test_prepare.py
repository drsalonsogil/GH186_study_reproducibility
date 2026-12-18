"""Local unit tests: no actual HPC topology or PLUMED executable needed."""
from pathlib import Path
import tempfile
import numpy as np
from prepare_preorg import *
# Test ASCII periodic restart with fixed-width coordinates.
with tempfile.TemporaryDirectory() as d:
    p=Path(d)/'r.rst7'; p.write_text('test\n     2\n'+''.join(f'{v:12.7f}' for v in [0,0,0,9,0,0])+'\n'+''.join(f'{v:12.7f}' for v in [10,10,10,90,90,90])+'\n')
    x,B=read_rst(p,2); g=Geo(x,B); assert abs(g.dist(1,2)-1)<1e-10
    p=Path(d)/'t.prmtop';p.write_text('%VERSION TEST\n%FLAG ATOM_NAME\n%FORMAT(20a4)\nC1  O6  \n%FLAG POINTERS\n%FORMAT(10I8)\n       2\n%FLAG MASS\n%FORMAT(5E16.8)\n  0.12000000E+02  0.16000000E+02\n')
    f=sections(p); assert f['ATOM_NAME']==['C1','O6'] and f['POINTERS']==[2] and f['MASS']==[12.,16.]
# Synthetic generator check for alternate whole-water assignments and absence of walls.
class T:
    def hydrogens(self,i):return {ACID[0]:[ACID[1]],O6:[H6],O4:[H4],W1:[9324,9325],W2:[9111,9112],6000:[6001]}[i]
    def label(self,i):return str(i)
class G:
    def dist(self,a,b):return 3.483
old='UNITS LENGTH=A ENERGY=kcal/mol TIME=ps\nd4: DISTANCE ATOMS=7986,8414\nwall_a: UPPER_WALLS ARG=d4 AT=3.7 KAPPA=75\nus: RESTRAINT ARG=d4 AT=3.5 KAPPA=75\n'
txt=generate_plumed(T(),G(),[{'donor':6000,'acceptor':W1}],old)
assert 'hb_6000_9323' in txt and 'hb_6000_9110' in txt
assert 'wall_a:' not in txt and 'us: RESTRAINT' not in txt
assert 'PACE=200 BIASFACTOR=10' in txt and 'ARG=rmsd_rc,q_rc' in txt
assert txt.count('METAD ARG=')==1
print('PASS: ASCII restart, periodic distances, prmtop fixed-width parser, two water assignments, no restraint biases, correct METAD settings')
