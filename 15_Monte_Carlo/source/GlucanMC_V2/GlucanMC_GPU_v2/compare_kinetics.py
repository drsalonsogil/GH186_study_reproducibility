#!/usr/bin/env python3
"""Compare SMC preorganization with activity-derived apparent kinetic barriers."""
import argparse,csv,math,json
from pathlib import Path
from torsion_model import Rgas
import numpy as np

# Values supplied in the user's table; missing data must not be treated as measured.
DATA=[('RpOpgD3','D-G',13,1.27,None,'not confirmed; >=4 in prior structural interpretation'),('XccOpgD','DDG',16,.29,.34,'6 (structural ligand DP22)'),('CsOpgD2','DDG',18,.11,None,'not confirmed; >=4 in prior structural interpretation'),('PeOpgD2','DxE',21,None,None,'4 (user QM/MM model DP25)'),('RlOpgD','DxE',29,.018,None,'not confirmed; >=4 in prior structural interpretation')]

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('run'); ap.add_argument('--y',type=int,default=4); ap.add_argument('--structural',action='store_true',help='Use Xcc y=6 and Pe y=4; other y values remain standardized assumptions'); ap.add_argument('--temperature',type=float,default=None,help='Temperature for apparent kinetic barriers; default MC temperature (not verified assay T)'); a=ap.parse_args()
    root=Path(a.run); meta=json.loads((root/'metadata.json').read_text()); T=a.temperature if a.temperature is not None else meta['temperature']; rt=Rgas*T; rt_mc=Rgas*meta['temperature']; pref=1.380649e-23*T/6.62607015e-34
    if T<=0 or a.y<1: ap.error('T and y must be positive')
    pop={(int(r['X']),int(r['y'])):r for r in csv.DictReader((root/'populations.csv').open())}; ref=(13,a.y); reference=pop.get(ref)
    # Paired, independent-island jackknife for relative MC energies.
    raw={}
    for r in csv.DictReader((root/'replicas.csv').open()): raw.setdefault((int(r['X']),int(r['y'])),[]).append((int(r['replica']),float(r['Z']),float(r['Z_NAC'])))
    def get_loo(pair):
        if pair not in raw: return None
        arr=np.array(sorted(raw[pair])); z=arr[:,1]; s=arr[:,2]; return np.divide(s.sum()-s,z.sum()-z,out=np.full(len(z),np.nan),where=z.sum()-z>0)
    def getp(r): return float(r['P_NAC']) if r else math.nan
    def logrel(p,q,rt): return -rt*math.log(p/q) if p>0 and q>0 else math.nan
    out=[]
    for enzyme,motif,x,activity,kcat,struct in DATA:
        interp=activity is None
        A=math.exp(np.interp(x,[13,16,18,29],np.log([1.27,.29,.11,.018]))) if interp else activity
        k=kcat if kcat is not None else .34*A/.29
        y=6 if a.structural and x==16 else (4 if a.structural and x==21 else a.y)
        r=pop.get((x,y)); p=getp(r); pmc=logrel(p,getp(reference),rt_mc); pk=logrel(A,1.27,rt)
        l1=get_loo((x,y)); l0=get_loo(ref); se=math.nan
        if l1 is not None and l0 is not None and np.all(l1>0) and np.all(l0>0):
            ds=-rt_mc*np.log(l1/l0); se=float(np.sqrt((len(ds)-1)/len(ds)*np.sum((ds-ds.mean())**2)))
        out.append({'enzyme':enzyme,'loop_X':motif,'X':x,'y_model':y,'N_model':x+y,'structural_tail_note':struct,'activity_U_mg':A,'activity_status':'log-linear interpolation, not measured' if interp else 'reported in supplied table','kcat_s-1':k,'kcat_status':'reported in supplied table' if kcat is not None else 'estimated from activity using Xcc factor','T_kinetic_K':T,'T_MC_K':meta['temperature'],'dG_app_kcal_mol':rt*math.log(pref/k),'ddG_activity_vs_Rp':pk,'P_NAC':p,'ddG_MC_vs_Rp':pmc,'SE_ddG_MC':se,'residual_kinetic_minus_MC':pk-pmc if T==meta['temperature'] else math.nan,'MC_quality':r['quality'] if r else 'not sampled','MC_reference_quality':reference['quality'] if reference else 'not sampled'})
    dest=root/('kinetics_structural.csv' if a.structural else f'kinetics_y{a.y}.csv')
    with dest.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=out[0].keys()); w.writeheader(); w.writerows(out)
    print('Wrote',dest,'; only Xcc kcat is reported among cyclizers; Pe activity is interpolated, not a validation point.')
    if T!=meta['temperature']: print('Different kinetic and MC temperatures; residual deliberately omitted.')
if __name__=='__main__': main()
