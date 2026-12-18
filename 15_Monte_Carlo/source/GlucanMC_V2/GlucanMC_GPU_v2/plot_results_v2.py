#!/usr/bin/env python3
"""Plot weighted SMC populations, replica uncertainty, and optional kinetics."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torsion_model import Rgas

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('run'); ap.add_argument('--y',type=int,default=4); ap.add_argument('--fixed-n',type=int,default=35); ap.add_argument('--kinetics'); a=ap.parse_args(); root=Path(a.run)
    data=list(csv.DictReader((root/'populations.csv').open())); meta=json.loads((root/'metadata.json').read_text()); rt=Rgas*meta['temperature']
    def vec(rows,k): return np.array([float(r[k]) for r in rows])
    for label,subset in [(f'y{a.y}',[r for r in data if int(r['y'])==a.y]),(f'N{a.fixed_n}',[r for r in data if int(r['N'])==a.fixed_n])]:
        if not subset: continue
        subset.sort(key=lambda r:int(r['X'])); x=vec(subset,'X'); ok=np.array([r['quality']=='screen_pass' for r in subset]); fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
        for col,err,name in [('P_contact','SE_contact','Contact'),('P_loose','SE_loose','Loose NAC'),('P_NAC','SE_NAC','Strict NAC')]:
            p=vec(subset,col); se=vec(subset,err); mask=p>0; line,=ax.plot(x,np.where(mask,p,np.nan),'o-',label=name,ms=4); good=mask&np.isfinite(se)
            ax.errorbar(x[good],p[good],yerr=np.minimum(se[good],p[good]*.99),fmt='none',color=line.get_color(),capsize=2)
            if col=='P_NAC': ax.scatter(x[mask&~ok],p[mask&~ok],facecolors='none',edgecolors='black',s=70,label='Low island support')
        ax.set(xlabel='Cyclic DP (X)',ylabel='Equilibrium probability',yscale='log',title=f'GlucanMC V2: {label}, {meta["temperature"]:g} K'); ax.legend(); ax.grid(alpha=.2); fig.savefig(root/f'populations_{label}.png',dpi=200); plt.close(fig)
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
        for col,name in [('P_contact','Contact'),('P_loose','Loose NAC'),('P_NAC','Strict NAC')]:
            p=vec(subset,col); good=p>0
            if good.any():
                dg=np.full(len(p),np.nan); dg[good]=-rt*np.log(p[good]/np.max(p[good])); ax.plot(x,dg,'o-',ms=4,label=name)
                if col=='P_NAC': ax.scatter(x[good&~ok],dg[good&~ok],facecolors='none',edgecolors='black',s=70,label='Low island support')
        ax.set(xlabel='Cyclic DP (X)',ylabel='Relative bin/event free energy (kcal/mol)',title=f'GlucanMC V2: {label}, each curve referenced to its own maximum'); ax.legend(); ax.grid(alpha=.2); fig.savefig(root/f'free_energy_{label}.png',dpi=200); plt.close(fig)
    xs=sorted({int(r['X']) for r in data}); ys=sorted({int(r['y']) for r in data}); matr=np.full((max(xs)-min(xs)+1,max(ys)-min(ys)+1),np.nan); qual=np.zeros_like(matr,bool)
    for r in data:
        x=int(r['X'])-min(xs); y=int(r['y'])-min(ys); p=float(r['P_NAC']); matr[x,y]=np.log10(p) if p>0 else np.nan; qual[x,y]=r['quality']=='screen_pass'
    fig,ax=plt.subplots(figsize=(8,7),layout='constrained'); im=ax.imshow(matr,origin='lower',aspect='auto',extent=(min(ys)-.5,max(ys)+.5,min(xs)-.5,max(xs)+.5)); fig.colorbar(im,ax=ax,label='log10 P(strict NAC)'); ii,jj=np.where(np.isfinite(matr)&~qual); ax.scatter(jj+min(ys),ii+min(xs),marker='x',s=12,c='black',label='Low island support'); ax.set(xlabel='Leaving fragment DP (y)',ylabel='Cyclic DP (X)',title='Internal cyclization probability'); ax.legend(loc='upper right'); fig.savefig(root/'NAC_matrix.png',dpi=200); plt.close(fig)
    if (root/'joint_hist.csv').exists():
        h={}
        for r in csv.DictReader((root/'joint_hist.csv').open()):
            key=(int(r['X']),int(r['y'])); mat=h.setdefault(key,np.full((80,36),np.nan)); ix=int(r['r_low_A']); iy=int(r['angle_low_deg'])//5
            if ix<80: mat[ix,iy]=float(r['F_relative_kcal_mol'])
        for (x,y),mat in h.items():
            fig,ax=plt.subplots(figsize=(7,5),layout='constrained'); im=ax.imshow(mat,origin='lower',aspect='auto',extent=(0,180,0,80),vmin=0,vmax=8); fig.colorbar(im,ax=ax,label='Relative bin free energy (kcal/mol)'); ax.set(xlabel='Attack angle (deg)',ylabel='C1–O6 distance (Å)',title=f'X={x}, y={y} (N={x+y})'); ax.set_ylim(0, min(80,max(15,3*(x+y)))); fig.savefig(root/f'F_X{x}_y{y}.png',dpi=200); plt.close(fig)
    kp=Path(a.kinetics) if a.kinetics else root/f'kinetics_y{a.y}.csv'
    if kp.exists():
        rows=list(csv.DictReader(kp.open())); x=vec(rows,'X'); kg=vec(rows,'ddG_activity_vs_Rp'); mc=vec(rows,'ddG_MC_vs_Rp'); se=vec(rows,'SE_ddG_MC'); inter=np.array([r['activity_status'].startswith('log-linear') for r in rows]); fig,ax=plt.subplots(figsize=(7,5),layout='constrained'); ax.plot(x[~inter],kg[~inter],'o--',label='Activity-derived (reported A)'); ax.scatter(x[inter],kg[inter],marker='D',facecolors='none',edgecolors='black',label='Pe: interpolated A'); ax.plot(x,mc,'o-',label='MC strict NAC'); good=np.isfinite(mc)&np.isfinite(se); ax.errorbar(x[good],mc[good],yerr=se[good],fmt='none',capsize=3); bad=np.array([r['MC_quality']!='screen_pass' or r['MC_reference_quality']!='screen_pass' for r in rows])&np.isfinite(mc); ax.scatter(x[bad],mc[bad],facecolors='none',edgecolors='black',s=80,label='Low MC support'); ax.set(xlabel='Cyclic DP (X)',ylabel='Relative free energy vs Rp (kcal/mol)',title='Kinetic proxy vs MC (exploratory)'); ax.legend(); ax.grid(alpha=.2); fig.savefig(root/'kinetics_comparison.png',dpi=200); plt.close(fig)
    print('Figures written to',root)
if __name__=='__main__': main()
