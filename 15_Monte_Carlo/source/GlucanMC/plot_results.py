#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
ap=argparse.ArgumentParser(); ap.add_argument('directory'); a=ap.parse_args(); d=Path(a.directory)
x=np.genfromtxt(d/'populations.csv',delimiter=',',names=True); dp=x['DP']; p=x['P_NAC']; se=x['NAC_SE_approx']; reliable=(x['NAC_hit_ESS']>=30)&(x['ESS']>=1000)
fig,ax=plt.subplots(2,2,figsize=(11,8),layout='constrained')
for key,label in [('P_contact','Contact'),('P_loose','Loose NAC'),('P_NAC','Strict NAC')]:
    y=x[key]; ax[0,0].plot(dp,np.where(y>0,y,np.nan),'o-',label=label)
ax[0,0].set_yscale('log'); ax[0,0].set_ylabel('Weighted probability'); ax[0,0].legend()
ax[0,1].plot(dp,x['relative_NAC_max1'],'o',mfc='none',label='Exploratory'); ax[0,1].plot(dp[reliable],x['relative_NAC_max1'][reliable],'o',label='ESS screening passed'); ax[0,1].set_ylabel('Relative strict NAC (max = 1)'); ax[0,1].legend()
ax[1,0].plot(dp,x['dG_relative_kcal_mol'],'o',mfc='none'); ax[1,0].plot(dp[reliable],x['dG_relative_kcal_mol'][reliable],'o'); ax[1,0].set_ylabel('Relative -RT ln P (kcal/mol)')
ax[1,1].plot(dp,x['ESS'],'o-',label='All histories'); ax[1,1].plot(dp,x['NAC_hit_ESS'],'s-',label='NAC histories'); ax[1,1].axhline(30,ls=':',color='gray'); ax[1,1].set_yscale('symlog',linthresh=1); ax[1,1].set_ylabel('Importance-sampling ESS'); ax[1,1].legend()
for a in ax.flat: a.set_xlabel('Degree of polymerization'); a.set_xticks(dp[::2]); a.grid(alpha=.2)
fig.savefig(d/'summary.png',dpi=180); plt.close(fig)
h=np.genfromtxt(d/'distance_hist.csv',delimiter=',',names=True); n=len(dp); r=np.unique(h['r_low_A'])+.25; z=h['probability_per_bin'].reshape(n,-1)
fig,ax=plt.subplots(figsize=(9,5),layout='constrained'); im=ax.pcolormesh(np.r_[r-.25,r[-1]+.25],np.r_[dp-.5,dp[-1]+.5],z,shading='flat'); fig.colorbar(im,ax=ax,label='Probability per 0.5 Å bin'); ax.set(xlabel='C1–O6 distance (Å)',ylabel='DP'); fig.savefig(d/'distances.png',dpi=180); plt.close(fig)
