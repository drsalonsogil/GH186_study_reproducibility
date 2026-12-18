#!/usr/bin/env python3
"""Render plots from archived regenerated data; missing energies stay missing."""
import argparse,csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument("--section",required=True,type=Path)
p.add_argument("--out",required=True,type=Path)
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
def rows(name):
    with (a.section/"results"/name).open() as f:return list(csv.DictReader(f,delimiter="\t"))
path=rows("path_profile.tsv")
x=[int(r["step"]) for r in path];m=[float(r["MLIP_delta_kcal_mol"]) for r in path]
d=[float(r["DFT_delta_kcal_mol"]) if r["DFT_delta_kcal_mol"] else float("nan") for r in path]
fig,ax=plt.subplots(figsize=(8,4.6))
ax.plot(x,m,"o-",ms=3,label="MLIP (selected path)");ax.plot(x,d,"s-",ms=4,label="DFT single points")
ax.scatter([9],[d[8]],zorder=4);ax.annotate("TSclu: step 9",(9,d[8]),xytext=(13,d[8]+0.5),arrowprops={"arrowstyle":"-"})
ax.scatter([10],[m[9]],zorder=4);ax.annotate("MLIP max: step 10",(10,m[9]),xytext=(20,m[9]+0.5),arrowprops={"arrowstyle":"-"})
ax.set(xlabel="Macro-step",ylabel="Relative energy to MC (kcal/mol)");ax.legend();fig.tight_layout()
fig.savefig(a.out/"path_energy.svg");fig.savefig(a.out/"path_energy.png",dpi=250);plt.close(fig)
for fn in ("path_profile.tsv","scan-2_profile.tsv","scan3_profile.tsv"):
    r=rows(fn);x=[int(t["step"]) for t in r];fig,axs=plt.subplots(2,1,sharex=True,figsize=(8,6))
    axs[0].plot(x,[float(t["MLIP_delta_kcal_mol"]) for t in r],label="MLIP")
    axs[0].set_ylabel("Relative energy to MC (kcal/mol)")
    for i in range(1,5):axs[1].plot(x,[float(t[f"d{i}_A"]) for t in r],label=f"d{i}")
    axs[1].set(xlabel="Step",ylabel="Distance (Å)");axs[1].legend(ncol=4)
    fig.tight_layout();fig.savefig(a.out/(fn.replace("_profile.tsv","_descriptors.svg")));plt.close(fig)
