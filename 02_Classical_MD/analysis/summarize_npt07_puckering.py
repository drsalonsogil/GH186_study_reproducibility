#!/usr/bin/env python3

import numpy as np

PUCK = "analysis/npt07_all_puckers.dat"
RMSD = "analysis/npt07_ring_rmsd.dat"

BLOCK = 500
RES = list(range(495,523)) + list(range(524,530))


def read_with_header(fn):
    header = None
    with open(fn) as f:
        for line in f:
            if line.startswith("#"):
                header = line[1:].split()
                break

    d = np.loadtxt(fn,comments="#")
    if d.ndim == 1:
        d=d.reshape(1,-1)

    return header,d


def circmean_deg(x):
    x=np.deg2rad(x)
    return np.rad2deg(
        np.arctan2(np.mean(np.sin(x)),np.mean(np.cos(x)))
    ) % 360


def circdiff(a,b):
    return abs((a-b+180)%360-180)


hp,p = read_with_header(PUCK)
hr,r = read_with_header(RMSD)

nb=len(p)//BLOCK

print("="*110)
print("NPT07 — ALL GLUCOSE RING PUCKERING")
print("="*110)
print(f"Frames: {len(p)}")
print(f"Complete 1-ns blocks: {nb}")
print()
print(
    "Res   <phi>   <theta>   <amp>   theta-range   "
    "maxΔtheta  maxΔphi   ring-RMSD   diagnostic"
)
print("-"*110)

for res in RES:

    iphi = hp.index(f"P{res}")
    iamp = hp.index(f"P{res}[Amp]")
    ith  = hp.index(f"P{res}[Theta]")

    irms = hr.index(f"Ring{res}_self")

    phi=p[:,iphi]
    amp=p[:,iamp]
    th=p[:,ith]
    rr=r[:,irms]

    bphi=[]
    btheta=[]
    brms=[]

    for b in range(nb):
        s=slice(b*BLOCK,(b+1)*BLOCK)

        bphi.append(circmean_deg(phi[s]))
        btheta.append(np.mean(th[s]))
        brms.append(np.mean(rr[s]))

    refphi=bphi[0]
    refth=btheta[0]

    maxdth=max(abs(x-refth) for x in btheta)
    maxdphi=max(circdiff(x,refphi) for x in bphi)

    # Very conservative family classification.
    def family(theta):
        if theta < 30:
            return "chair-A"
        if theta > 150:
            return "chair-B"
        return "middle"

    fam0=family(btheta[0])
    families={family(x) for x in btheta}

    if len(families)>1:
        flag="CHECK: family transition"
    elif fam0=="middle" and maxdphi>45:
        flag="CHECK: middle-basin shift"
    elif maxdth>20:
        flag="CHECK: theta shift"
    else:
        flag="stable"

    print(
        f"{res:3d} "
        f"{circmean_deg(phi):7.1f} "
        f"{np.mean(th):8.1f} "
        f"{np.mean(amp):7.2f} "
        f"{np.min(th):5.1f}-{np.max(th):5.1f} "
        f"{maxdth:9.1f} "
        f"{maxdphi:8.1f} "
        f"{np.mean(rr):9.3f}   "
        f"{flag}"
    )


print("\n")
print("="*110)
print("BLOCK-BY-BLOCK PUCKERING")
print("="*110)

for res in RES:

    iphi=hp.index(f"P{res}")
    iamp=hp.index(f"P{res}[Amp]")
    ith=hp.index(f"P{res}[Theta]")
    irms=hr.index(f"Ring{res}_self")

    print(f"\nResidue {res}")

    for b in range(nb):

        s=slice(b*BLOCK,(b+1)*BLOCK)

        phi=circmean_deg(p[s,iphi])
        theta=np.mean(p[s,ith])
        tsd=np.std(p[s,ith])
        amp=np.mean(p[s,iamp])
        rms=np.mean(r[s,irms])

        print(
            f" {b:2d}-{b+1:2d} ns  "
            f"phi={phi:7.1f}  "
            f"theta={theta:7.1f}+/-{tsd:5.1f}  "
            f"amp={amp:6.2f}  "
            f"ringRMSD={rms:6.3f}"
        )
