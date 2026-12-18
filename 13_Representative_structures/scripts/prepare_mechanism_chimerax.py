#!/usr/bin/env python3
"""Prepare seven aligned ChimeraX views and comparable contact selections.
No input PDB is modified. Uses only Python's standard library.
Run from MTD_WT: python prepare_mechanism_chimerax.py --out mechanism_figures
Open prepare_views.cxc in an EMPTY ChimeraX session, rotate the view,
then open export_views.cxc in the SAME session.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import csv
import math
import shutil

AA = set("ALA ARG ASN ASP ASH CYS CYM CYX GLN GLU GLH GLY HIS HID HIE HIP ILE LEU LYS LYN MET PHE PRO SER THR TRP TYR VAL".split())
SUGARS = {501, 502, 522}
NEIGHBOR = {500, 503, 520, 521}
WATERS = {715, 786}
CAT = {258, 346}

def parse_pdb(path):
    atoms = []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        atom = line[12:16].strip()
        res = line[17:20].strip()
        chain = line[21].strip()
        rid = int(line[22:26])
        if line[26].strip() or line[16].strip():
            raise ValueError(f"{path}: insertion code or alternate location; check selectors")
        el = line[76:78].strip().upper()
        if not el:
            el = atom.lstrip("0123456789")[0].upper()
        xyz = tuple(float(line[i:i+8]) for i in (30,38,46))
        if not all(math.isfinite(x) for x in xyz):
            raise ValueError(f"{path}: nonfinite coordinates")
        atoms.append((rid, chain, res, atom, el, xyz))
    if not atoms:
        raise ValueError(f"No atoms in {path}")
    residue_keys = defaultdict(set)
    for rid, chain, res, atom, el, xyz in atoms:
        residue_keys[rid].add((chain,res))
    if any(len(v) != 1 for v in residue_keys.values()):
        raise ValueError(f"{path}: residue numbers not unique across chains")
    if len({a[:4] for a in atoms}) != len(atoms):
        raise ValueError(f"{path}: repeated atom identity")
    missing = (SUGARS | NEIGHBOR | WATERS | CAT) - residue_keys.keys()
    if missing:
        raise ValueError(f"{path}: missing required residues {missing}")
    for rid in SUGARS | NEIGHBOR:
        if next(iter(residue_keys[rid]))[1] not in {"2GB","0GB","ROH"}:
            raise ValueError(f"{path}: residue {rid} is not a known glucan residue")
    for rid in WATERS:
        if next(iter(residue_keys[rid]))[1] not in {"WAT","HOH","TIP","SOL"}:
            raise ValueError(f"{path}: residue {rid} is not water")
    for rid in CAT:
        if next(iter(residue_keys[rid]))[1] not in {"ASP","ASH"}:
            raise ValueError(f"{path}: residue {rid} is not Asp/ASH")
    return atoms

def contacts(atoms, cutoff):
    target = [a for a in atoms if a[0] in SUGARS | WATERS and a[4] not in {"H","D"}]
    if not target:
        raise ValueError("No heavy target atoms")
    dist = defaultdict(lambda: float("inf"))
    for a in atoms:
        if a[2] not in AA or a[4] in {"H","D"}:
            continue
        x,y,z = a[5]
        for b in target:
            u,v,w = b[5]
            d2 = (x-u)**2 + (y-v)**2 + (z-w)**2
            if d2 < dist[(a[0],a[1],a[2])]:
                dist[(a[0],a[1],a[2])] = d2
    return {k:math.sqrt(d2) for k,d2 in dist.items() if d2 <= cutoff**2}

def spec(mid, ids):
    return f"#{mid}:" + ",".join(str(i) for i in sorted(ids))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--representative-dir", type=Path, default=Path("representative_PDB"))
    p.add_argument("--pc-dir", type=Path, default=Path("representative_PC_FES_minima"))
    p.add_argument("--b", type=Path, help="Override the selected B PDB, relative to root or absolute")
    p.add_argument("--cutoff", type=float, default=4.0)
    p.add_argument("--out", type=Path, default=Path("mechanism_figures"))
    a = p.parse_args()
    if not math.isfinite(a.cutoff) or a.cutoff <= 0:
        p.error("--cutoff must be positive")
    root = a.root.resolve()
    rep, pc = root/a.representative_dir, root/a.pc_dir
    b = root/a.b if a.b else rep/"B_refined_clean.pdb"
    if not a.b and not b.is_file():
        b = rep/"B_clean.pdb"
        print("NOTE: Using original B_clean.pdb. Pass --b if the refined B is elsewhere.")
    states = [
        ("RC",rep/"RC_clean.pdb"), ("A",rep/"A_clean.pdb"),
        ("TS",rep/"TS_clean.pdb"), ("B",b),
        ("PC_chair",pc/"PC_chair_clean.pdb"),
        ("PC_distorted",pc/"PC_distorted_clean.pdb"),
        ("PCprime",rep/"PCprime_clean.pdb")]
    for state,path in states:
        if not path.is_file():
            raise FileNotFoundError(f"{state}: {path}")
    out = root/a.out
    if out.exists():
        raise FileExistsError(f"Choose a new --out; {out} exists")
    data = [(state,path,parse_pdb(path)) for state,path in states]
    # Require identical CA identities and order to allow atom-wise rigid alignment.
    ca = lambda atoms: [x[:4] for x in atoms if x[2] in AA and x[3]=="CA"]
    ref = ca(data[0][2])
    if len(ref) < 3 or any(ca(atoms) != ref for _,_,atoms in data):
        raise ValueError("Protein C-alpha correspondence differs between PDBs")
    state_contacts = {s: contacts(atoms,a.cutoff) for s,_,atoms in data}
    union = sorted(set().union(*(set(d) for d in state_contacts.values())))
    union_ids = {k[0] for k in union} | CAT
    out.mkdir(parents=True)
    (out/"images").mkdir()
    with (out/"contacts.csv").open("w",newline="") as fh:
        writer=csv.writer(fh)
        writer.writerow(["resid","chain","resname"]+[s+"_min_heavy_A" for s,_,_ in data])
        for k in union:
            writer.writerow([*k,*[f"{state_contacts[s][k]:.3f}" if k in state_contacts[s] else "" for s,_,_ in data]])
    with (out/"structure_sources.csv").open("w",newline="") as fh:
        writer=csv.writer(fh)
        writer.writerow(["state","source_PDB","cutoff_A"])
        writer.writerows((s,str(path),a.cutoff) for s,path,_ in data)
    prep = ["# Open only in an empty session. All models use their original atomic coordinates.",
            "# All structures aligned rigidly to RC on matched protein C-alpha atoms."]
    for s,path,_ in data:
        shutil.copyfile(path,out/f"{s}.pdb")
        prep.append(f'open "{s}.pdb"')
    for mid in range(2,8):
        prep.append(f"align (#{mid} & protein & @CA) to (#1 & protein & @CA)")
    prep.extend(["hide atoms","hide cartoons","set bgColor white","lighting full",
                 "graphics silhouettes true width 1 color #40505C",
                 "size stickRadius 0.13 ballScale 0.25"])
    for mid,(s,_,atoms) in enumerate(data,1):
        allp=spec(mid,union_ids)
        actual={k[0] for k in state_contacts[s]} | CAT
        active=spec(mid,actual)
        cat=spec(mid,CAT)
        sugar=spec(mid,SUGARS)
        neighbor=spec(mid,NEIGHBOR)
        water=spec(mid,WATERS)
        prep.extend([f"show {allp} atoms",f"style {allp} stick",
                     f"color {allp} #C1C7CC",
                     f"color {active} #728DA3",f"color ({active} & @O*) #C34640",
                     f"color ({active} & @N*) #496DA1",
                     f"show {neighbor} atoms",f"style {neighbor} stick",
                     f"color {neighbor} #C1AE83",
                     f"show {sugar} atoms",f"style {sugar} ball",
                     f"color {sugar} byelement",f"color ({sugar} & @C*) #D5A34D",
                     f"color ({sugar} & @O*) #C34640",
                     f"style (#{mid}:258,346@CB,CG,OD1,OD2,HD2) ball",f"color ({cat} & @C*) #728DA3",
                     f"show {water} atoms",f"style {water} ball",
                     f"color {water} byelement",f"color ({water} & @O*) #368F9D"])
    prep.append("hide H atoms")
    # Keep only candidate mobile protons plus all four catalytic-water H atoms.
    for mid in range(1,8):
        proton=f"(#{mid}:346@HD2|#{mid}:502@H4O|#{mid}:522@H6O|#{mid}:715,786@H1,H2)"
        prep.extend([f"show {proton} atoms",f"color {proton} white",f"style {proton} ball"])
    # Find one framing encompassing the union of visible sites in all seven models.
    prep += ["view","hide #2-7 models","show #1 models","view name mechanism_view"]
    (out/"prepare_views.cxc").write_text("\n".join(prep)+"\n")
    export=["# First adjust RC orientation in GUI. This script uses the current camera for ALL states.",
            "view name mechanism_view"]
    for mid,(s,_,_) in enumerate(data,1):
        export += ["hide #1-7 models",f"show #{mid} models","view mechanism_view",
                   f'save "images/{mid:02d}_{s}.png" width 2800 height 2200 supersample 3']
    export += ["hide #1-7 models","show #1 models","view mechanism_view",
               'save "mechanism_views.cxs"']
    (out/"export_views.cxc").write_text("\n".join(export)+"\n")
    labels=["# Optional labels: only contacts in the corresponding state, plus catalytic residues."]
    for mid,(s,_,_) in enumerate(data,1):
        ids={k[0] for k in state_contacts[s]} | CAT
        labels.append(f"label {spec(mid,ids)} residues")
    (out/"labels_on.cxc").write_text("\n".join(labels)+"\n")
    for s,path,_ in data:
        c=state_contacts[s]
        print(f"{s:15s} {len(c):3d} contacts  {path.name}")
    print(f"Union: {len(union_ids)} protein residues (including Asp258 and Asp346)")
    print(f"Prepared {out}; open prepare_views.cxc in a new empty ChimeraX session.")

if __name__=="__main__":
    main()
