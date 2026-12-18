#!/usr/bin/env python3
"""Verify the PeOpgD construction provenance and map frozen atoms conservatively.

No calculations, no coordinate changes, no model loading. All indices are
zero-based. Residue labels are assigned directly only to heavy atoms with
coordinate/element-order evidence. H parent labels are geometric inferences.
"""
import argparse, csv, hashlib, json, sys
sys.dont_write_bytecode=True
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from geometry_utils import read_frames, compare

FILES = (
 "Pesp_a3768_DP21_PeOpgD.pdb","Pesp_a3768_DP21_PeOpgD_AS.pdb",
 "Pesp_a3768_DP21_PeOpgD_AS_prot.pdb","Pesp_a3768_DP21_PeOpgD_AS_prot_H.pdb",
 "Pesp_a3768_DP21_PeOpgD_AS_wat.pdb","Pesp_a3768_DP21_PeOpgD_sugar.pdb",
 "optimized.pdb","new-neutral.pdb","new-neutral.xyz","new-neutral2.xyz",
 "premin-neutral.xyz","min-neutral.xyz")
ELEMENTS=Counter({"C":309,"O":194,"N":26,"S":1,"H":614})
PDB_PREFIX="Pesp_a3768_DP21_PeOpgD"
TOL=0.001 # coordinate match tolerance, not a geometry-equivalence guarantee
def req(v,msg):
    if not v: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def xyz(p):
    lines=p.read_text().splitlines(); n=int(lines[0])
    rows=[l.split() for l in lines[2:] if l.strip()]
    req(len(rows)==n and all(len(r)>=4 for r in rows),f"Malformed XYZ {p}")
    return tuple(r[0] for r in rows),np.array([[float(v) for v in r[1:4]] for r in rows])
def xyz1144(p):
    f=list(read_frames(p));req(len(f)==1,f"Expected one 1144-atom frame {p}")
    return f[0][1],f[0][2]
def pdb(p):
    return [dict(element=l[76:78].strip(), xyz=np.array([float(l[i:i+8]) for i in (30,38,46)]),
       serial=int(l[6:11]), atom=l[12:16].strip(), residue=l[17:20].strip(), chain=l[21].strip(),
       resnum=l[22:26].strip(), icode=l[26].strip())
       for l in p.read_text().splitlines() if l.startswith(("ATOM  ","HETATM"))]
def table(p,rows,fields=None):
    rows=list(rows)
    with p.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=fields or list(rows[0]), delimiter="\t")
        w.writeheader();w.writerows(rows)
def label(z):
    if not z:return ""
    return f"{z['chain']}:{z['residue']}{z['resnum']}:{z['atom']}" if z['residue'] else f"unlabelled:{z['atom']} (PDB serial {z['serial']})"
def key(z):
    return z["chain"],z["resnum"],z["icode"]
def audit(construction,reference_json,out,section=None):
    construction=Path(construction);out=Path(out)
    req(not out.exists(),f"Fresh output required: {out}");out.mkdir(parents=True)
    for f in FILES:req((construction/f).is_file(),f"Missing construction source: {f}")
    refs=json.loads(Path(reference_json).read_text())
    parent=pdb(construction/(PDB_PREFIX+".pdb"));assembly=pdb(construction/(PDB_PREFIX+"_AS.pdb"))
    e0,x0=xyz(construction/"new-neutral.xyz");e,x=xyz(construction/"new-neutral2.xyz");em,xm=xyz(construction/"min-neutral.xyz");ep,xp=xyz(construction/"premin-neutral.xyz")
    req(Counter(e)==ELEMENTS and Counter(e0)==ELEMENTS+Counter(H=2),"Unexpected final/precursor elemental formula")
    req(len(assembly)==1146 and Counter(z["element"] for z in assembly)==Counter(e0),"Assembly composition mismatch")
    req(e==em==ep,"1144-atom sequence differs between construction XYZs")
    hh=[i for i,v in enumerate(e) if v!="H"];ph=[z for z in assembly if z["element"]!="H"]
    req([e[i] for i in hh]==[z["element"] for z in ph],"Heavy element ordering differs")
    dif=np.linalg.norm(x[hh]-np.array([z["xyz"] for z in ph]),axis=1)
    req(max(dif)<5e-6,f"Heavy coordinates differ from labelled PDB: {max(dif)}")
    heavy=dict(zip(hh,ph));mapped={}
    for i,el in enumerate(e):
        z=heavy.get(i); method="heavy_atom_exact_coordinate_and_order";parent_i="";parent_label="";dist=""
        if z is None:
            method="hydrogen_name_unresolved";ds=np.linalg.norm(x[hh]-x[i],axis=1)
            near=np.argsort(ds);j=hh[int(near[0])]
            # Bond parent inference needs both reasonable bond length and separation.
            if ds[near[0]]<=1.35 and ds[near[1]]-ds[near[0]]>=0.15:
                parent_i=j;parent_label=label(heavy[j]);dist=float(ds[near[0]])
        mapped[i]={"index_0based":i,"index_1based":i+1,"element":el,
          "PDB_serial":z["serial"] if z else "","chain":z["chain"] if z else "",
          "residue":z["residue"] if z else "","resnum":z["resnum"] if z else "",
          "atom_name":z["atom"] if z else "","PDB_identity":label(z),
          "identity_evidence":method,"inferred_H_parent_index":parent_i,"inferred_H_parent_PDB_identity":parent_label,
          "H_parent_distance_A":dist,"x_A":x[i,0],"y_A":x[i,1],"z_A":x[i,2]}
    table(out/"atom_map.tsv",mapped.values())
    original={key(z):z["residue"] for z in parent}; groups=defaultdict(list)
    for z in assembly:groups[key(z)+(z["residue"],)].append(z)
    res=[]
    for (chain,num,icode,name),zs in groups.items():
        res.append(dict(chain=chain,resnum=num,icode=icode,residue_in_assembly=name,
          residue_in_parent=original.get((chain,num,icode),""),assembly_atoms=len(zs),assembly_heavy_atoms=sum(z["element"]!="H" for z in zs),
          note=("D392N starting structure; catalytic Asp392 restored protonated" if chain=="A" and num=="392" else
           "unlabelled caps/hydrogens" if not name else "partial terminal sugar" if chain=="C" and num=="3" else "")))
    table(out/"residue_inventory.tsv",res)
    protein=[r for r in res if r["chain"]=="A" and r["residue_in_assembly"]!="HOH"]
    waters=[r for r in res if r["residue_in_assembly"]=="HOH"]
    sugars=[r for r in res if r["chain"]=="C" and r["residue_in_assembly"]=="BGC"]
    req(len(protein)==36 and len(waters)==35 and len(sugars)==26,"Unexpected residue inventory")
    req([(r["resnum"],r["residue_in_parent"],r["residue_in_assembly"]) for r in protein if r["residue_in_parent"]!=r["residue_in_assembly"]]==[("392","ASN","ASH")],"Unexpected protein identity differences")
    selected_waters={z["resnum"] for z in pdb(construction/(PDB_PREFIX+"_AS_wat.pdb"))}
    retained={r["resnum"] for r in waters};req(len(selected_waters)==38 and selected_waters-retained=={"926","994","1066"},"Unexpected water selection")
    fixed=sorted(np.where(np.linalg.norm(xm-x,axis=1)<1e-4)[0].tolist())
    req(fixed==sorted(refs["MC"]["frozen_indices_0based"]) and len(fixed)==41 and all(e[i]=="C" for i in fixed),"MC frozen mask no longer matches unchanged construction positions")
    table(out/"MC_construction_frozen.tsv",[{**mapped[i],"premin_to_min_displacement_A":float(np.linalg.norm(xm[i]-x[i]))} for i in fixed])
    reactive={157:"PC-1 base OD2",216:"acid donor OD2",224:"acid donor proton",531:"glycosidic leaving O2",
              541:"anomeric C1",544:"acceptor sugar O4",766:"nucleophilic O6",969:"relay Ow2",975:"relay Ow1",
              1009:"O4 relay proton",1071:"O6 relay proton",1117:"Ow2 relay proton",1129:"Ow1 relay proton"}
    for i,z in heavy.items():
        if z["chain"]=="A" and z["resnum"]=="389" and z["atom"] in {"OE1","OE2"}:reactive[i]="PC-2 base carboxylate oxygen"
    for i,expected in [(157,"A:ASP304:OD2"),(216,"A:ASH392:OD2"),(531,"C:BGC7:O2"),(541,"C:BGC8:C1"),(544,"C:BGC8:O4"),(766,"C:BGC28:O6"),(969,"A:HOH985:O"),(975,"A:HOH1056:O")]:req(mapped[i]["PDB_identity"]==expected,f"Unexpected reactive identity {i}")
    table(out/"reactive_atom_map.tsv",[{**mapped[i],"chemical_role":role} for i,role in sorted(reactive.items())])
    table(out/"source_files.tsv",[{"file":f,"bytes":(construction/f).stat().st_size,"sha256":sha(construction/f)} for f in FILES])
    summary={"construction_atoms":len(e),"formula":dict(sorted(Counter(e).items())),"labelled_assembly_atoms":len(assembly),
       "heavy_atoms_coordinate_mapped":len(heavy),"max_heavy_position_difference_A":float(max(dif)),
       "protein_fragments":len(protein),"full_BGC_units":25,"partial_BGC3":True,"waters_retained":35,
       "water_selection_oxygen_count":len(selected_waters),"waters_omitted":sorted(selected_waters-retained,key=int),
       "catalytic_residue_restoration":"D392N parent; catalytic Asp392 restored as ASH392",
       "PC1_base":"Asp304 (construction PDB OD2 index 157)","PC2_base":"Glu389 (author-confirmed assignment; construction carboxylate indices in reactive_atom_map.tsv)",
       "MC_unchanged_construction_indices":fixed,"MC_unchanged_construction_atom_count":len(fixed),
       "PC_mask_same_numerical_indices_as_MC":{k:len(set(fixed)&set(v["frozen_indices_0based"])) for k,v in refs.items() if k!="MC"},
       "h_parent_inference":"Nearest unique heavy atom within 1.35 A, margin >=0.15 A; not an original PDB hydrogen identity",
       "limitations":["Exact extraction/capping commands and identity of removed H atoms not recovered",
          "Construction ordering is verified for new-neutral2.xyz/min-neutral.xyz only; actual optimizer input and other structures require coordinate evidence","An exact frozen coordinate match is positional evidence, not proof of the complete atom permutation."]}
    if section:
        section=Path(section)
        actual=[];bounds=[];bound_summary=[];relay=[]
        for role,ref in refs.items():
            src=section/"source/orca-clusters"/ref["source_relative_to_orca_clusters"]
            j=json.loads(src.read_text());idx=j["frozen_indices_0based"]
            req(idx==ref["frozen_indices_0based"],f"{role}: actual HPC summary mask differs from reviewed summary")
            final=section/"geometries"/(role+".xyz");first=section/"replay_inputs"/(role+"_FIRE_frame0.extxyz")
            ef,xf=xyz1144(final)
            for path,kind in [(final,"final"),(first,"first_FIRE")]:
                if not path.is_file():continue
                ey,xy=xyz1144(path)
                for fname,er,xr in [("new-neutral2.xyz",e,x),("min-neutral.xyz",em,xm),("premin-neutral.xyz",ep,xp)]:
                    same=ey==er
                    raw=np.linalg.norm(xy-xr,axis=1) if same else None
                    rms,ma,_=compare(xr,xy) if same else (None,None,None)
                    actual.append({"role":role,"frame":kind,"reference":fname,"same_element_order":same,
                       "direct_RMSD_A":float(np.sqrt(np.mean(raw**2))) if same else "",
                       "fitted_RMSD_A":rms if same else "","max_fitted_displacement_A":ma if same else "",
                       "exact_match":bool(same and rms<=1e-4 and ma<=1e-3),
                       "source":path.relative_to(section).as_posix()})
                # Map by exact spatial correspondence to the construction, never by index alone.
                hit=[]
                for i in idx:
                    dist=np.linalg.norm(x-xy[i],axis=1);cand=np.where((np.array(e)==ey[i])&(dist<=TOL))[0]
                    j0=int(cand[0]) if len(cand)==1 else None
                    if j0 is not None:hit.append(j0)
                    bounds.append({"role":role,"frame":kind,"actual_index_0based":i,"element":ey[i],
                       "construction_index_0based":j0 if j0 is not None else "",
                       "distance_A":float(dist[j0]) if j0 is not None else "",
                       "PDB_identity":mapped[j0]["PDB_identity"] if j0 is not None else "",
                       "inferred_H_parent":mapped[j0]["inferred_H_parent_PDB_identity"] if j0 is not None else "",
                       "evidence":"unique same-element raw coordinate within 0.001 A" if j0 is not None else "unresolved"})
                bound_summary.append({"role":role,"frame":kind,"actual_frozen_count":len(idx),
                    "unique_construction_matches":len(set(hit)),"matched_MC_construction_frozen_count":len(set(hit)&set(fixed)),
                    "same_MC_construction_anchor_set":len(hit)==41 and set(hit)==set(fixed),
                    "unresolved":len(idx)-len(hit),"summary_sha256":sha(src)})
            # Index-based proton distances only when element sequence matches; explicitly not proof of residue identity.
            if ef==e:
                H=[i for i,t in enumerate(ef) if t=="H"]
                for i in sorted(reactive):
                    if i==157 or reactive[i].startswith("PC-2"):
                        dist=np.linalg.norm(xf[H]-xf[i],axis=1);k=int(np.argmin(dist))
                        relay.append({"role":role,"construction_index":i,"construction_PDB_identity":mapped[i]["PDB_identity"],
                          "nearest_H_index_0based":H[k],"distance_A":float(dist[k]),
                          "evidence":"same element sequence; residue mapping assumed by index, inspect atom order"})
        table(out/"construction_to_optimizer.tsv",actual)
        table(out/"actual_frozen_atom_mapping.tsv",bounds)
        table(out/"actual_frozen_boundary_summary.tsv",bound_summary)
        table(out/"PC_base_proton_distances.tsv",relay,["role","construction_index","construction_PDB_identity","nearest_H_index_0based","distance_A","evidence"])
        summary["actual_boundary_comparison"]="See actual_frozen_boundary_summary.tsv; unresolved rows do not imply equivalence"
        summary["actual_exact_construction_frame_matches"]=[{"role":r["role"],"frame":r["frame"],"reference":r["reference"]} for r in actual if r["exact_match"]]
    else:summary["actual_boundary_comparison"]="Not performed: actual HPC section not supplied"
    (out/"construction_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--construction-root",required=True,type=Path)
    p.add_argument("--reference-masks",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--section",type=Path);a=p.parse_args()
    s=audit(a.construction_root,a.reference_masks,a.out,a.section)
    print(json.dumps(s,indent=2))
