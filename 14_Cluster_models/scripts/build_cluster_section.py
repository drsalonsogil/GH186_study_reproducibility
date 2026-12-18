#!/usr/bin/env python3
"""Stage chapter 14 of GH186 from original HPC files; no calculations or Git writes."""
import argparse, ast, csv, hashlib, json, math, os, re, shutil, sys, platform, importlib.metadata
from pathlib import Path
from collections import Counter
import numpy as np
from geometry_utils import read_frames, compare, cv, get_energy, PAIRS, HARTREE

EV_KCAL = 23.060547830619
N = 1144
MAX_BYTES = 95 * 1024**2
PREFIX = "enzyme_local_mh0_rgd1_3cv_mep"
OPT = "enzyme_local_mh0_rgd1_opt"
M = Path("opt-mace/opt-mh1")
P = Path("opt-mace/path-search")
B = P/PREFIX
OPT_CASES = {
    "MC": (M/"opt-MC", "enzyme_MC_local_mh0_rgd1_opt_optimized.extxyz", Path("MC-orca.xyz")),
    "PC-1": (M/"opt-PC-1", "enzyme_PC1_local_mh0_rgd1_opt_optimized.extxyz", Path("PC-1/PC-1-orca.xyz")),
    "PC-2": (M, OPT+"_optimized.extxyz", Path("PC-2/PC-2-orca.xyz")),
}
EXPECTED = {"MC":(-766290.8178063547,-28507.663026917493),
            "preTSclu":(-766289.7435585773,-28507.630007680564),
            "TSclu":(-766289.7414770756,-28507.629396580451),
            "postTSclu":(-766289.7391733194,-28507.629559500725),
            "PC-1":(-766290.8292377734,-28507.674107315252),
            "PC-2":(-766290.5505164786,-28507.657816368795)}
EXPECTED_DFT = [-28507.632863850566,-28507.632429453311,-28507.631918299419,
 -28507.631618538697,-28507.631144823856,-28507.630689999380,-28507.630270143214,
 -28507.630007680564,-28507.629396580451,-28507.629559500725,-28507.629708349938,
 -28507.630165847193,-28507.630786549824]
SELECTED_CASES={8:"preTSclu",9:"TSclu",10:"postTSclu"}
EXPECTED_CANDIDATES={8:0,9:0,10:6}

def require(condition, message):
    if not condition: raise RuntimeError(message)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def one(path):
    rows=list(read_frames(path))
    require(len(rows)==1 and rows[0][0]==0, f"Expected one 1144-atom frame: {path}")
    _,els,x=rows[0]
    require(Counter(els)==Counter({"C":309,"O":194,"N":26,"S":1,"H":614}), f"Unexpected elemental composition: {path}")
    return els,x

def equal_geom(a,b,description,tol=1e-4):
    ea,x=a; eb,y=b
    require(ea==eb, f"Element sequence differs: {description}")
    rms,mx,cr=compare(x,y)
    require(rms<=tol and mx<=1e-3 and cr<=1e-3,
            f"Geometry mismatch {description}: RMSD={rms:.7g}, max={mx:.7g}")
    return rms,mx,cr

def table(path,rows,fields=None):
    rows=list(rows)
    path.parent.mkdir(parents=True,exist_ok=True)
    if not fields: fields=list(rows[0]) if rows else []
    require(bool(fields),f"No headers for {path}")
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,delimiter="\t",extrasaction="raise")
        w.writeheader();w.writerows(rows)

def csvrows(path):
    with path.open(newline="",encoding="utf-8-sig") as f: return list(csv.DictReader(f))

def read_json(path): return json.loads(path.read_text(encoding="utf-8-sig"))

def input_signature(path):
    """Keep all chemical/numerical settings; ignore comments, spacing and XYZ file name only."""
    lines=path.read_text(errors="replace").splitlines()
    result=[]; geometry=[]
    for line in lines:
        t=line.split("#",1)[0].strip()
        if not t: continue
        m=re.fullmatch(r'\*\s*xyzfile\s+([-+]?\d+)\s+(\d+)\s+(.+)',t,re.I)
        if m:
            geometry.append((int(m[1]),int(m[2]),m[3].strip().strip('"')))
            t=f"* xyzfile {m[1]} {m[2]} GEOMETRY"
        result.append(" ".join(t.lower().split()))
    require(len(geometry)==1,f"Expected one xyzfile block: {path}")
    charge,spin,filename=geometry[0]
    require((charge,spin)==(0,1),f"Unexpected charge/multiplicity: {path}")
    return "\n".join(result), filename

def orca_printed_evidence(path):
    """Extract program version and first complete Angstrom coordinate block, if present."""
    if not path.is_file():return "",None
    version="";blocks=[];active=False;els=[];xyz=[]
    with path.open(errors="replace") as f:
        for i,line in enumerate(f):
            if not version and i<500 and re.search(r"Program Version\s",line,re.I):
                version=line.strip()
            if "CARTESIAN COORDINATES (ANGSTROEM)" in line.upper():
                if len(els)==N:blocks.append((tuple(els),np.array(xyz)))
                active=True;els=[];xyz=[];continue
            if not active:continue
            fields=line.split()
            if not fields or set(line.strip())=={"-"}:
                if len(els)==N:
                    blocks.append((tuple(els),np.array(xyz)));active=False
                elif els:active=False
                continue
            if len(fields)==4 and re.fullmatch(r"[A-Z][a-z]?",fields[0]):
                try: point=[float(v) for v in fields[1:]]
                except ValueError:active=False;continue
                els.append(fields[0]);xyz.append(point)
                if len(els)==N:
                    blocks.append((tuple(els),np.array(xyz)));active=False
            elif els:active=False
    return version,blocks[0] if blocks else None

def mask_flags(path):
    """Read only first EXTXYZ frame and mirror archived script's array precedence."""
    with path.open() as f:
        n=int(f.readline()); comment=f.readline()
        match=re.search(r'\bProperties="?([^"\s]+)',comment)
        if not match: return None,"no_Properties"
        tokens=match[1].split(":"); require(len(tokens)%3==0,f"Malformed Properties: {path}")
        offset=0; cols={}
        for name,kind,width in zip(tokens[::3],tokens[1::3],tokens[2::3]):
            cols[name]=(offset,int(width)); offset+=int(width)
        key="frozen" if "frozen" in cols else "move_flag" if "move_flag" in cols else None
        if key is None: return None,"no_frozen_or_move_flag"
        col,width=cols[key];require(width==1,f"Unexpected mask width: {path}")
        def boolnum(s):
            if s.lower() in ("t","true"): return 1
            if s.lower() in ("f","false"): return 0
            return int(float(s))
        idx=[]
        for i in range(n):
            value=boolnum(f.readline().split()[col])
            if value==(1 if key=="frozen" else 0):idx.append(i)
        return idx,key

def fallback_mask(script):
    tree=ast.parse(script.read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node,ast.AnnAssign) and isinstance(node.target,ast.Name) and node.target.id=="FROZEN_INDICES_0BASED":
            return ast.literal_eval(node.value)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="FROZEN_INDICES_0BASED" for t in node.targets):
            return ast.literal_eval(node.value)
    return None

def rigid_fit(moving,reference,anchors):
    x=moving[anchors];y=reference[anchors]
    p=x-x.mean(0);q=y-y.mean(0)
    require(np.linalg.matrix_rank(p)>=2,"Frozen anchor set is collinear")
    u,_,vt=np.linalg.svd(p.T@q)
    d=np.eye(3);d[-1,-1]=-1 if np.linalg.det(u@vt)<0 else 1
    return (moving-x.mean(0))@u@d@vt+y.mean(0)

def boundary_pair(a,b):
    """Element-resolved spatial correspondence, not a proof of residue identity."""
    ae,ax,ai=a;be,bx,bi=b
    ai=list(ai);bi=list(bi)
    anchors=[i for i in sorted(set(ai)&set(bi)) if ae[i]==be[i]]
    aligned=bx
    fit="raw_coordinates_only"
    if len(anchors)>=3:
        try: aligned=rigid_fit(bx,ax,anchors);fit="common_index_frozen_anchor_fit"
        except RuntimeError: pass
    def distances(y):
        dist=np.linalg.norm(ax[ai,None,:]-y[None,bi,:],axis=2)
        same=np.array([ae[i] for i in ai])[:,None]==np.array([be[i] for i in bi])[None,:]
        return np.where(same,dist,np.inf)
    raw=distances(bx);fitdist=distances(aligned)
    rows=[]
    for k,i in enumerate(ai):
        j=int(np.argmin(fitdist[k]));r=int(np.argmin(raw[k]))
        rows.append({"reference_index_0based":i,"element":ae[i],
            "nearest_target_index_0based":bi[j],"aligned_distance_A":float(fitdist[k,j]),
            "raw_nearest_target_index_0based":bi[r],"raw_distance_A":float(raw[k,r])})
    def same_set(matrix):
        j=np.argmin(matrix,axis=1);d=matrix[np.arange(len(ai)),j]
        return len(ai)==len(bi) and len(set(j.tolist()))==len(ai) and np.all(d<=0.001)
    status=("same_spatial_frozen_set_raw" if same_set(raw) else
            "same_spatial_frozen_set_after_anchor_fit" if fit!="raw_coordinates_only" and same_set(fitdist) else
            "different_or_unresolved_spatial_frozen_set")
    return status,fit,rows

def verify_stage(stage):
    p=stage/"SHA256SUMS"
    require(p.is_file(),"No stage checksums")
    expected=set()
    for line in p.read_text().splitlines():
        digest,rel=line.split("  ",1);f=stage/rel
        require(f.resolve().is_relative_to(stage.resolve()) and f.is_file() and not f.is_symlink(),f"Unsafe/missing: {rel}")
        require(sha(f)==digest,f"Checksum mismatch: {rel}")
        expected.add(rel)
    actual={x.relative_to(stage).as_posix() for x in stage.rglob("*") if x.is_file() and x!=p}
    require(expected==actual,"Stage contains unexpected/missing files")
    require(not (stage/"BUILD_INCOMPLETE").exists(),"Incomplete stage")
    return len(expected)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-root",type=Path,default=Path.home()/"orca-clusters")
    parser.add_argument("--dft-path-root",type=Path,default=Path.home()/"path-search")
    parser.add_argument("--out",type=Path,required=True,help="Fresh staging directory, e.g. /home/santi/GH186_cluster_stage/14_Cluster_models")
    parser.add_argument("--include-model",action="store_true",help="Include one copy per distinct checkpoint, only if redistribution is permitted")
    args=parser.parse_args()
    roots={"orca-clusters":args.cluster_root.resolve(),"path-search":args.dft_path_root.resolve()}
    c=roots["orca-clusters"];d=roots["path-search"];out=args.out.resolve()
    require(c.is_dir() and d.is_dir(),"Missing original source roots")
    require(not out.exists() and all(r!=out and r not in out.parents for r in roots.values()),"Need fresh directory outside source trees")
    out.mkdir(parents=True);(out/"BUILD_INCOMPLETE").write_text("Validation not completed. Do not install.\n")
    copied=[]; warnings=[]; model_rows=[]; excluded=[]; copied_paths=set()
    def warn(msg):
        warnings.append(msg);print("REVIEW:",msg,flush=True)
    def copy(label, rel, required=True):
        rel=Path(rel)
        require(not rel.is_absolute() and ".." not in rel.parts,"Unsafe relative path")
        src=roots[label]/rel
        if not src.is_file():
            if required: raise FileNotFoundError(src)
            return
        require(not src.is_symlink() and src.resolve().is_relative_to(roots[label]),f"Unsafe source: {src}")
        dest=out/"source"/label/rel
        if dest in copied_paths:return
        require(src.stat().st_size<=MAX_BYTES,f"File >95 MiB: {src}")
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest)
        digest=sha(src);require(sha(dest)==digest,f"Copy mismatch: {src}")
        copied_paths.add(dest)
        copied.append({"source_root":label,"source_relative":rel.as_posix(),"staged_relative":dest.relative_to(out).as_posix(),
                       "bytes":src.stat().st_size,"sha256":digest})
    def copies(label,dirrel,patterns):
        for pat in patterns:
            for src in sorted((roots[label]/dirrel).glob(pat)):
                if src.is_file():copy(label,src.relative_to(roots[label]))

    print("Staging original input files and MLIP optimization evidence",flush=True)
    for rel in [M/"optimize_with_local_mh0_rgd1.py",
                M/"scan-2/scan_cv3_local_mh0_rgd1.py",M/"scan3/scan_cv4_local_mh0_rgd1.py",
                P/"mep_3cv_greedy_scan_local_mh0_rgd1.py",P/"enzyme_local_mh0_rgd1_cv3scan_step043.extxyz"]:
        copy("orca-clusters",rel)
    for rel in (Path("opt-mace"),M):
        copies("orca-clusters",rel,["enzyme_mace_input.*xyz","enzyme_atom_flags.csv","frozen_atoms_*based.txt","mace_optimization_notes.md"])
    for name,(opt,filename,dfxyz) in OPT_CASES.items():
        for fn in (filename,OPT+"_summary.json",OPT+"_fire.log",OPT+"_lbfgs.log",OPT+"_fire.traj",OPT+"_lbfgs.traj"):
            copy("orca-clusters",opt/fn)
        copies("orca-clusters",opt,["*optimized.xyz","product-1.*xyz","product-2.*xyz"])
    for folder,prefix,seed in [(M/"scan-2","enzyme_local_mh0_rgd1_cv3scan","enzyme_MC_local_mh0_rgd1_opt_optimized.extxyz"),
                               (M/"scan3","enzyme_local_mh0_rgd1_cv4scan","frame_095.extxyz")]:
        for suffix in ("_energies.csv","_scan.extxyz","_summary.json"):
            copy("orca-clusters",folder/(prefix+suffix))
        copy("orca-clusters",folder/seed)
        copies("orca-clusters",folder,[prefix+"_step*_fire.log",prefix+"_step*_lbfgs.log"])
    for p in (M/"mace-mh-0.model",M/"scan-2/mace-mh-0.model",P/"mace-mh-0.model",M/"scan3/mace-mh-0.model"):
        src=c/p
        require(src.is_file() and not src.is_symlink(),f"Missing checkpoint: {src}")
        digest=sha(src)
        row={"source_root":"orca-clusters","source_relative":p.as_posix(),"bytes":src.stat().st_size,
             "sha256":digest,"included_relative":""}
        if args.include_model:
            target=out/"models"/(digest[:16]+"-mace-mh-0.model")
            if not target.exists():
                require(src.stat().st_size<=MAX_BYTES,"Checkpoint exceeds file limit")
                target.parent.mkdir(exist_ok=True);shutil.copy2(src,target)
            require(sha(target)==digest,"Checkpoint copy mismatch")
            row["included_relative"]=target.relative_to(out).as_posix()
        model_rows.append(row)
    if len({r["sha256"] for r in model_rows})!=1:warn("Model checkpoint hashes differ; replay must use exact per-calculation hash.")
    if not args.include_model:warn("Checkpoint not distributed; obtain exact file by checksum; review license before deposit.")
    table(out/"provenance/model_checkpoints.tsv",model_rows)

    print("Validating 49 complete MLIP macro-steps and 441 candidates",flush=True)
    copy("orca-clusters",B/(PREFIX+"_selected_path.extxyz"))
    duplicate=c/B/(PREFIX+"_all_candidates.extxyz")
    if duplicate.exists():
        excluded.append({"path":duplicate.relative_to(c).as_posix(),"bytes":duplicate.stat().st_size,"sha256":sha(duplicate),
                         "reason":"Redundant aggregate; individual optimized candidate geometries archived"})
    seeds={};path_rows=[];candidate_rows=[];step_dirs={}
    for step in range(1,50):
        dirs=list((c/B).glob(f"step{step:03d}_*"));require(len(dirs)==1,f"Expected unique step {step}")
        sd=dirs[0];rel=sd.relative_to(c);step_dirs[step]=rel
        csvpath=sd/"candidates.csv";selectedp=sd/"selected.extxyz"
        copy("orca-clusters",rel/"candidates.csv");copy("orca-clusters",rel/"selected.extxyz")
        rows=csvrows(csvpath)
        require(len(rows)==9 and {int(r["candidate_index"]) for r in rows}==set(range(9)),f"Incomplete candidate table step {step}")
        require(all(int(r["mep_step"])==step and r["status"].lower()=="ok" and math.isfinite(float(r["energy_eV"])) for r in rows),f"Invalid candidate energy/status step {step}")
        sel=[r for r in rows if int(r["selected"])==1];require(len(sel)==1,f"Nonunique selected row step {step}")
        selected=sel[0];candidate=int(selected["candidate_index"]);e=float(selected["energy_eV"])
        require(e<=min(float(r["energy_eV"]) for r in rows)+1e-7,f"Selected not lowest energy step {step}")
        if step in EXPECTED_CANDIDATES: require(candidate==EXPECTED_CANDIDATES[step],f"Selected candidate differs at {step}")
        sg=one(selectedp);seeds[step]=sg
        for row in rows:
            i=int(row["candidate_index"])
            cd=list(sd.glob(f"cand{i:02d}_*"));require(len(cd)==1,f"Candidate directory not unique: {step}/{i}")
            crel=cd[0].relative_to(c)
            for fn in ("optimized.extxyz","fire.log","lbfgs.log"):
                copy("orca-clusters",crel/fn)
            g=one(cd[0]/"optimized.extxyz");dvals=cv(g[1])
            actual=np.array([float(row[k]) for k in ("actual_d1_A","actual_d2_A","actual_d3_A")])
            require(np.max(np.abs(dvals[[0,1,3]]-actual))<1e-4,f"CV mismatch step {step} candidate {i}")
            if i==candidate:
                equal_geom(sg,g,f"step {step} selected/candidate")
            lbfgs=cd[0]/"lbfgs.log"
            tail=lbfgs.read_text(errors="replace").splitlines()
            fmax=None
            for line in reversed(tail):
                if re.match(r"^\s*LBFGS\s*:",line,re.I):
                    try:fmax=float(line.split()[-1])
                    except ValueError:pass
                    break
            candidate_rows.append({"step":step,"candidate":i,"selected":i==candidate,"energy_eV":float(row["energy_eV"]),
                 "d1_A":dvals[0],"d2_A":dvals[1],"d3_A":dvals[2],"d4_A":dvals[3],
                 "final_logged_fmax_eV_A":fmax,"status":row["status"],"MLIP_source":(crel/"optimized.extxyz").as_posix()})
        d1,d2,d3,d4=cv(sg[1])
        path_rows.append({"step":step,"candidate":candidate,"d1_A":d1,"d2_A":d2,"d3_A":d3,"d4_A":d4,
                          "MLIP_E_eV":e,"MLIP_source":(rel/"selected.extxyz").as_posix()})
    traj=c/B/(PREFIX+"_selected_path.extxyz")
    traj_rows=list(read_frames(traj));require(len(traj_rows)>=49,"Selected aggregate has <49 frames")
    if len(traj_rows)!=49:warn(f"Selected aggregate contains {len(traj_rows)} frames; only first 49 completed tables used.")
    for step,(frame,els,x) in enumerate(traj_rows[:49],1):equal_geom(seeds[step],(els,x),f"selected aggregate frame {frame}")
    require(len(candidate_rows)==441,"Expected 441 complete candidates")
    bad=[r for r in candidate_rows if r["final_logged_fmax_eV_A"] is None or r["final_logged_fmax_eV_A"]>0.0200001]
    if bad:warn(f"{len(bad)} candidate L-BFGS final fmax values unavailable or above target; review candidate table.")
    if list((c/B).glob("step050_*")):
        excluded.append({"path":str(next((c/B).glob("step050_*")).relative_to(c)),"bytes":"","sha256":"","reason":"Incomplete step 50 excluded from selected 49-step profile"})
    table(out/"results/mlip_all_candidates.tsv",candidate_rows)
    mlipmax=max(path_rows,key=lambda r:r["MLIP_E_eV"])
    require((mlipmax["step"],mlipmax["candidate"])==(10,6),"Archived MLIP maximum changed")

    print("Validating matched ORCA inputs, outputs, and exact geometry provenance",flush=True)
    sigrows=[];selected_rows=[];allroles={};summary_masks={};warnings_before=len(warnings)
    def dftcase(label,xyzrel,need_normal=True):
        xyz=roots[label]/xyzrel
        inp=xyz.with_suffix(".inp");outfile=xyz.with_suffix(".out")
        copy(label,xyzrel);copy(label,inp.relative_to(roots[label]),required=need_normal)
        copy(label,outfile.relative_to(roots[label]),required=need_normal)
        # Keep original executable launcher and small job diagnostics if present.
        if (xyz.parent/"orca.sh").exists():copy(label,(xyz.parent/"orca.sh").relative_to(roots[label]))
        for jobfile in sorted(xyz.parent.glob(xyz.stem+".*.err"))+sorted(xyz.parent.glob(xyz.stem+".*.out")):
            if jobfile.stat().st_size<5*1024**2:copy(label,jobfile.relative_to(roots[label]))
        E,normal=get_energy(outfile)
        if need_normal:require(normal and E is not None,f"Missing normal ORCA single-point result: {outfile}")
        if inp.is_file():
            sig,filename=input_signature(inp)
            require(Path(filename).name==xyz.name and not Path(filename).is_absolute() and ".." not in Path(filename).parts,
                    f"Input xyz reference not the staged local geometry: {inp} -> {filename}")
        else:
            require(not (normal and E is not None),f"Completed result without ORCA input: {outfile}")
            sig="";warn(f"Pending ORCA point has no input file: {inp}")
        geom=one(xyz)
        version,printed=orca_printed_evidence(outfile)
        printed_rms=""
        if printed is not None:
            printed_rms=equal_geom(geom,printed,f"ORCA printed Cartesian block {outfile}")[0]
        elif need_normal:
            warn(f"{outfile.name}: no complete Angstrom coordinate block parsed; original input/XYZ/log retained.")
        sigrows.append({"source_root":label,"input":str(inp.relative_to(roots[label])),"signature_sha256":hashlib.sha256(sig.encode()).hexdigest(),"normalized_input":sig.replace("\n"," ; "),"normal_termination":normal,"printed_coords_RMSD_A":printed_rms,"ORCA_version_line":version})
        return geom,E,normal
    copy("orca-clusters",Path("orca_xtb_medbio-good.sh"),required=False)
    copy("path-search",Path("manifest.txt"))
    for name,(opt,filename,xyzrel) in OPT_CASES.items():
        g=one(c/opt/filename);summary=read_json(c/opt/(OPT+"_summary.json"))
        require(summary["n_atoms"]==N and summary["n_frozen"]==41 and summary["head_requested"]=="rgd1_b3lyp" and summary["dtype"]=="float64" and float(summary["charge"])==0 and float(summary["spin"])==1,f"Unexpected optimization metadata {name}")
        e=float(summary["final_energy_eV"]);require(abs(e-EXPECTED[name][0])<1e-6,f"Optimization energy changed {name}")
        mask=summary["frozen_indices_0based"];require(len(mask)==41 and len(set(mask))==41 and all(0<=i<N for i in mask),f"Invalid frozen indices: {name}")
        flags,kind=mask_flags(c/opt/filename)
        if flags is not None and flags!=mask:warn(f"{name} archived geometry mask {kind} differs from optimization summary; preserve both.")
        summary_masks[name]=(g[0],g[1],mask)
        dft,E,normal=dftcase("orca-clusters",xyzrel)
        require(abs(E-EXPECTED[name][1])<1e-7,f"DFT energy differs {name}")
        rms,mx,_=equal_geom(g,dft,name);allroles[name]=(g,e,E,("orca-clusters",xyzrel),opt/filename,rms,mx)
    e_mc=allroles["MC"][1];dft_mc=allroles["MC"][2]
    for step in range(1,24):
        name=f"mep-{step:03d}";xyzrel=Path(name)/(name+".xyz")
        dg,E,normal=dftcase("path-search",xyzrel,need_normal=step<=13)
        rms,mx,_=equal_geom(seeds[step],dg,f"ORCA {name} vs selected step {step}")
        r=path_rows[step-1]
        r.update({"DFT_source":xyzrel.as_posix(),"DFT_E_Eh":E,"DFT_normal":normal,"RMSD_A":rms,"max_displacement_A":mx})
        if step<=13:require(abs(E-EXPECTED_DFT[step-1])<1e-7,f"Original ORCA energy differs {name}")
        if step>13 and normal and E is not None:warn(f"New DFT result available at step {step}; review before updating publication claim.")
        if step in SELECTED_CASES:
            role=SELECTED_CASES[step];require(abs(r["MLIP_E_eV"]-EXPECTED[role][0])<1e-6,f"MLIP energy changed: {role}")
            allroles[role]=(seeds[step],r["MLIP_E_eV"],E,("path-search",xyzrel),step_dirs[step]/"selected.extxyz",rms,mx)
    for r in path_rows:
        r.setdefault("DFT_source","");r.setdefault("DFT_E_Eh",None);r.setdefault("DFT_normal",False);r.setdefault("RMSD_A",None);r.setdefault("max_displacement_A",None)
        r["MLIP_delta_kcal_mol"]=(r["MLIP_E_eV"]-e_mc)*EV_KCAL
        r["DFT_delta_kcal_mol"]=(r["DFT_E_Eh"]-dft_mc)*HARTREE if r["DFT_E_Eh"] is not None and r["DFT_normal"] else None
        r["DFT_status"]="complete" if r["DFT_normal"] and r["DFT_E_Eh"] is not None else "not_complete" if r["step"]<=23 else "not_evaluated"
    table(out/"results/path_profile.tsv",path_rows)
    complete=[r for r in path_rows if r["DFT_status"]=="complete"]
    localmax=[r["step"] for r in complete if r["step"]>1 and r["step"]<49 and all(path_rows[k-1]["DFT_status"]=="complete" for k in (r["step"]-1,r["step"]+1)) and all(r["DFT_E_Eh"]>path_rows[k-1]["DFT_E_Eh"] for k in (r["step"]-1,r["step"]+1))]
    require(9 in localmax,"Step 9 not a local DFT maximum")
    if max(complete,key=lambda r:r["DFT_E_Eh"])["step"]!=9:warn("Highest completed DFT point is no longer step 9; retain selection as historical and review.")
    if len({r["signature_sha256"] for r in sigrows if r["normalized_input"]})>1:warn("ORCA normalized input signatures differ; inspect inputs (resource settings included).")
    table(out/"provenance/orca_input_signatures.tsv",sigrows)
    gdir=out/"geometries";gdir.mkdir()
    for name in ("MC","preTSclu","TSclu","postTSclu","PC-1","PC-2"):
        g,em,ed,source,mlip,rms,mx=allroles[name]
        label,xyzrel=source
        shutil.copyfile(roots[label]/xyzrel,gdir/(name+".xyz"))
        d1,d2,d3,d4=cv(g[1])
        selected_rows.append({"structure":name,"d1_A":d1,"d2_A":d2,"d3_A":d3,"d4_A":d4,
                              "MLIP_E_eV":em,"MLIP_delta_kcal_mol":(em-e_mc)*EV_KCAL,
                              "DFT_E_Eh":ed,"DFT_delta_kcal_mol":(ed-dft_mc)*HARTREE,
                              "MLIP_source":(Path("source/orca-clusters")/mlip).as_posix(),
                              "DFT_source":(Path("source")/label/xyzrel.with_suffix(".out")).as_posix(),
                              "DFT_geometry":(Path("source")/label/xyzrel).as_posix(),"RMSD_A":rms,"max_displacement_A":mx})
    table(out/"results/selected_structures.tsv",selected_rows)

    print("Verifying scan provenance, frozen boundaries, and archived energies",flush=True)
    scan_sources={}
    for folder,prefix,seed_name,expectedn in [(M/"scan-2","enzyme_local_mh0_rgd1_cv3scan","enzyme_MC_local_mh0_rgd1_opt_optimized.extxyz",101),
        (M/"scan3","enzyme_local_mh0_rgd1_cv4scan","frame_095.extxyz",132)]:
        summary=read_json(c/folder/(prefix+"_summary.json"));frames=list(read_frames(c/folder/(prefix+"_scan.extxyz")))
        rows=csvrows(c/folder/(prefix+"_energies.csv"))
        require(len(rows)==len(frames)==expectedn and all(int(row["step"])==i for i,row in enumerate(rows)),f"Scan frame count/step mismatch {folder}")
        derived=[]
        for i,(row,(frame,els,x)) in enumerate(zip(rows,frames)):
            terms=summary["terms"];ds=[float(np.linalg.norm(x[t["pair"][0]]-x[t["pair"][1]])) for t in terms]
            actual=float(sum(t["coefficient"]*v for t,v in zip(terms,ds)))
            require(abs(actual-float(row["actual_cv_A"]))<1e-4,f"Scan CV mismatch {folder}/{i}")
            d1,d2,d3,d4=cv(x)
            derived.append({"step":i,"target_cv_A":row["target_cv_A"],"actual_cv_A":actual,"d1_A":d1,"d2_A":d2,"d3_A":d3,"d4_A":d4,
                            "MLIP_E_eV":float(row["energy_eV"]),"MLIP_delta_kcal_mol":(float(row["energy_eV"])-e_mc)*EV_KCAL})
        table(out/"results"/(folder.name+"_profile.tsv"),derived)
        scan_sources[folder.name]=(one(c/folder/seed_name),frames)
    equal_geom(allroles["MC"][0],scan_sources["scan-2"][0],"MC vs scan-2 input")
    frames=scan_sources["scan-2"][1]
    equal_geom((frames[43][1],frames[43][2]),one(c/P/"enzyme_local_mh0_rgd1_cv3scan_step043.extxyz"),"scan-2 frame 43 vs path-search seed")
    equal_geom((frames[95][1],frames[95][2]),scan_sources["scan3"][0],"scan-2 frame 95 vs scan3 seed")
    step0=compare(allroles["MC"][0][1],frames[0][2]) if allroles["MC"][0][0]==frames[0][1] else None
    scan_ref=csvrows(c/M/"scan-2/enzyme_local_mh0_rgd1_cv3scan_energies.csv")[0]["energy_eV"]
    (out/"provenance/reference_energies.json").write_text(json.dumps({"MLIP_MC_eV":e_mc,"DFT_MC_Eh":dft_mc,"scan2_step0_eV":float(scan_ref),
        "scan2_step0_minus_MC_kcal_mol":(float(scan_ref)-e_mc)*EV_KCAL,"MC_vs_scan2_step0_RMSD_A":step0[0] if step0 else None,
        "EV_to_kcal_mol":EV_KCAL,"Eh_to_kcal_mol":HARTREE},indent=2)+"\n")
    masks=dict(summary_masks);mask_sources={k:"optimization summary" for k in masks}
    for name,inputrel,scriptrel in [("scan2_seed",M/"scan-2/enzyme_MC_local_mh0_rgd1_opt_optimized.extxyz",M/"scan-2/scan_cv3_local_mh0_rgd1.py"),
        ("path_search_seed",P/"enzyme_local_mh0_rgd1_cv3scan_step043.extxyz",P/"mep_3cv_greedy_scan_local_mh0_rgd1.py"),
        ("scan3_seed",M/"scan3/frame_095.extxyz",M/"scan3/scan_cv4_local_mh0_rgd1.py")]:
        g=one(c/inputrel);mask,kind=mask_flags(c/inputrel)
        if mask is None:
            mask=fallback_mask(c/scriptrel);kind="script fallback (explicit runtime override not documented)"
            warn(f"{name}: no frozen/move_flag array; fallback mask needs historical command confirmation.")
        if mask is not None:
            require(len(mask)==41 and len(set(mask))==41 and all(0<=i<N for i in mask),f"Unexpected frozen count: {name}")
            masks[name]=(g[0],g[1],mask);mask_sources[name]=kind
    fd=out/"provenance/frozen_indices";fd.mkdir()
    for name,(_,_,idx) in masks.items():
        (fd/(name+"_0based.txt")).write_text("".join(f"{i}\n" for i in idx))
    bsum=[];bd=[]
    for name in masks:
        if name=="MC":continue
        status,fit,rows=boundary_pair(masks["MC"],masks[name])
        bsum.append({"reference":"MC","other":name,"status":status,"fit":fit,"source":mask_sources[name]})
        for row in rows:bd.append({"reference":"MC","other":name,**row})
        if status.startswith("different"):warn(f"Frozen boundary MC vs {name}: different or unresolved spatial atoms; do not claim identical boundary.")
    table(out/"provenance/frozen_boundary_summary.tsv",bsum);table(out/"provenance/frozen_boundary_matches.tsv",bd)

    print("Extracting archived optimization starting frames (ASE if available)",flush=True)
    replay=out/"replay_inputs";replay.mkdir()
    initial=[]
    try: from ase.io import read as ase_read, write as ase_write
    except ImportError:
        ase_read=None;warn("ASE unavailable: original FIRE/LBFGS trajectories included; starting frames not extracted.")
    for name,(folder,filename,_) in OPT_CASES.items():
        if ase_read is None:continue
        try:
            a=ase_read(str(c/folder/(OPT+"_fire.traj")),index=0);last=ase_read(str(c/folder/(OPT+"_lbfgs.traj")),index=-1)
            g=allroles[name][0]
            rr,mm,_=equal_geom(g,(tuple(last.get_chemical_symbols()),last.positions),f"{name} LBFGS final vs output")
            require(tuple(a.get_chemical_symbols())==g[0],f"{name} first FIRE frame atom sequence changed")
            idx=summary_masks[name][2]
            # Frozen coordinates should remain fixed within that optimization.
            raw=float(np.max(np.linalg.norm(a.positions[idx]-g[1][idx],axis=1)))
            if raw>1e-3:warn(f"{name}: frozen coordinates move {raw:.6g} A between first FIRE frame and final geometry; investigate.")
            dest=replay/(name+"_FIRE_frame0.extxyz")
            # Use explicit summary indices; remove calculator and constraint objects before writing derived input.
            a.calc=None;a.set_constraint();a.arrays["frozen"]=np.zeros(N,dtype=int);a.arrays["frozen"][idx]=1
            if "move_flag" in a.arrays: a.arrays["move_flag"]=1-a.arrays["frozen"]
            a.pbc=False;a.info={"charge":0.0,"spin":1.0}
            ase_write(str(dest),a,format="extxyz")
            match_orig=""
            for candidate in [M/"enzyme_mace_input.extxyz",Path("opt-mace/enzyme_mace_input.extxyz"),M/"opt-PC-1/product-1.extxyz",M/"product-2.extxyz"]:
                if not (c/candidate).is_file():continue
                q=one(c/candidate)
                if q[0]==tuple(a.get_chemical_symbols()):
                    rm,mx,_=compare(q[1],a.positions)
                    if rm<=1e-4 and mx<=1e-3:match_orig+=(str(candidate)+"; ")
            if not match_orig:warn(f"{name}: first archived FIRE frame recovered, but no exact match to named original input among tested files; upstream construction not established.")
            initial.append({"structure":name,"derived_input":dest.relative_to(out).as_posix(),"source_trajectory":(folder/(OPT+"_fire.traj")).as_posix(),"frame_0based":0,
                "final_LBFGS_match_RMSD_A":rr,"frozen_coordinate_max_change_A":raw,"matching_named_original_inputs":match_orig})
        except (RuntimeError,ValueError,OSError) as exc:warn(f"{name}: cannot verify/extract replay input: {exc}")
    table(out/"provenance/optimization_initial_frames.tsv",initial,["structure","derived_input","source_trajectory","frame_0based","final_LBFGS_match_RMSD_A","frozen_coordinate_max_change_A","matching_named_original_inputs"])

    # Original scripts and raw source summaries retained, generated docs distinct from original evidence.
    here=Path(__file__).resolve().parent
    for fn in ("README_SECTION.md","REPLAY.md"):
        shutil.copyfile(here/fn,out/("README.md" if fn=="README_SECTION.md" else fn))
    scripts=out/"scripts";scripts.mkdir()
    for fn in ("build_cluster_section.py","geometry_utils.py","plot_profiles.py","verify_cluster_section.py"):
        shutil.copyfile(here/fn,scripts/fn)
    for fn in ("README_SECTION.md","REPLAY.md"):
        shutil.copyfile(here/fn,scripts/fn)
    table(out/"provenance/source_files.tsv",copied)
    table(out/"provenance/excluded.tsv",excluded,["path","bytes","sha256","reason"])
    pkg={}
    for package in ("numpy","ase","mace-torch","torch","scipy","matplotlib"):
        try:pkg[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:pkg[package]=None
    (out/"provenance/software_versions.json").write_text(json.dumps({"staging_environment_only":{"python":platform.python_version(),"packages":pkg},"historical_ORCA_version_lines":sorted({r["ORCA_version_line"] for r in sigrows if r["ORCA_version_line"]}),"historical_MACE_environment":"not established by current environment; original scripts, exact checkpoint hashes and recorded dtype/head retained"},indent=2)+"\n")
    (out/"provenance/review_notes.txt").write_text("\n".join(warnings)+"\n",encoding="utf-8")
    (out/"provenance/build_summary.json").write_text(json.dumps({"status":"verified_selected_geometries_and_energies_review_required",
        "raw_MLIP_completed_steps":49,"raw_MLIP_candidates":441,"DFT_completed_steps":[r["step"] for r in complete],
        "DFT_local_maxima_discrete":localmax,"selected_DFT_TS_step":9,"selected_MLIP_max_step":10,
        "source_roots":{k:str(v) for k,v in roots.items()},"warnings":len(warnings),"source_file_count":len(copied)},indent=2)+"\n")
    files=[p for p in out.rglob("*") if p.is_file() and p.name!="BUILD_INCOMPLETE"]
    require(all(p.stat().st_size<=MAX_BYTES for p in files),"Oversize staged file")
    (out/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(out).as_posix()}\n" for p in sorted(files)))
    (out/"BUILD_INCOMPLETE").unlink()
    count=verify_stage(out)
    print(f"VERIFIED: {count} staged files; 49 selected MLIP steps; 441 candidates; {len(complete)} completed path DFT points; {len(warnings)} review notes.")
    print("Stage:",out)
    print("No changes to source trees or Git repository. Review provenance/review_notes.txt before install.")
if __name__=="__main__":main()
