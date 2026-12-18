#!/usr/bin/env python3
"""Read-only inventory and explicit, reproducible staging of GH186 artifacts.
Python >= 3.8; CPPTRAJ required only for trajectory reduction.
"""
import argparse, csv, hashlib, os, re, shutil, subprocess, sys, tempfile
from collections import Counter, defaultdict
from pathlib import Path

MIB = 1024**2
PROT_PREFIX = "protonation_pipeline_v0.1"
def gh92_path(path):
    return any("gh92" in x.casefold() for x in Path(path).parts)

SECTIONS = [
    "00_Provenance", "01_System_preparation", "02_Classical_MD",
    "03_NRC_preparation", "04_RC_QMMM_equilibration",
    "05_Reaction_path_development", "06_RC_conformational_sampling",
    "07_Reaction_PBMETAD", "08_PC_QMMM_MD", "09_NRC_RC_preorganization",
    "10_Reactive_umbrella_sampling", "11_Electronic_analysis",
    "12_Statistical_analysis", "13_Representative_structures",
    "14_Cluster_models", "15_Monte_Carlo", "16_XccOpgD",
]
WAT = "WAT,HOH,TIP3,TIP3P,TIP4,TIP4P,SPC,SPCE,SOL,OPC"
TRAJ_EXT = {".nc", ".netcdf", ".mdcrd", ".crd", ".trj", ".traj", ".dcd", ".xtc", ".trr", ".lh5"}
ARCHIVE_EXT = {".gz", ".bz2", ".xz", ".zip", ".tar", ".7z", ".tgz"}
KNOWN_INPUT = {".in", ".mdin", ".inp", ".py", ".sh", ".slurm", ".sbatch", ".pbs",
               ".prmtop", ".parm7", ".top", ".frcmod", ".lib", ".off", ".mol2",
               ".tleap", ".leap", ".pml", ".cxc", ".tcl", ".ipynb", ".cpptraj",
               ".yaml", ".yml", ".json", ".toml", ".cfg"}
RESTART = {".rst", ".rst7", ".restrt", ".ncrst", ".inpcrd", ".rstp", ".restart"}
RESULT = {".dat", ".csv", ".tsv", ".xvg", ".txt", ".agr", ".out", ".log",
          ".pdb", ".cif", ".mol", ".png", ".pdf", ".svg", ".jpg", ".jpeg", ".npy", ".npz"}
SECRET = re.compile(r"(^|[._-])(secret|credentials?|token|password|id_rsa|id_ed25519)([._-]|$)", re.I)
COPY_INPUT_LIMIT = 25 * MIB
COPY_DATA_LIMIT = 8 * MIB
PLAN_FIELDS = ["action", "source", "destination", "bytes", "kind", "advice", "note"]
TRAJ_FIELDS = ["action", "trajectory", "topology", "destination_prefix", "protein_residues",
               "sugar_residues", "water_residues", "water_names", "start", "stop",
               "stride", "autoimage", "rationale"]

def die(msg):
    raise SystemExit("ERROR: " + msg)

def write_tsv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def read_tsv(path, fields):
    with open(path, newline="", encoding="utf-8-sig") as f:
        r=csv.DictReader(f, delimiter="\t")
        if not r.fieldnames or any(k not in r.fieldnames for k in fields):
            die(f"Missing columns in {path}; use the generated TSV template.")
        rows = list(r)
        if any(None in row or any(row[k] is None for k in fields) for row in rows):
            die(f"Malformed TSV row: {path}")
        return rows

def is_within(path, root):
    try:
        path.relative_to(root); return True
    except ValueError:
        return False

def relpath(s):
    p=Path(s)
    if not s or p.is_absolute() or any(x in (".", "..") for x in s.split("/")) or any(c in s for c in "\t\r\n"):
        die(f"Unsafe relative path: {s!r}")
    return p

def source_roots(a):
    root=Path(a.root).expanduser().resolve(strict=True)
    prot=Path(a.protonation_root).expanduser().resolve(strict=True) if a.protonation_root else None
    if not root.is_dir() or (prot is not None and not prot.is_dir()):
        die("Source roots must be directories.")
    if prot is not None and (is_within(prot,root) or is_within(root,prot)):
        die("PeOpgD and protonation source roots must be separate trees.")
    if (root/PROT_PREFIX).exists():
        die(f"Reserved virtual source prefix collides with primary tree: {PROT_PREFIX}")
    return root,prot

def locate(root,s,prot=None):
    rel=relpath(s)
    if rel.parts[0]==PROT_PREFIX:
        if prot is None: die("Pass --protonation-root to access protonation source files.")
        if len(rel.parts)<2 or gh92_path(rel): die(f"GH92 is excluded from the protonation pipeline: {s}")
        root=prot
        p=root/Path(*rel.parts[1:])
    else:
        p=root/rel
    real=p.resolve(strict=True)
    if not is_within(real,root) or not real.is_file():
        die(f"Not a regular source file under its HPC root: {s}")
    if rel.parts[0]==PROT_PREFIX and gh92_path(real.relative_to(root)):
        die(f"GH92 target is excluded: {s}")
    return p

def destpath(s):
    p=relpath(s)
    if len(p.parts)<2 or p.parts[0] not in SECTIONS[1:]:
        die(f"Destination must be inside one numbered study section: {s}")
    if any(x.startswith(".") for x in p.parts):
        die(f"Hidden destination not allowed: {s}")
    return p

def classify(rel):
    p=Path(rel)
    parts=p.parts; top=parts[0]; lower=p.name.lower(); ext=p.suffix.lower()
    if top==PROT_PREFIX and gh92_path(p): return "excluded"
    if any(x.startswith(".") or x=="__pycache__" for x in parts) or SECRET.search(lower):
        return "excluded"
    if ext in ARCHIVE_EXT: return "archive"
    if ext in TRAJ_EXT or re.search(r"\.nc(?:\.\d+)?$",lower): return "trajectory_or_coordinate"
    if lower in {"mdinfo","cpptraj.log","leap.log","core"} or lower.startswith(("slurm-","core.")):
        return "routine_log"
    if ext in RESTART or re.search(r"(?:rst7|ncrst|restart|restrt|\.rst)\.\d+$", lower): return "restart_review"
    if ext in KNOWN_INPUT or lower in {"makefile","readme","readme.md","plumed","leapin","tleap.in","leaprc"} or lower.startswith("leaprc."):
        return "input"
    if lower.startswith(("hills","colvar","fes","path","grid","kernels","state")) or ext in RESULT: return "result_review"
    return "other"

def map_location(rel):
    p=Path(rel); parts=p.parts; first=parts[0]
    def mapped(i, tail, tier="known"):
        return (str(Path(SECTIONS[i], *tail)),tier)
    if first==PROT_PREFIX:
        if gh92_path(p): return ("","excluded_scope")
        # Keep the source tree structure, including scripts, configurations and work/.
        # Generic files must be reviewed: they may contain mixed GH92/PeOpgD logic.
        return mapped(1,parts,"known" if any("peopgd" in x.casefold() for x in parts[1:]) else "protonation_shared_review")
    if first in ("tleap","coordinates","topology","loop_model"):
        return mapped(1,parts)
    if first in ("minimization","equilibration"):
        return mapped(2,parts)
    if first=="min04.pdb":
        return mapped(2,("minimization",first))
    if first=="qmmm":
        return mapped(3,parts,"A_or_B_review")
    if first in ("analysis","input","slurm"):
        return mapped(2,parts,"scope_review")
    if first!="newqmmm" or len(parts)<2:
        return ("","unmapped")
    second=parts[1]
    if second in ("copy","pucker_PC"): return ("","excluded_scope")
    if second=="equilibration": return mapped(4,parts[1:])
    if second in ("SMD","SMD2","US"): return mapped(5,parts[1:])
    if second=="pucker": return mapped(6,parts[1:])
    if second!="OPES_1D" or len(parts)<3: return ("","unmapped")
    third=parts[2]
    if third=="MTD_01": return mapped(5,parts[2:])
    if third!="MTD_WT" or len(parts)<4: return ("","unmapped")
    key=parts[3]; tail=parts[3:]
    if key in {f"{i:02}" for i in range(1,11)}:
        return mapped(7,("runs",*tail))
    if key=="PC_QMMM_MD": return mapped(8,tail)
    if key in ("PREORG","PREORG_B20"):
        # Preserve internal paths; verify production*/W1,W2 and required setup.
        return mapped(9,tail)
    if key in ("PREORGANIZATION","PREORGANIZATION_ALT","PREORG_MPI_TEST",
               "PeOpgD_PREORG") or key.startswith("PREORG_FINAL_EXPORT"):
        return mapped(9,tail,"duplicate_or_test_review")
    if key=="US":
        return mapped(10,tail,"reactive_US_review")
    if key in ("PeOpgD_US_v2","US_plan","prepare_US.log"):
        return mapped(10,tail,"reactive_US_review")
    if key in ("PeOpgD_electronic_v3","ELECTRONIC_ANALYSIS_CATALYSIS_V2"):
        return mapped(11,tail,"version_review" if key.endswith("V2") else "known")
    if key in ("PeOpgD_PBMTD_STATISTICS","PeOpgD_PBMETAD_finish") or key.startswith("COLVAR_PBMTD_") or key=="bias_files_01-07.txt":
        return mapped(12,tail,"version_review")
    if key.startswith(("representative_","mechanism_figures","prepare_mechanism","select_representative","select_PC_puckering","update_reactive_bonds")):
        return mapped(13,tail,"version_review")
    if key.endswith(".py"):
        return mapped(12,("scripts",*tail),"scope_review")
    return ("","unmapped")

def advice(kind, tier, size, link):
    if kind in {"excluded","archive","routine_log"} or tier=="excluded_scope":
        return "skip"
    if not tier=="known" or link:
        return "review"
    if kind in {"trajectory_or_coordinate","restart_review","other"}:
        return "review"
    if kind=="input" and size <= COPY_INPUT_LIMIT:
        return "input_candidate"
    if kind=="result_review" and size<=COPY_DATA_LIMIT:
        return "result_candidate"
    return "review"

def source_entries(root,prot):
    inputs=[(root,"")]
    if prot is not None: inputs.append((prot,PROT_PREFIX))
    for base,prefix in inputs:
        for dirpath,dirs,files in os.walk(base,followlinks=False):
            dirs.sort(); files.sort()
            for d in dirs[:]:
                if prefix and gh92_path(d):
                    dirs.remove(d); continue
                if (Path(dirpath)/d).is_symlink():
                    dirs.remove(d); files.append(d)
            for name in sorted(files):
                f=Path(dirpath)/name
                local=f.relative_to(base)
                if prefix and gh92_path(local): continue
                if prefix and f.is_symlink():
                    try:
                        resolved=f.resolve(strict=True)
                        if gh92_path(resolved): continue
                    except OSError: pass
                rel=(Path(prefix)/local).as_posix()
                yield base,f,rel

def audit(a):
    root,prot=source_roots(a)
    out=Path(a.out).expanduser().resolve()
    if any(is_within(out,base) or is_within(base,out) for base in (root,prot) if base is not None):
        die("Audit output must be separate from both source trees.")
    out.mkdir(parents=True,exist_ok=False)
    totals=defaultdict(lambda:[0,0]); kinds=defaultdict(lambda:[0,0]); advs=Counter()
    n=0
    with open(out/"inventory.tsv","w",newline="",encoding="utf-8") as fi, open(out/"files.tsv","w",newline="",encoding="utf-8") as fp:
        iw=csv.DictWriter(fi,fieldnames=["path","bytes","kind","link","mtime_ns","destination","scope","advice"],delimiter="\t",lineterminator="\n")
        pw=csv.DictWriter(fp,fieldnames=PLAN_FIELDS,delimiter="\t",lineterminator="\n")
        iw.writeheader(); pw.writeheader()
        for base,f,rel in source_entries(root,prot):
            try:
                st=f.lstat(); size=st.st_size
            except OSError as e:
                print(f"Cannot stat {rel}: {e}",file=sys.stderr); continue
            link=f.is_symlink()
            if link:
                try:
                    actual=f.resolve(strict=True)
                    if actual.is_file() and is_within(actual,base):
                        size=actual.stat().st_size
                    else: size=0
                except OSError: size=0
            elif not f.is_file(): continue
            kind=classify(rel)
            dest,tier=map_location(rel)
            hint=advice(kind,tier,size,link)
            n+=1; advs[hint]+=1
            kinds[kind][0]+=1; kinds[kind][1]+=size
            for depth in range(1,min(len(Path(rel).parts)-1,a.depth)+1):
                prefix="/".join(Path(rel).parts[:depth])
                totals[prefix][0]+=1; totals[prefix][1]+=size
            iw.writerow(dict(path=rel,bytes=size,kind=kind,link=int(link),mtime_ns=st.st_mtime_ns,destination=dest,scope=tier,advice=hint))
            if hint!="skip":
                pw.writerow(dict(action="skip",source=rel,destination=dest,bytes=size,kind=kind,advice=hint,note=tier))
    write_tsv(out/"directories.tsv",["directory","files","bytes","MiB"],
              (dict(directory=k,files=v[0],bytes=v[1],MiB=f"{v[1]/MIB:.2f}") for k,v in sorted(totals.items())))
    write_tsv(out/"trajectories.tsv",TRAJ_FIELDS,[])
    with open(out/"summary.txt","w",encoding="utf-8") as f:
        f.write(f"Files/symlinks: {n}\nMetadata only; files not read or copied. Directory symlinks not traversed.\n\n")
        for k,v in sorted(kinds.items()): f.write(f"{k:30s} {v[0]:9d} {v[1]/MIB:12.2f} MiB\n")
        f.write("\nSuggestions (all actions initially skip):\n")
        for k,v in sorted(advs.items()): f.write(f"{k:25s} {v:9d}\n")
        f.write("\nqmmm: all A/B paths require manual classification. US: verify 20-window final folder.\n")
        if prot is not None:
            f.write("Protonation pipeline included under virtual source prefix protonation_pipeline_v0.1/. GH92-named paths excluded; review generic/mixed files.\n")
    print(f"Audit complete: {out} ({n} entries)")

def approved(root,plan,limit,prot=None):
    selected=[]; dests=set(); total=0
    for r in read_tsv(plan,PLAN_FIELDS):
        act=r["action"].strip().lower()
        if act=="skip": continue
        if act not in ("copy","copy-restart","copy-coordinate"): die(f"Unrecognized action {act!r} in {plan}")
        src=locate(root,r["source"],prot)
        dest=destpath(r["destination"])
        if str(dest) in dests: die(f"Duplicate destination {dest}")
        dests.add(str(dest))
        kind=classify(r["source"])
        size=src.stat().st_size
        if r["bytes"] and int(r["bytes"])!=size: die(f"Source size changed since audit: {src}. Re-audit.")
        if size>limit: die(f"{size/MIB:.1f} MiB exceeds limit: {src}")
        if kind in ("archive","excluded"): die(f"Excluded format or sensitive filename: {src}")
        if kind=="trajectory_or_coordinate":
            if act=="copy-coordinate":
                # Some ASCII AMBER restart coordinates use .crd. Validate a nonempty
                # header with the atom count and at least one full coordinate set.
                if src.suffix.lower()!=".crd": die("copy-coordinate is only allowed for audited ASCII .crd restart/coordinate files")
                try:
                    with src.open(encoding="ascii") as f:
                        f.readline()
                        n=int(f.readline().split()[0])
                        lines=f.readlines()
                    # Amber formatted restart coordinates are normally six F12.7 numbers per line.
                    values=[]
                    for line in lines:
                        line=line.rstrip("\r\n")
                        values.extend(float(line[i:i+12]) for i in range(0,len(line),12) if line[i:i+12].strip())
                    if n<1 or len(values) not in (3*n,3*n+3,3*n+6,6*n,6*n+3,6*n+6):
                        raise ValueError("unexpected restart coordinate count")
                except (ValueError, IndexError, UnicodeError) as e:
                    die(f"Cannot validate ASCII restart coordinate {src}: {e}")
            elif act=="copy-restart":
                if not shutil.which("ncdump"): die("ncdump required to validate a NetCDF restart")
                hdr=subprocess.run(["ncdump","-h",str(src)],capture_output=True,text=True,check=True).stdout
                if not re.search(r':Conventions\s*=\s*"AMBERRESTART"',hdr,re.I):
                    die(f"Not a verified AMBER NetCDF restart: {src}")
            else:
                die(f"Potential raw trajectory: use trajectories.tsv, copy-coordinate for ASCII .crd restart or copy-restart for AMBERRESTART: {src}")
        elif act in ("copy-restart","copy-coordinate"):
            die(f"Use copy for ordinary restart files: {src}")
        selected.append((src,dest,r,size)); total+=size
    return selected,total

def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def topology_info(path):
    # Amber fixed-width text topology (%FLAG + %FORMAT). Read only required arrays.
    flags={}; flag=None; fmt=None
    wanted={"POINTERS","RESIDUE_LABEL","RESIDUE_POINTER","ATOM_NAME"}
    with open(path,encoding="ascii") as f:
        for line in f:
            if line.startswith("%FLAG"):
                flag=line.split()[1]; fmt=None
                if flag in wanted: flags[flag]=[]
            elif line.startswith("%FORMAT") and flag in wanted:
                m=re.search(r"\(\s*\d+\s*([aAiI])\s*(\d+)\s*\)",line)
                if not m: die(f"Unsupported prmtop format in {path}: {line}")
                fmt=(m.group(1).lower(),int(m.group(2)))
            elif flag in wanted and fmt and not line.startswith("%"):
                s=line.rstrip("\r\n"); t,w=fmt
                for i in range(0,len(s),w):
                    x=s[i:i+w].strip()
                    if x: flags[flag].append(int(x) if t=="i" else x)
    if not wanted <= flags.keys(): die(f"Missing Amber prmtop arrays: {path}")
    natom=flags["POINTERS"][0]; labels=flags["RESIDUE_LABEL"]
    pointers=flags["RESIDUE_POINTER"]; names=flags["ATOM_NAME"]
    if len(labels)!=len(pointers) or len(names)!=natom or pointers[0]!=1 or any(b<=a for a,b in zip(pointers,pointers[1:])):
        die(f"Inconsistent topology arrays: {path}")
    ends=pointers[1:]+[natom+1]
    residues=[(i+1,lab,lo,hi-1) for i,(lab,lo,hi) in enumerate(zip(labels,pointers,ends))]
    return natom,residues,names

def ranges(s):
    if not s or not re.fullmatch(r"[0-9,-]+",s): die(f"Use Amber residue numbers/ranges, e.g. 1-350,355: {s!r}")
    out=[]
    for token in s.split(","):
        a,*b=token.split("-")
        if len(b)>1: die(f"Invalid residue range {token}")
        lo=int(a); hi=int(b[0]) if b else lo
        if lo<1 or hi<lo: die(f"Invalid range {token}")
        out.extend(range(lo,hi+1))
    if len(set(out))!=len(out): die(f"Duplicate residue indices: {s}")
    return set(out)

def residue_map(a):
    _, residues, _=topology_info(Path(a.topology))
    w=csv.writer(sys.stdout,delimiter="\t",lineterminator="\n")
    w.writerow(["amber_residue","resname","first_atom","last_atom"])
    w.writerows(residues)

def trajectory_rows(root,path,prot=None):
    if not path: return []
    out=[]; seen=set()
    for r in read_tsv(path,TRAJ_FIELDS):
        act=r["action"].strip().lower()
        if act=="skip": continue
        if act!="strip": die(f"Unrecognized trajectory action: {act}")
        tr=locate(root,r["trajectory"],prot); top=locate(root,r["topology"],prot)
        prefix=destpath(r["destination_prefix"])
        if prefix in seen: die(f"Duplicate trajectory prefix {prefix}")
        seen.add(prefix)
        protein=ranges(r["protein_residues"]); sugar=ranges(r["sugar_residues"]); water=ranges(r["water_residues"])
        if len(water)!=2 or (protein&sugar or protein&water or sugar&water):
            die(f"Require exactly two distinct water residues and disjoint selections: {tr}")
        _,res,names=topology_info(top)
        keep=protein|sugar|water
        if max(keep)>len(res): die(f"Residue outside topology: {tr}")
        waternames=set((r["water_names"] or WAT).upper().split(","))
        if any(res[i-1][1].upper() not in waternames for i in water):
            die(f"Water residue labels do not match approved water_names: {tr}")
        if any(res[i-1][1].upper() in waternames for i in protein|sugar):
            die(f"Water also included in protein/sugar selection: {tr}")
        start=int(r["start"] or 1); stride=int(r["stride"] or 1)
        stop=r["stop"] or "last"
        if start<1 or stride<1 or (stop!="last" and int(stop)<start):
            die(f"Invalid frame selection: {tr}")
        if r["autoimage"].lower() not in ("yes","no") or not r["rationale"].strip():
            die(f"Specify yes/no autoimage and rationale: {tr}")
        selected=[x for x in res if x[0] in keep]
        atoms=[i for _,_,lo,hi in selected for i in range(lo,hi+1)]
        out.append((tr,top,prefix,r,selected,atoms,names,start,stop,stride))
    return out

def run_cpptraj(exe, script, cwd, log):
    inp=cwd/"cpptraj.in"
    inp.write_text(script,encoding="utf-8")
    with open(log,"w",encoding="utf-8") as f:
        result=subprocess.run([exe,"-i",str(inp)],cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
    if result.returncode!=0: die(f"CPPTRAJ failed; inspect {log}")
    txt=log.read_text(encoding="utf-8",errors="replace")
    if re.search(r"^\s*Error:",txt,re.M|re.I): die(f"CPPTRAJ reported an error; inspect {log}")

def strip_one(root,out,row,exe,limit):
    tr,top,prefix,r,res,atoms,names,start,stop,stride=row
    base=out/prefix
    base.parent.mkdir(parents=True,exist_ok=True)
    chunks=[]
    for i,_,_,_ in res:
        if chunks and i==chunks[-1][-1]+1: chunks[-1].append(i)
        else: chunks.append([i])
    mask=":"+",".join(str(c[0]) if len(c)==1 else f"{c[0]}-{c[-1]}" for c in chunks)
    # Using validated local aliases avoids CPPTRAJ whitespace/path parsing issues.
    with tempfile.TemporaryDirectory(prefix="gh186_cpptraj_") as d:
        work=Path(d)
        # Keep extension on trajectory alias for auto-detection.
        trname="source"+tr.suffix
        (work/trname).symlink_to(tr.resolve()); (work/"source.parm7").symlink_to(top.resolve())
        script=f"parm source.parm7\ntrajin {trname} {start} {stop} {stride}\n"
        if r["autoimage"].lower()=="yes": script+="autoimage\n"
        # Keep periodic cell metadata; preserve coordinates unless autoimage is explicitly requested.
        script+=f"strip !({mask}) parmout reduced.parm7\ntrajout reduced.nc netcdf novelocity noforce\nrun\n"
        log=Path(str(base)+".cpptraj.log")
        run_cpptraj(exe,script,work,log)
        for file in ("reduced.parm7","reduced.nc"):
            p=work/file
            if not p.is_file() or p.stat().st_size==0: die(f"CPPTRAJ did not produce {file}: {tr}")
            if p.stat().st_size>limit: die(f"{file} exceeds limit for {tr}; use larger stride or explicit external archive.")
        n2,res2,names2=topology_info(work/"reduced.parm7")
        if n2!=len(atoms) or [x[1] for x in res2]!=[x[1] for x in res] or names2!=[names[i-1] for i in atoms]:
            die(f"Reduced topology does not match expected residue/atom ordering: {tr}")
        # Independently load output and check that CPPTRAJ recognizes at least one frame.
        result=subprocess.run([exe,"-p","reduced.parm7","-y","reduced.nc","-tl"],cwd=work,capture_output=True,text=True)
        mt=re.search(r"Frames:\s*(\d+)",result.stdout+"\n"+result.stderr)
        if result.returncode or not mt or int(mt.group(1))<1: die(f"Cannot validate reduced trajectory frames: {tr}")
        frames=int(mt.group(1))
        shutil.copy2(work/"reduced.parm7",str(base)+".parm7")
        shutil.copy2(work/"reduced.nc",str(base)+".nc")
        Path(str(base)+".cpptraj.in").write_text(script,encoding="utf-8")
    with open(str(base)+".residue_map.tsv","w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,delimiter="\t",lineterminator="\n")
        w.writerow(["original_residue","reduced_residue","resname","first_original_atom","last_original_atom","first_reduced_atom","last_reduced_atom"])
        lo=1
        for j,(i,lab,a,b) in enumerate(res,1):
            hi=lo+b-a; w.writerow([i,j,lab,a,b,lo,hi]); lo=hi+1
    write_tsv(Path(str(base)+".atom_map.tsv"),["original_atom","reduced_atom","atom_name"],
              (dict(original_atom=i,reduced_atom=j,atom_name=names[i-1]) for j,i in enumerate(atoms,1)))
    return {**r,"frames_written":frames,"atoms_written":len(atoms),"keep_mask":mask,
            "source_topology_sha256":hash_file(top),"source_trajectory_bytes":tr.stat().st_size}

def preflight(a):
    root,prot=source_roots(a)
    max_size=a.max_file_mib*MIB
    sel,total=approved(root,a.plan,max_size,prot)
    tr=trajectory_rows(root,a.trajectories,prot)
    if not sel and not tr: die("No files or trajectories approved. Edit the TSV manifests first.")
    dests=set(d for _,d,_,_ in sel)
    for _,_,prefix,*_ in tr:
        for ext in (".nc",".parm7",".cpptraj.in",".cpptraj.log",".residue_map.tsv",".atom_map.tsv"):
            dst=Path(str(prefix)+ext)
            if dst in dests: die(f"Conflicting destination: {dst}")
            dests.add(dst)
    print(f"Approved copies: {len(sel)} ({total/MIB:.2f} MiB); reduced trajectories: {len(tr)}")
    if total>a.max_total_mib*MIB: die("Copy plan exceeds overall size budget. Select fewer files or arrange external deposit.")
    groups=Counter()
    for _,d,_,size in sel: groups[d.parts[0]]+=size
    for k,v in sorted(groups.items()): print(f"{k:38s} {v/MIB:10.2f} MiB")
    for _,_,prefix,r,_,atoms,_,start,stop,stride in tr:
        print(f"STRIP {r['trajectory']} -> {prefix}.nc: {len(atoms)} atoms, frames {start}:{stop}:{stride}")
    return root,prot,sel,tr,max_size

def plan(a):
    preflight(a)

def build(a):
    root,prot,sel,tr,max_size=preflight(a)
    out=Path(a.out).expanduser().resolve()
    if any(is_within(out,base) or is_within(base,out) for base in (root,prot) if base is not None):
        die("Staging directory must be separate from both source trees.")
    if out.exists(): die("Output already exists. Use a fresh directory; never overwrite a reviewed repository.")
    if tr and not shutil.which(a.cpptraj): die("CPPTRAJ not found. Load AMBER/AmberTools or set --cpptraj.")
    if not a.confirm: die("Run preview first, then build --confirm to create the staging repository.")
    out.mkdir(parents=True)
    for s in SECTIONS: (out/s).mkdir()
    descriptions=[
        "Provenance manifests, checksums and software versions.",
        "Topology, parameterization, coordinates, loop modeling and the PeOpgD protonation pipeline informed by cluster models.",
        "Classical minimization, equilibration and MD relevant to the study.",
        "System A only: preparation and QM/MM equilibration of the NRC.",
        "Initial QM/MM equilibration with R363 in the QM region.",
        "Method development: SMD/SMD2/US and initial path-based MTD_01.",
        "RC conformational sampling by well-tempered metadynamics.",
        "Reaction PBMetaD runs 01–10, preserving run history.",
        "QM/MM MD of the product complex.",
        "NRC–RC preorganization: PREORG and PREORG_B20; preserve walkers.",
        "Final reactive umbrella sampling; verify all 20 windows.",
        "Electronic structure and charge analysis.",
        "Statistical analyses, free-energy profiles and convergence.",
        "Paper representative structures and visualization inputs.",
        "Pending: cluster models.", "Pending: Monte Carlo study.", "Pending: XccOpgD."
    ]
    for s,desc in zip(SECTIONS,descriptions):
        (out/s/"README.md").write_text(f"# {s[3:].replace('_',' ')}\n\n{desc}\n\nDocument the selected files, inputs and execution order here before public release.\n",encoding="utf-8")
    # Provenance records selected files only, not the full HPC inventory.
    copies=[]
    try:
        for src,d,r,size in sel:
            target=out/d
            if target.exists(): die(f"Destination already exists: {d}")
            target.parent.mkdir(parents=True,exist_ok=True)
            before=src.stat()
            shutil.copy2(src,target)
            after=src.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                die(f"Source changed while copying: {src}")
            digest=hash_file(target)
            copies.append(dict(source=r["source"],destination=d.as_posix(),bytes=size,sha256=digest,kind=classify(r["source"]),note=r["note"]))
        trans=[strip_one(root,out,row,a.cpptraj,max_size) for row in tr]
        write_tsv(out/SECTIONS[0]/"selected_files.tsv",["source","destination","bytes","sha256","kind","note"],copies)
        write_tsv(out/SECTIONS[0]/"trajectory_provenance.tsv",TRAJ_FIELDS+["frames_written","atoms_written","keep_mask","source_topology_sha256","source_trajectory_bytes"],trans)
        (out/"scripts").mkdir()
        shutil.copy2(Path(__file__).resolve(),out/"scripts/gh186.py")
        (out/SECTIONS[0]/"software_versions.txt").write_text(
            "Record AMBER/AmberTools, CPPTRAJ, PLUMED (including patches), QM method/backend, Python and analysis packages, HPC/Slurm, compiler/MPI.\n",encoding="utf-8")
        (out/".gitignore").write_text("__pycache__/\n*.pyc\n.ipynb_checkpoints/\n.DS_Store\n.tmp/\n.env\n",encoding="utf-8")
        (out/"README.md").write_text(
            "# GH186 study reproducibility\n\nComputational study of PeOpgD.\n\n"
            "This repository contains selected simulation inputs, intermediate and final scientific results, and reduced trajectories. "
            "Reduced trajectories are for visualization/analysis only and are not restartable full solvent simulations. "
            "Atom and residue numbering changes after stripping; use the provided maps. "
            "Original full-system inputs and required restarts must be retained for exact reproduction.\n\n"
            "Initial calculations including R363 in the QM region are method development, not the final reaction protocol. "
            "Systems A (NRC) and reactive RC/PC calculations are kept separate.\n\n"
            "## Contents\n\n"+ "\n".join(f"- [{s}]({s}/): {desc}" for s,desc in zip(SECTIONS,descriptions))+
            "\n\n## Reproduction\n\nTODO: supply versions, commands, dependencies, exact CV definitions, file links, citation, license, and external data DOI before public release.\n",
            encoding="utf-8")
        # No absolute source paths are added by this script; copied files/logs still need review.
        paths=[p for p in out.rglob("*") if p.is_file()]
        size_total=sum(p.stat().st_size for p in paths)
        if size_total>a.max_total_mib*MIB: die(f"Staging total {size_total/MIB:.1f} MiB exceeds budget")
        with open(out/SECTIONS[0]/"SHA256SUMS","w",encoding="utf-8") as f:
            for p in sorted(paths):
                f.write(f"{hash_file(p)}  {p.relative_to(out).as_posix()}\n")
        print(f"Staging complete: {out} ({size_total/MIB:.2f} MiB). NOT published.")
    except BaseException:
        print(f"Build incomplete. Inspect staging at {out}; do not git add/publish. Original files untouched.",file=sys.stderr)
        (out/"BUILD_INCOMPLETE").touch()
        raise

def add_common(p):
    p.add_argument("--root",required=True)
    p.add_argument("--protonation-root",help="Optional separate PeOpgD protonation_pipeline_v0.1 source tree (GH92 paths excluded).")
    p.add_argument("--plan",required=True)
    p.add_argument("--trajectories")
    p.add_argument("--max-file-mib",type=int,default=95)
    p.add_argument("--max-total-mib",type=int,default=900)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sp=parser.add_subparsers(dest="command",required=True)
    p=sp.add_parser("audit"); p.add_argument("--root",required=True); p.add_argument("--protonation-root",help="Optional protonation_pipeline_v0.1 source tree (GH92 paths excluded)."); p.add_argument("--out",required=True); p.add_argument("--depth",type=int,default=5); p.set_defaults(func=audit)
    p=sp.add_parser("residues"); p.add_argument("topology"); p.set_defaults(func=residue_map)
    p=sp.add_parser("preview"); add_common(p); p.set_defaults(func=plan)
    p=sp.add_parser("build"); add_common(p); p.add_argument("--out",required=True); p.add_argument("--cpptraj",default="cpptraj"); p.add_argument("--confirm",action="store_true"); p.set_defaults(func=build)
    a=parser.parse_args()
    if getattr(a,"max_file_mib",1)<1 or getattr(a,"max_total_mib",1)<1:
        die("Positive size limits required")
    a.func(a)

if __name__=="__main__":
    main()
