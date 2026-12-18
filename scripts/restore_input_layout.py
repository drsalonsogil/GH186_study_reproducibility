#!/usr/bin/env python3
"""Reconstruct selected original source paths from a staged release in a fresh directory."""
import argparse, csv, shutil
from pathlib import Path

def safe(root, rel):
    p = (root/rel).resolve()
    if (p != root and root not in p.parents) or Path(rel).is_absolute():
        raise ValueError(f"Unsafe relative path: {rel}")
    return p

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    repo,out=a.repo.resolve(),a.out.resolve()
    if out.exists() or repo in out.parents or out in repo.parents:
        p.error("Output must be a fresh directory outside the repository")
    with open(repo/"00_Provenance/selected_files.tsv",encoding="utf-8") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    pairs=[(safe(repo,r["destination"]),safe(out,r["source"])) for r in rows]
    if len(set(d for _,d in pairs))!=len(pairs) or not all(s.is_file() for s,_ in pairs):
        p.error("Duplicate or missing original file in manifest")
    out.mkdir(parents=True)
    for s,d in pairs:
        d.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(s,d)
    print(f"Restored {len(pairs)} selected files to {out}; raw trajectories NOT restored.")

if __name__=="__main__":
    main()
