#!/usr/bin/env python3
"""Verify staged cluster files and selected scientific invariants."""
import argparse,csv,math,sys
sys.dont_write_bytecode=True
from pathlib import Path
from build_cluster_section import verify_stage,EXPECTED,EV_KCAL,HARTREE,require,one,equal_geom
from geometry_utils import cv,get_energy
import numpy as np
p=argparse.ArgumentParser()
p.add_argument("--section",type=Path,required=True)
a=p.parse_args();root=a.section.resolve()
n=verify_stage(root)
with (root/"results/selected_structures.tsv").open() as f: rows=list(csv.DictReader(f,delimiter="\t"))
require(len(rows)==6 and {r["structure"] for r in rows}==set(EXPECTED),"Unexpected six selected structures")
for r in rows:
    k=r["structure"];g=one(root/"geometries"/(k+".xyz"))
    equal_geom(g,one(root/r["DFT_geometry"]),k+" archived DFT")
    equal_geom(g,one(root/r["MLIP_source"]),k+" archived MLIP")
    E,normal=get_energy(root/r["DFT_source"])
    require(normal and abs(E-EXPECTED[k][1])<1e-7,k+" ORCA energy")
    require(abs(float(r["MLIP_E_eV"])-EXPECTED[k][0])<1e-6,k+" MLIP energy")
    require(np.max(np.abs(cv(g[1])-np.array([float(r[f"d{i}_A"]) for i in range(1,5)])))<1e-5,k+" CV")
    require(abs(float(r["MLIP_delta_kcal_mol"])-(float(r["MLIP_E_eV"])-EXPECTED["MC"][0])*EV_KCAL)<1e-5,k+" MLIP relative")
    require(abs(float(r["DFT_delta_kcal_mol"])-(E-EXPECTED["MC"][1])*HARTREE)<1e-5,k+" DFT relative")
with (root/"results/path_profile.tsv").open() as f: path=list(csv.DictReader(f,delimiter="\t"))
require([int(r["step"]) for r in path]==list(range(1,50)),"Path step count")
with (root/"results/mlip_all_candidates.tsv").open() as f: candidates=list(csv.DictReader(f,delimiter="\t"))
require(len(candidates)==441,"Expected 441 MLIP candidates")
require(int(max(path,key=lambda r:float(r["MLIP_E_eV"]))["step"])==10,"MLIP max")
require(all(path[i-1]["DFT_status"]=="complete" for i in (8,9,10)) and float(path[8]["DFT_E_Eh"])>max(float(path[7]["DFT_E_Eh"]),float(path[9]["DFT_E_Eh"])),"DFT local maximum")
print(f"VERIFIED {n} files, six matched geometries, 49 selected steps, 441 candidates, local DFT maximum at step 9.")
print("Scientific review notes remain in provenance/review_notes.txt.")

# Additional construction verification, independent of coordinates' original metadata.
if (root/"provenance/construction").is_dir():
    import tempfile
    from audit_construction import audit, sha
    cp=root/"provenance/construction"
    with tempfile.TemporaryDirectory(prefix="GH186_construction_verify_") as tmp:
        target=Path(tmp)/"audit"
        result=audit(root/"source/construction",cp/"reference_frozen_masks.json",target,section=root)
        for f in ("atom_map.tsv","residue_inventory.tsv","MC_construction_frozen.tsv",
                  "reactive_atom_map.tsv","actual_frozen_boundary_summary.tsv","source_files.tsv"):
            require(sha(target/f)==sha(cp/f),"Construction provenance mismatch: "+f)
    print("VERIFIED construction mapping, 36 residue fragments, 35 waters, 41 MC anchors.")
