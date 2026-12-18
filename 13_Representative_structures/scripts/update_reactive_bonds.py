"""ChimeraX: update PeOpgD connectivity for seven independent snapshots.

Open prepare_views.cxc first, then open this Python file INSIDE ChimeraX.
Only the two reactive C-O pairs and eight labile protons are edited.
No atoms, coordinates, input PDBs, or unrelated covalent bonds are changed.
Dashed links are geometric guides, NOT calculated bond orders.
"""
from pathlib import Path
import csv
import math

STATES = {1: "RC", 2: "A", 3: "TS", 4: "B", 5: "PC_chair",
          6: "PC_distorted", 7: "PCprime"}
PROTONS = [(346,"HD2"), (522,"H6O"), (502,"H4O"), (522,"H4O"),
           (715,"H1"), (715,"H2"), (786,"H1"), (786,"H2")]
# Exact oxygen identities from the project's QM atom_mapping.csv.
OXYGEN = [(258,"OD1"),(258,"OD2"),(346,"OD1"),(346,"OD2"),
          (500,"O2"),(503,"O5"),(520,"O4"),(520,"O3"),(521,"O2")]
OXYGEN += [(r,n) for r in (501,502,522) for n in ("O2","O3","O4","O5","O6")]
OXYGEN += [(715,"O"),(786,"O")]
C1 = (502,"C1")
CO_PAIRS = [((501,"O2"), C1), (C1,(522,"O6"))]
CV_PAIRS = {
    "d1": ((346,"OD2"),(346,"HD2")), "d2": ((346,"HD2"),(501,"O2")),
    "d3": CO_PAIRS[0], "d4": CO_PAIRS[1],
    "d5": ((522,"O6"),(522,"H6O")), "d6": ((522,"H6O"),(786,"O")),
    "d11": ((502,"O4"),(502,"H4O")), "d12": ((502,"H4O"),(258,"OD2")),
}
# Adjustable visual thresholds in Angstrom; not QTAIM/Wiberg bond criteria.
CO_SOLID = 1.65
CO_GUIDE = 3.00  # set to 2.45 for shorter dashed guides, or CO_SOLID to disable
OH_SOLID = 1.20
OH_GUIDE = 1.45
SHARING_DELTA = 0.20
CO_GROUP = "PeOpgD C-O reaction guides"
OH_GROUP = "PeOpgD shared protons"
GUIDE_GROUPS = {CO_GROUP, OH_GROUP}

def key(a):
    return int(a.residue.number), a.name

def uid(a):
    return f"{a.residue.chain_id}:{a.residue.name}{a.residue.number}@{a.name}"

def pair(a,b):
    return frozenset((a,b))

def distance(a,b):
    return math.dist(a.coord,b.coord)

def co_class(d):
    if d <= CO_SOLID:
        return "solid"
    if d <= CO_GUIDE:
        return "dashed_CO"
    return "absent"

def proton_plan(distances):
    """Return indices and styles, with at most ONE solid O-H bond.
    If two short contacts are comparable, both are dashed instead.
    The input is a distance list in oxygen-index order.
    """
    order = sorted(range(len(distances)), key=lambda i: distances[i])
    i,j = order[:2]
    d,e = distances[i], distances[j]
    if e <= OH_GUIDE and e-d <= SHARING_DELTA:
        return [(i,"dashed_OH"),(j,"dashed_OH")]
    if d <= OH_SOLID:
        return [(i,"solid")]
    if d <= OH_GUIDE:
        return [(i,"dashed_OH")]
    return []

def index_model(m):
    if m.num_coordsets != 1:
        raise ValueError(f"{m.name}: expected a single snapshot, not coordinate sets")
    lookup = {}
    required = set(PROTONS+OXYGEN+[C1])
    for a in m.atoms:
        k = key(a)
        if k not in required:
            continue
        if k in lookup:
            raise ValueError(f"{m.name}: ambiguous atom {k} (residue numbering/chains)")
        lookup[k] = a
    if missing := required - lookup.keys():
        raise ValueError(f"{m.name}: missing atoms: {sorted(missing)}")
    for k in required:
        a = lookup[k]
        expected = 1 if k in PROTONS else 6 if k == C1 else 8
        if a.element.number != expected:
            raise ValueError(f"{m.name}: incorrect element for {uid(a)}")
        if not all(math.isfinite(float(v)) for v in a.coord):
            raise ValueError(f"{m.name}: invalid coordinates for {uid(a)}")
        rid = k[0]
        names = {"ASP","ASH"} if rid in (258,346) else (
            {"HOH","WAT","TIP","SOL"} if rid in (715,786) else {"2GB","0GB","ROH"})
        if a.residue.name not in names:
            raise ValueError(f"{m.name}: unexpected residue name for {uid(a)}")
    return lookup

def make_plan(m):
    ix = index_model(m)
    hs = [ix[k] for k in PROTONS]
    os = [ix[k] for k in OXYGEN]
    all_os = [a for a in m.atoms if a.element.number == 8]
    styles = {}
    monitored = set()
    for x,y in CO_PAIRS:
        a,b = ix[x],ix[y]
        p = pair(a,b)
        monitored.add(p)
        styles[p] = co_class(distance(a,b))
    for h in hs:
        for b in h.bonds:
            other = next(a for a in b.atoms if a != h)
            if other.element.number != 8:
                raise ValueError(f"{m.name}: unexpected non-oxygen bond for {uid(h)}: {uid(other)}")
            monitored.add(pair(h,other))
        ds = [distance(h,o) for o in os]
        # Fail before any edits if a non-QM oxygen is a plausible competing donor.
        outside = [a for a in all_os if a not in os and distance(h,a) <= OH_GUIDE]
        if outside:
            raise ValueError(f"{m.name}: {uid(h)} lies within {OH_GUIDE} A of non-QM oxygen(s): "
                             + ", ".join(uid(a) for a in outside))
        for o in os:
            monitored.add(pair(h,o))
        for i,s in proton_plan(ds):
            styles[pair(h,os[i])] = s
    # Guard against unwanted heavy-atom connections inferred on the anomeric C.
    c = ix[C1]
    allowed = {(502,"C2"),(502,"O5"),(502,"H1"),(501,"O2"),(522,"O6")}
    for b in c.bonds:
        other = next(a for a in b.atoms if a != c)
        if key(other) not in allowed:
            raise ValueError(f"{m.name}: unexpected bond on anomeric C1: {uid(other)}")
    old = {}
    for b in m.bonds:
        p = pair(*b.atoms)
        if p in monitored:
            old[p] = b
    rows = []
    cvs = {pair(ix[x],ix[y]):n for n,(x,y) in CV_PAIRS.items()}
    for p in sorted(monitored, key=lambda p: sorted(uid(a) for a in p)):
        a,b = sorted(p,key=uid)
        d = distance(a,b)
        style = styles.get(p,"absent")
        # Save all CVs, nontrivial old/desired bonds and close H-O alternatives.
        if p in cvs or p in old or style != "absent" or d <= OH_GUIDE:
            rows.append({"CV":cvs.get(p,""),"atom1":uid(a),"atom2":uid(b),
                         "distance_A":round(d,4),"old_solid":int(p in old),
                         "new_style":style})
    return ix,hs,styles,monitored,old,rows

def apply_plan(m, plan, groups):
    ix,hs,styles,monitored,old,rows = plan
    # Remove obsolete or duplicate visual guides only on edited pairs.
    for g in groups:
        if g.structure != m or g.name in GUIDE_GROUPS:
            continue
        for pb in list(g.pseudobonds):
            p = pair(*pb.atoms)
            if p in monitored:
                # Missing-structure pseudobonds can otherwise mimic a broken bond.
                if "missing" in g.name.lower() or styles.get(p,"absent") != "absent":
                    pb.delete()
    for p,b in old.items():
        if styles.get(p) != "solid":
            b.delete()
    for p,s in styles.items():
        if s == "solid":
            b = old.get(p)
            if b is None:
                # Explicit low-level bond creation for these static renderings.
                # It avoids general build-structure changes to residue/chain IDs.
                b = m.new_bond(*tuple(p))
            b.display = True
            b.halfbond = True
            b.radius = 0.13
    for name,style,color in [(CO_GROUP,"dashed_CO",(108,118,128,255)),
                             (OH_GROUP,"dashed_OH",(84,117,127,255))]:
        g = m.pseudobond_group(name,create_type=1)
        g.clear()
        g.color = color
        g.halfbond = False
        g.radius = 0.075
        g.dashes = 5
        for p,s in styles.items():
            if s == style:
                pb = g.new_pseudobond(*tuple(p))
                pb.display = True
    # Include the potential alternative 522:H4O in all panels as well.
    from chimerax.atomic import Atom
    for h in hs:
        h.display = True
        h.draw_mode = Atom.BALL_STYLE
        h.color = (255,255,255,255)
    # Verify actual final covalent graph in the monitored network.
    now = {pair(*b.atoms) for b in m.bonds if pair(*b.atoms) in monitored}
    expected = {p for p,s in styles.items() if s == "solid"}
    if now != expected:
        raise RuntimeError(f"{m.name}: final bond verification failed")
    return rows

def run_all(session):
    from chimerax.atomic import AtomicStructure, PseudobondGroup
    structures = {m.id[0]:m for m in session.models.list(type=AtomicStructure)
                  if m.id is not None and len(m.id)==1}
    if set(structures) != set(STATES):
        raise ValueError("Expected seven independent models #1-7 only. "
                         "Open prepare_views.cxc in an empty session first.")
    # Validate all seven snapshots before changing a single bond.
    plans = {i:make_plan(structures[i]) for i in STATES}
    groups = list(session.models.list(type=PseudobondGroup))
    audit = []
    for i,state in STATES.items():
        m = structures[i]
        rows = apply_plan(m,plans[i],groups)
        audit.extend({"state":state,"model":f"#{i}",**r} for r in rows)
        cvtext = "; ".join(f"{r['CV']}={r['distance_A']:.3f} {r['new_style']}"
                           for r in rows if r["CV"])
        session.logger.info(f"{state} ({m.name}): {cvtext}")
    # File is reproducible and is overwritten on a deliberate rerun.
    path = Path.cwd()/"reactive_connectivity.csv"
    try:
        with path.open("w",newline="",encoding="utf-8") as f:
            w = csv.DictWriter(f,fieldnames=list(audit[0]))
            w.writeheader()
            w.writerows(audit)
        session.logger.info(f"Connectivity updated for all seven models. Audit: {path}")
    except OSError as e:
        session.logger.warning(f"Connectivity updated but could not save {path}: {e}")
    session.logger.info("Solid = geometric covalent assignment; dashed = proximity/shared-proton guide, not electronic bond order. Input PDB files unchanged.")

if "session" in globals():
    run_all(session)
