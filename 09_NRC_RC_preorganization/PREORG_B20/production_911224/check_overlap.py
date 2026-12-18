import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

ROOT = Path(
    "/home/santi/PeOpgD/newqmmm/OPES_1D/MTD_WT"
)

RUNS = {
    "B10": ROOT / "PREORG/production_911185",
    "B20": ROOT / "PREORG_B20/production_911224",
}

SIGMA = np.array([0.10, 0.75])

# Actual restart time of the B20 trajectories
OFFSETS = {"B10": 0.0, "B20": 10.5}


def load_walker(stage, walker):

    path = RUNS[stage] / f"W{walker}" / \
        f"COLVAR_OPES.{walker-1}"

    data = np.atleast_2d(
        np.loadtxt(path, comments="#")
    )

    # Remove invalid and duplicated time records
    data = data[np.isfinite(data[:, :3]).all(axis=1)]
    _, indices = np.unique(data[:, 0], return_index=True)
    data = data[np.sort(indices)]

    return {
        "cv": data[:, 1:3],
        "time": data[:, 0],
        "global_time": data[:, 0] + OFFSETS[stage],
        "stage": np.full(len(data), stage),
    }


def combine(*datasets):

    return {
        key: np.concatenate([d[key] for d in datasets], axis=0)
        for key in datasets[0]
    }


def nearest(a, b):

    x1 = a["cv"] / SIGMA
    x2 = b["cv"] / SIGMA

    d12, i12 = cKDTree(x2).query(x1)
    d21, i21 = cKDTree(x1).query(x2)

    return d12, i12, d21, i21


def report(label, a, b, detailed=False):

    d12, i12, d21, i21 = nearest(a, b)

    i = np.argmin(d12)
    j = i12[i]

    print(f"\n========== {label} ==========")
    print(f"W1 points: {len(a['cv'])}")
    print(f"W2 points: {len(b['cv'])}")
    print(f"Minimum normalized distance: {d12[i]:.6f}")

    print(
        f"{'Walker':8s} {'Stage':6s} "
        f"{'Local ps':>10s} {'Global ps':>10s} "
        f"{'RMSD':>10s} {'CRCD':>10s}"
    )

    for name, dataset, k in [
        ("W1", a, i),
        ("W2", b, j)
    ]:
        rmsd, crcd = dataset["cv"][k]

        print(
            f"{name:8s} {dataset['stage'][k]:6s} "
            f"{dataset['time'][k]:10.3f} "
            f"{dataset['global_time'][k]:10.3f} "
            f"{rmsd:10.5f} {crcd:10.5f}"
        )

    delta = np.abs(a["cv"][i] - b["cv"][j])

    print(f"Delta RMSD: {delta[0]:.6f} A")
    print(f"Delta CRCD: {delta[1]:.6f}")

    print("\nSampling overlap:")

    for name, dist in [
        ("W1 -> W2", d12),
        ("W2 -> W1", d21)
    ]:
        print(f"\n{name}")
        print(f"Median nearest distance: {np.median(dist):.4f}")

        for cutoff in [0.5, 1.0, 2.0, 3.0]:
            n = np.sum(dist <= cutoff)

            print(
                f"D <= {cutoff:3.1f}: "
                f"{n:5d}/{len(dist)} "
                f"({100*n/len(dist):6.2f} %)"
            )

    if detailed:

        print("\n========== 10 CLOSEST PAIRS ==========")

        print(
            "D_norm   Stage_W1  Stage_W2 "
            " t_W1     t_W2    "
            "RMSD_W1  RMSD_W2  CRCD_W1  CRCD_W2"
        )

        for i in np.argsort(d12)[:10]:

            j = i12[i]

            print(
                f"{d12[i]:7.3f} "
                f"{a['stage'][i]:>9s} "
                f"{b['stage'][j]:>9s} "
                f"{a['time'][i]:8.3f} "
                f"{b['time'][j]:8.3f} "
                f"{a['cv'][i,0]:8.4f} "
                f"{b['cv'][j,0]:8.4f} "
                f"{a['cv'][i,1]:8.4f} "
                f"{b['cv'][j,1]:8.4f}"
            )

    return d12.min()


# Load all trajectories
b10w1 = load_walker("B10", 1)
b10w2 = load_walker("B10", 2)
b20w1 = load_walker("B20", 1)
b20w2 = load_walker("B20", 2)

allw1 = combine(b10w1, b20w1)
allw2 = combine(b10w2, b20w2)

print("\n========== SAMPLING COVERAGE ==========")

for label, d in [
    ("B10 W1", b10w1),
    ("B10 W2", b10w2),
    ("B20 W1", b20w1),
    ("B20 W2", b20w2),
    ("ALL W1", allw1),
    ("ALL W2", allw2),
]:
    print(
        f"{label:8s} "
        f"N={len(d['cv']):5d} "
        f"RMSD={d['cv'][:,0].min():.3f}"
        f"-{d['cv'][:,0].max():.3f} "
        f"CRCD={d['cv'][:,1].min():.3f}"
        f"-{d['cv'][:,1].max():.3f}"
    )

results = {}

results["B10 W1 vs B10 W2"] = report(
    "B10 ONLY", b10w1, b10w2
)

results["B20 W1 vs B20 W2"] = report(
    "B20 ONLY", b20w1, b20w2
)

results["B10 W1 vs B20 W2"] = report(
    "CROSS-STAGE 1", b10w1, b20w2
)

results["B20 W1 vs B10 W2"] = report(
    "CROSS-STAGE 2", b20w1, b10w2
)

results["ALL W1 vs ALL W2"] = report(
    "COMPLETE ENSEMBLE",
    allw1, allw2,
    detailed=True
)

print("\n========== FINAL COMPARISON ==========")

for name, value in results.items():
    print(f"{name:25s} D_min = {value:.6f}")

old = results["B10 W1 vs B10 W2"]
new = results["ALL W1 vs ALL W2"]

if old > 0:
    print(
        f"\nReduction in minimum distance: "
        f"{100*(1-new/old):.2f} %"
    )
