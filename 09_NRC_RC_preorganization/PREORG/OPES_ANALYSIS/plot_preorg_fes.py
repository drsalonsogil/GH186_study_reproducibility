import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = np.loadtxt("FES_PREORG_2D.dat")

x = np.unique(data[:, 0])
y = np.unique(data[:, 1])

F = np.full((len(y), len(x)), np.nan)

ix = np.searchsorted(x, data[:, 0])
iy = np.searchsorted(y, data[:, 1])

F[iy, ix] = data[:, 2]
F -= np.nanmin(F)

fig, axes = plt.subplots(
    1, 2, figsize=(13, 5.5),
    constrained_layout=True,
    sharex=True, sharey=True
)

levels = np.arange(0, 10.5, 0.5)

for ax in axes:

    cf = ax.contourf(
        x, y, F,
        levels=levels,
        cmap="turbo",
        extend="max"
    )

    ax.contour(
        x, y, F,
        levels=np.arange(1, 10, 1),
        colors="black",
        linewidths=0.4,
        alpha=0.4
    )

    ax.set_xlabel(r"RMSD ($\AA$)", fontsize=12)
    ax.set_ylabel("CRCD", fontsize=12)

axes[0].set_title("OPES free-energy surface")
axes[1].set_title("Conformational sampling")

for filename, color, label in [
    ("COLVAR_W1", "#eeeeee", "Walker 1 – reactive"),
    ("COLVAR_W2", "#171717", "Walker 2 – non-reactive")
]:

    cv = np.loadtxt(filename)

    axes[1].plot(
        cv[:, 1], cv[:, 2],
        color=color, alpha=0.65,
        lw=0.7, label=label
    )

    axes[1].scatter(
        cv[0, 1], cv[0, 2],
        s=100, marker="o",
        color=color, edgecolor="#777777",
        zorder=5
    )

    axes[1].scatter(
        cv[-1, 1], cv[-1, 2],
        s=100, marker="*",
        color=color, edgecolor="#777777",
        zorder=5
    )

    print(
        label,
        "Time:", cv[-1, 0], "ps",
        "RMSD:", cv[:, 1].min(), cv[:, 1].max(),
        "CRCD:", cv[:, 2].min(), cv[:, 2].max()
    )

axes[1].legend(loc="upper left", fontsize=9)

fig.colorbar(
    cf, ax=axes,
    label=r"$\Delta G$ (kcal/mol)"
)

fig.savefig("PeOpgD_PREORG_FES.png", dpi=300)
fig.savefig("PeOpgD_PREORG_FES.svg")

print("FES plots saved.")
