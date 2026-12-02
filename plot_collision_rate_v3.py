"""
Collision-rate figure (Fig. 15, Appendix A3 of the paper): measured total and
curved-wall collision rates against the invariant-measure prediction
nu = sqrt(2E)|dOmega| / (4|Omega|) for alpha > 0 and nu_0 = sqrt(2E)|dOmega| / (pi|Omega|)
at alpha = 0, with 2E = 1.

Reads experiment_results/collision_rate_curved_1e6_{stadium,sinai}.npz
(compute_collision_rates_curved.py) and writes plots_v2/figA_collision_rate_v3.{pdf,png}.
"""
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# name: (label, colour, area, perimeter, curved length); stadium a = 1, Sinai L = 2, R = 1
GEOMETRIES = {
    "stadium": ("Stadium", "#57A773", 4 + math.pi, 4 + 2 * math.pi, 2 * math.pi),
    "sinai": ("Sinai", "#D33F49", 16 - math.pi, 16 + 2 * math.pi, 2 * math.pi),
}

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "cm",
    "font.size": 8.5, "axes.titlesize": 9.0, "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "legend.fontsize": 7.5,
    "axes.linewidth": 0.8, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def main():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.4, 4.4), sharex=True)
    for key, (label, c, area, perim, curved) in GEOMETRIES.items():
        d = np.load(os.path.join(HERE, "experiment_results",
                                 f"collision_rate_curved_1e6_{key}.npz"))
        a = d["alpha"]
        pos = a > 0
        nu0 = perim / (math.pi * area)
        nu = perim / (4 * area)
        nu_c = nu * curved / perim

        ax1.plot(a[pos], d["rate"][pos], "-", color=c, lw=1.3, label=label)
        ax1.plot([a[pos][0], 1.0], [nu, nu], "--", color=c, lw=0.9)
        ax1.plot(0, d["rate"][0], marker="<", ms=6, color=c, clip_on=False,
                 zorder=5)
        ax1.plot(0, nu0, marker="o", ms=7, mfc="none", mec="k", mew=0.7,
                 clip_on=False, zorder=6)

        ax2.plot(a[pos], 100 * (d["rate"][pos] / nu - 1), "-", color=c,
                 lw=1.3)
        ax2.plot(a[pos], 100 * (d["rate_curved"][pos] / nu_c - 1), ":",
                 color=c, lw=1.5)

    ax1.plot([], [], "--", color="0.3", lw=0.9, label=r"prediction, $\alpha > 0$")
    ax1.plot([], [], "o", ms=7, mfc="none", mec="k", mew=0.7, ls="none",
             label=r"prediction, $\alpha = 0$")
    ax1.set_ylabel("Collision rate")
    ax1.set_ylim(0.34, 0.58)
    ax1.legend(loc="upper right", frameon=False)

    ax2.plot([], [], "-", color="0.3", lw=1.3, label="all walls")
    ax2.plot([], [], ":", color="0.3", lw=1.5, label="curved walls")
    ax2.axhline(0.0, color="0.5", lw=0.6)
    ax2.set_ylabel("Departure from prediction (%)")
    ax2.set_xlabel(r"Spin coupling $\alpha$")
    ax2.set_xlim(-0.02, 1.02)
    ax2.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    out = os.path.join(HERE, "plots_v2", "figA_collision_rate_v3")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}")
    plt.close(fig)
    print(f"wrote {out}.pdf")


if __name__ == "__main__":
    main()
