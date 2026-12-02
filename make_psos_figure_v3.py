"""Poincare-section figure for the stadium (Fig. 8 of the paper).

Same orbits as make_psos_figure.py (same seeds, same island cases), with the
chaotic orbits drawn in dark orange and a middle panel projecting the section
onto (s, v_par), with the floor, caps and ceiling marked, so that every point
can be located along the boundary. Writes plots_v2/fig_psos_stadium_v3.{pdf,png}.
"""
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spinning_billiards import STADIUM, WALL_BOTTOM, lyapunov
from check_island_prediction import measured_escape
from make_psos_figure import (L, ALPHA, SA, orbit_section, island_ic,
                              model_max_amplitude, best_phase)

CHAOS = "#D95F02"


def main():
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.0, "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0, "ytick.labelsize": 8.0,
    })
    # explicit panel positions: tight_layout cannot place a 3D axes
    fig = plt.figure(figsize=(7.05, 3.0))
    ax = fig.add_axes([0.0, 0.05, 0.40, 0.93], projection="3d")
    axm = fig.add_axes([0.535, 0.17, 0.23, 0.68])
    ax2 = fig.add_axes([0.83, 0.17, 0.165, 0.68])

    # chaotic sea: the same three orbits as make_psos_figure.py (FTLE > 0.05)
    rng = np.random.default_rng(2)
    picked = 0
    while picked < 3:
        th = rng.uniform(0, 2 * math.pi)
        u = rng.uniform(-1.2, 1.2) / SA
        v = math.sqrt(max(1 - ALPHA * u * u, 0.01))
        _, lcn = lyapunov(20000, 0.3, 0.2, v * math.cos(th), v * math.sin(th),
                          u, ALPHA, STADIUM, L, 0.0, 1e-7)
        if lcn[-1] < 0.05:
            continue
        picked += 1
        S, VP, U, W = orbit_section(0.3, 0.2, v * math.cos(th),
                                    v * math.sin(th), u, 6000)
        # sparser and lighter in 3D, so the island stays visible inside it
        ax.scatter(S[:4000:3], VP[:4000:3], U[:4000:3], s=0.6, c=CHAOS,
                   alpha=0.2, linewidths=0)
        axm.scatter(S, VP, s=0.6, c=CHAOS, alpha=0.35, linewidths=0)
        m = W == WALL_BOTTOM
        ax2.scatter(VP[m], SA * U[m], s=0.8, c=CHAOS, alpha=0.45,
                    linewidths=0)

    # island orbits: blues, each verified trapped before it is drawn
    cmap = plt.cm.Blues
    cases3d = [(-0.5, 0.05, 0.4), (-0.5, 0.12, 2.0), (0.0, 0.05, 1.1),
               (0.0, 0.15, 2.6), (0.5, 0.08, 0.4), (0.5, 0.11, 1.7)]
    zoom_extra = [(0.0, A, best_phase(A)) for A in (0.22, 0.30, 0.38, 0.46)]
    zoom_orbits = sorted(cases3d + zoom_extra, key=lambda c: c[1])
    for k, (x0, A, ph) in enumerate(zoom_orbits):
        if measured_escape(ALPHA, x0, A * math.cos(ph), A * math.sin(ph), 20000):
            print(f"  WARNING: orbit x0={x0} A={A} phase={ph:.3f} escapes; skipped")
            continue
        S, VP, U, W = orbit_section(*island_ic(x0, A, ph), 1200)
        col = cmap(0.35 + 0.6 * k / max(1, len(zoom_orbits) - 1))
        if (x0, A, ph) in cases3d:
            ax.scatter(S, VP, U, s=2.2, color=col, alpha=0.95, linewidths=0)
        axm.scatter(S, VP, s=1.2, color=col, alpha=0.9, linewidths=0)
        m = W == WALL_BOTTOM
        ax2.scatter(VP[m], SA * U[m], s=1.5, color=col, alpha=0.9, linewidths=0)

    ax.set_xlabel(r"arclength $s$")
    ax.set_ylabel(r"$v_\parallel$")
    ax.set_zlabel(r"$u$", labelpad=1)
    ax.set_yticks([-1, 0, 1])
    ax.view_init(elev=18, azim=-64)

    # middle panel: boundary segments along s (floor, right cap, ceiling, left cap)
    edges = [0.0, 2 * L, 2 * L + math.pi, 4 * L + math.pi, 4 * L + 2 * math.pi]
    names = ["floor", "cap", "ceiling", "cap"]
    for e in edges[1:-1]:
        axm.axvline(e, color="0.4", ls=":", lw=0.8)
    for lo, hi, nm in zip(edges[:-1], edges[1:], names):
        axm.text(0.5 * (lo + hi), 1.08, nm, ha="center", va="bottom",
                 fontsize=7.5, transform=axm.get_xaxis_transform())
    axm.set_xlim(edges[0], edges[-1])
    axm.set_ylim(-1.02, 1.02)
    axm.set_xlabel(r"boundary arclength $s$")
    axm.set_ylabel(r"$v_\parallel$")

    # Closed form of the linear model (Section VIII D, 2E = 1): the libration
    # half-width A sqrt((1+alpha)/alpha)/|v_y| equals L at the centre x_c = 0.
    # (model_max_amplitude's 120 x 64 grid gave 0.491 here; the exact value is 1/2.)
    amax = L * math.sqrt(ALPHA / (1 + ALPHA + ALPHA * L * L))
    print(f"  model maximal trapped amplitude A_max = {amax:.4f}")
    th = np.linspace(0, 2 * math.pi, 256)
    ax2.plot(amax * np.cos(th), amax * np.sin(th), "k--", lw=1.0)
    ax2.set_xlim(-0.62, 0.62)
    ax2.set_ylim(-0.62, 0.62)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$v_\parallel$")
    ax2.set_ylabel(r"$\tilde u$")

    for ext in ("pdf", "png"):
        fig.savefig(f"plots_v2/fig_psos_stadium_v3.{ext}", dpi=180,
                    bbox_inches="tight", pad_inches=0.03)
    print("wrote plots_v2/fig_psos_stadium_v3.pdf")


if __name__ == "__main__":
    main()
