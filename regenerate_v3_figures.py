"""
Figs. 1, 2 and 3 of the paper. Fig. 8, the Poincare section, is made by
make_psos_figure_v3.py. Writes the *_v3 files in plots_v2/.

  fig1_trajectories_v3      the trajectories of make_plots.fig_trajectories (fixed
                            ICs), with the plasma colormap truncated before its
                            yellow end so that a short periodic orbit (rectangle,
                            alpha = 1) does not print white.
  fig2_lyapunov_vs_alpha_v3 lambda against alpha from the HPC master files, with
                            the circle drawn dashed on top of the rectangle so that
                            both integrable curves are visible at lambda = 0.
  fig3_ftle_stadium_v3      FTLE histograms for the stadium, with the conditional
                            mean in purple and the lambda = 0 reference line named
                            in the legend.
"""
import math
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.figure
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "hpc_polish"))
os.chdir(HERE)                                  # make_plots writes relative paths

import make_plots as mp                          # noqa: E402
import replot_from_masters as rp                 # noqa: E402

OUT = os.path.join(HERE, "plots_v2")
COL = 3.375
PLASMA_TRUNC = LinearSegmentedColormap.from_list(
    "plasma_trunc", plt.cm.plasma(np.linspace(0.0, 0.8, 256)))


def sans():
    """replot_from_masters figures use matplotlib's default sans-serif;
    importing make_plots switches the default to serif."""
    plt.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "dejavusans"})


def set_scaled(k):
    plt.rcParams.update({
        "font.size": 8.5 * k, "axes.titlesize": 9.0 * k,
        "axes.labelsize": 9.0 * k, "xtick.labelsize": 8.0 * k,
        "ytick.labelsize": 8.0 * k, "legend.fontsize": 7.5 * k,
    })


def save_v3(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200)
    plt.close(fig)
    print(f"  -> plots_v2/{name}.pdf")


def fig1_v3():
    """make_plots.fig_trajectories with the truncated colormap and the suptitle
    suppressed, saved as fig1_trajectories_v3."""
    saved_plasma, saved_save = plt.cm.plasma, mp._save
    saved_suptitle = matplotlib.figure.Figure.suptitle
    matplotlib.figure.Figure.suptitle = lambda self, *a, **k: None
    plt.cm.plasma = PLASMA_TRUNC
    mp._save = lambda fig, name: save_v3(fig, "fig1_trajectories_v3")
    try:
        set_scaled(12.8 / COL)
        mp.fig_trajectories()
    finally:
        plt.cm.plasma, mp._save = saved_plasma, saved_save
        matplotlib.figure.Figure.suptitle = saved_suptitle


def fig2_v3():
    """replot_from_masters.fig2 with the circle dashed and drawn last."""
    sans()
    set_scaled(1.0)
    plt.rcParams["legend.fontsize"] = 7.0
    d, dfine = rp.load("ftle"), rp.try_load("ftle_fine")   # as rp.main() -> fig2
    al, mean, sem = rp.merged_lam_stats(d, dfine)
    fig, ax = plt.subplots(figsize=(COL, 2.8))
    pos = al > 0
    for gi, gname, mk in ((1, "Stadium", dict(ms=6.0, mfc="none", mew=1.2)),
                          (0, "Sinai", dict(ms=3.2))):
        c = rp.GEO_COLORS[gname]
        ax.plot(al[pos], mean[gi][pos], "-", lw=1.3, color=c, label=gname)
        ax.plot([0.0], [mean[gi][~pos][0]], "o", color=c, **mk)
        ax.fill_between(al[pos], (mean[gi] - sem[gi])[pos],
                        (mean[gi] + sem[gi])[pos], color=c, alpha=0.3, lw=0)
    legacy = np.load(os.path.join(rp.RESULTS, "lyapunov_sweep_data.npz"))
    ax.plot(legacy["alpha_values"], legacy["Rectangle_mean"], "-", lw=1.6,
            color=rp.GEO_COLORS["Rectangle"], label=r"Rectangle ($\lambda \approx 0$)",
            zorder=3)
    ax.plot(legacy["alpha_values"], legacy["Circle_mean"], "--", lw=1.3,
            dashes=(3, 2), color=rp.GEO_COLORS["Circle"],
            label=r"Circle ($\lambda \approx 0$)", zorder=4)
    ax.axhline(0, color="gray", ls="--", lw=0.5, zorder=0)
    ax.set_xlabel(r"Spin coupling $\alpha$")
    ax.set_ylabel(r"Lyapunov exponent $\lambda$")
    ax.legend(loc="upper right", handlelength=2.0, labelspacing=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 0.50)
    fig.tight_layout()
    save_v3(fig, "fig2_lyapunov_vs_alpha_v3")


def fig_ftle_v3():
    """replot_from_masters.fig_ftle_master (stadium) with the changes listed in
    the module docstring."""
    d = rp.load("ftle")
    show = [0.0, 0.1, 0.3, 0.5, 0.7, 1.0]
    al = np.asarray(d["alpha"], float)
    sans()
    set_scaled(13.0 / 7.05)
    gi, color = 1, rp.GEO_COLORS["Stadium"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    axes = axes.flatten()
    for j, a in enumerate(show):
        idx = int(np.argmin(np.abs(al - a)))
        lcns = d["lam"][gi, idx]
        lcns = lcns[np.isfinite(lcns)]
        ax = axes[j]
        ax.hist(lcns[lcns > -0.05], bins=80, density=True, alpha=0.55,
                color=color, edgecolor="0.3", linewidth=0.3, zorder=2)
        ax.axvline(0, color="red", ls="--", lw=0.9, alpha=0.6, zorder=1,
                   label=r"$\lambda = 0$" if j == 0 else "")
        mean_v = float(np.mean(lcns))
        med_v = float(np.median(lcns))
        ch = lcns > 0.01
        cond = float(np.mean(lcns[ch])) if np.any(ch) else 0.0
        fch = float(np.mean(ch)) * 100
        ax.axvline(mean_v, color="black", ls="-", lw=1.2, alpha=0.8,
                   zorder=3, label="Mean" if j == 0 else "")
        ax.axvline(med_v, color="blue", ls="--", lw=1.2, alpha=0.8,
                   zorder=3, label="Median" if j == 0 else "")
        ax.axvline(cond, color="#7B2CBF", ls=":", lw=1.8, alpha=0.95,
                   zorder=4, label="Cond. mean" if j == 0 else "")
        ax.text(0.5, 0.95,
                f"mean $= {mean_v:.3f}$\n"
                f"median $= {med_v:.3f}$\n"
                f"{fch:.0f}% chaotic",
                transform=ax.transAxes, ha="center", va="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor="0.7", alpha=0.85))
        ax.set_xlabel(r"$\lambda$")
        if j % 3 == 0:
            ax.set_ylabel("Density")
        ax.set_title(f"$\\alpha = {a}$")
        print(f"  ftle stadium a={a}: mean {mean_v:.3f} median {med_v:.3f} "
              f"cond {cond:.3f} chaotic {fch:.1f}%")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.45, 0.04))
    fig.tight_layout()
    save_v3(fig, "fig3_ftle_stadium_v3")


if __name__ == "__main__":
    fig1_v3()
    fig2_v3()
    fig_ftle_v3()
