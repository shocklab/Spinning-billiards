"""
Collision rates, total and at the curved walls, for the stadium and Sinai
billiards: the ensemble of make_plots.fig_collision_rate, extended to count
curved-wall collisions so that Appendix A3 quotes one ensemble throughout.

Ensemble: 10^6 initial conditions per alpha, 10^4 collisions each, 50 values of
alpha on linspace(0, 1, 50), drawn with the same sampler as make_plots
(make_plots._random_ic_for_poincare: uniform position, uniform direction, spin
uniform on |u| <= u_max/2, E = 1/2), ported to numba and seeded per
(geometry, alpha) so the run is reproducible.

Check: the total rates must agree with experiment_results/collision_rate_1e6_*.npz
(an independent draw from the same sampler) to within their standard errors.

Output: experiment_results/collision_rate_curved_1e6_{stadium,sinai}.npz
Usage:  python compute_collision_rates_curved.py [n_ics]   (default 1000000)
"""
import os
import sys
import time

import numpy as np
from numba import njit, prange

from spinning_billiards import (
    _next_collision, _reflect,
    STADIUM, SINAI, WALL_CIRCLE, WALL_CAP_LEFT, WALL_CAP_RIGHT,
)

N_COLL = 10_000
ALPHAS = np.linspace(0.0, 1.0, 50)
GEOMETRIES = [("stadium", STADIUM, 1.0, 0.0), ("sinai", SINAI, 2.0, 1.0)]
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "experiment_results")


@njit(cache=True)
def _seed(s):
    np.random.seed(s)


@njit(cache=True)
def _sample_ics(n, geo, p1, p2, alpha):
    """Same distribution as make_plots._random_ic_for_poincare."""
    ics = np.empty((n, 5))
    for k in range(n):
        if geo == STADIUM:
            while True:
                x = (2.0 * np.random.random() - 1.0) * (p1 + 1.0) * 0.99
                y = (2.0 * np.random.random() - 1.0) * 0.99
                if -p1 <= x <= p1:
                    break
                elif x < -p1:
                    if (x + p1) ** 2 + y ** 2 < 0.99:
                        break
                else:
                    if (x - p1) ** 2 + y ** 2 < 0.99:
                        break
        else:  # SINAI
            while True:
                x = (2.0 * np.random.random() - 1.0) * p1 * 0.99
                y = (2.0 * np.random.random() - 1.0) * p1 * 0.99
                if x * x + y * y > (p2 * 1.01) ** 2:
                    break
        theta = 2.0 * np.pi * np.random.random()
        if alpha > 0.0:
            u_max = 1.0 / np.sqrt(alpha)
            u = (2.0 * np.random.random() - 1.0) * u_max * 0.5
            v = np.sqrt(max(1.0 - alpha * u * u, 0.01))
        else:
            u = 0.0
            v = 1.0
        ics[k, 0] = x
        ics[k, 1] = y
        ics[k, 2] = v * np.cos(theta)
        ics[k, 3] = v * np.sin(theta)
        ics[k, 4] = u
    return ics


@njit(parallel=True, cache=True)
def _rate_kernel(n_coll, ics, alpha, geo, p1, p2):
    """Per IC: total collision rate, curved-wall rate, curved-wall fraction."""
    n = ics.shape[0]
    rate = np.empty(n)
    rate_c = np.empty(n)
    frac_c = np.empty(n)
    for k in prange(n):
        x = ics[k, 0]; y = ics[k, 1]
        vx = ics[k, 2]; vy = ics[k, 3]; u = ics[k, 4]
        t = 0.0
        nc = 0
        for i in range(n_coll):
            xn, yn, dt, tx, ty, nx, ny, w = _next_collision(
                x, y, vx, vy, geo, p1, p2)
            if w == WALL_CIRCLE or w == WALL_CAP_LEFT or w == WALL_CAP_RIGHT:
                nc += 1
            vx, vy, u = _reflect(vx, vy, u, alpha, tx, ty, nx, ny)
            x = xn; y = yn; t += dt
        if t > 0:
            rate[k] = n_coll / t
            rate_c[k] = nc / t
        else:
            rate[k] = np.nan
            rate_c[k] = np.nan
        frac_c[k] = nc / n_coll
    return rate, rate_c, frac_c


def _mean_sem(a):
    a = a[np.isfinite(a)]
    return a.mean(), a.std() / np.sqrt(max(1, a.size))


def main():
    n_ics = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    os.makedirs(OUTDIR, exist_ok=True)
    for gi, (gname, geo, p1, p2) in enumerate(GEOMETRIES):
        t0 = time.perf_counter()
        out = {k: np.empty(ALPHAS.size) for k in
               ("rate", "rate_sem", "rate_curved", "rate_curved_sem",
                "frac_curved", "frac_curved_sem")}
        seeds = np.array([1_000_003 * (gi + 1) + 7919 * j
                          for j in range(ALPHAS.size)], dtype=np.int64)
        for j, a in enumerate(ALPHAS):
            _seed(int(seeds[j]))
            ics = _sample_ics(n_ics, geo, p1, p2, a)
            r, rc, fc = _rate_kernel(N_COLL, ics, a, geo, p1, p2)
            out["rate"][j], out["rate_sem"][j] = _mean_sem(r)
            out["rate_curved"][j], out["rate_curved_sem"][j] = _mean_sem(rc)
            out["frac_curved"][j], out["frac_curved_sem"][j] = _mean_sem(fc)
            print(f"{gname} alpha={a:.4f} rate={out['rate'][j]:.5f} "
                  f"curved={out['rate_curved'][j]:.5f} "
                  f"frac={out['frac_curved'][j]:.4f} "
                  f"[{time.perf_counter() - t0:.0f}s]", flush=True)
        path = os.path.join(OUTDIR, f"collision_rate_curved_1e6_{gname}.npz"
                            if n_ics == 1_000_000 else
                            f"collision_rate_curved_{n_ics}_{gname}.npz")
        np.savez(path, alpha=ALPHAS, n_ics=n_ics, n_collisions=N_COLL,
                 seeds=seeds, script="compute_collision_rates_curved.py",
                 **out)
        print(f"wrote {path} ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
