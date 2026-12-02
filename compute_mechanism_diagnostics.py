"""
Mechanism diagnostics (Table I of the paper): how the perturbation vector
behaves over runs of flat-wall collisions between curved-wall collisions, and
the Datseris-Hupe-Fleischmann split of the stretch into collision and flight
factors, for the four wall-class ablation variants of Section VIII B.

Method: the paper's two-trajectory Benettin algorithm on the collision map
(hpc_polish/polish_task._lyap_angle_stats), unchanged, with bookkeeping added.
Renormalization uses the original metric (x, y, vx, vy, u), so lambda is the
paper's. All diagnostics use the rescaled metric (x, y, vx, vy, u~), u~ = sqrt(alpha) u,
in which a flat-wall collision leaves the norm exactly unchanged.

At each collision the difference vector is taken just before (positions at the
two collision points, incoming velocities) and just after (outgoing velocities).
  a = |post| / |pre|             collision factor (exactly 1 at flat walls)
  z = |pre_next| / |post|        flight factor (includes the renormalization)
A run starts just after a curved-wall collision and ends just before the next
one; in between there are n_flat >= 0 flat-wall collisions. Over each run we
record the change in the translational projection P_T = |(dx, dy, dvx, dvy)|,
in the full rescaled norm, and the spin share of the
perturbation at the start and end of the run, both of the full vector
(s = alpha du^2 / |d|^2) and of its velocity part (s_v = alpha du^2 / (dvx^2 + dvy^2 + alpha du^2)).

Initial conditions: compute_spin_ablation.draw_ics with the seeds of the
10^6-trajectory ablang10 campaign, chunks 0 and 1 (10^5 ICs per cell), so the
per-IC lambda can be checked against the stored per-IC results.

Output: experiment_results/mechanism_diagnostics.npz (pooled sums and per-IC
ensemble means and standard errors for every quantity) and a printed summary.
Usage: python compute_mechanism_diagnostics.py [n_per_chunk] [n_chunks]
"""
import math
import os
import sys
import time

import numpy as np
from numba import njit, prange

from spinning_billiards import STADIUM, SINAI, _next_collision, _reflect
from compute_spin_ablation import MODES, _alpha_for, _is_curved, draw_ics

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "experiment_results", "mechanism_diagnostics.npz")
ABLANG10 = os.path.join(HERE, "experiment_results", "polish", "results_ablang10")

N_STEPS = 50_000
D0 = 1e-7
ALPHA41 = np.round(np.linspace(0.0, 1.0, 41), 6)
ALPHA_IDX = [4, 10, 20, 30, 40]                 # alpha = 0.1, 0.25, 0.5, 0.75, 1
GEOS = [("sinai", SINAI, 2.0, 1.0), ("stadium", STADIUM, 1.0, 0.0)]  # ablang10 order
VARIANTS = ["full", "curved", "flat", "none"]

# accumulator slots (per IC)
(T_, S_, SR_, NC_, LAC_, SARR_, HL_, NF_, LAF_, ALAF_, LZ_,
 NRF_, DPT_, DR_, S0_, S1_, SV0_, SV1_, NSHR_, NFL_, NR0_, DPT0_, NACC) = range(23)
NAMES = ["T", "S", "Sr", "n_curved", "sum_log_a_curved", "sum_s_arrival",
         "sum_half_log_1ms", "n_flat", "sum_log_a_flat", "sum_abs_log_a_flat",
         "sum_log_z", "n_runs_flat", "sum_dlogPT", "sum_dlogR", "sum_s_start",
         "sum_s_end", "sum_sv_start", "sum_sv_end", "n_runs_PT_shrank",
         "sum_n_flat_in_runs", "n_runs_noflat", "sum_dlogPT_noflat"]


@njit(cache=True)
def _draw_dirs(n, seed):
    """Seeded initial perturbation directions (unit vectors, original metric)."""
    np.random.seed(seed)
    d = np.empty((n, 5))
    for k in range(n):
        s = 0.0
        for j in range(5):
            d[k, j] = np.random.randn()
            s += d[k, j] * d[k, j]
        s = math.sqrt(s)
        for j in range(5):
            d[k, j] /= s
    return d


@njit(cache=True)
def _mech_ic(n_steps, ic, dirs, alpha, mode, geo, p1, p2, d0, acc):
    rx = ic[0]; ry = ic[1]; rvx = ic[2]; rvy = ic[3]; ru = ic[4]
    px = rx + d0 * dirs[0]; py = ry + d0 * dirs[1]
    pvx = rvx + d0 * dirs[2]; pvy = rvy + d0 * dirs[3]; pu = ru + d0 * dirs[4]

    T = 0.0; S = 0.0; Sr = 0.0
    d_init = d0 * math.sqrt(dirs[0] ** 2 + dirs[1] ** 2 + dirs[2] ** 2
                            + dirs[3] ** 2 + alpha * dirs[4] ** 2)
    prev_post_log = math.log(d_init)     # log |post|_r (true scale) of last step
    in_run = False
    run_logPT0 = 0.0; run_logR0 = 0.0; run_s0 = 0.0; run_sv0 = 0.0
    run_nflat = 0

    for i in range(n_steps):
        xn, yn, dt, tx, ty, nx, ny, w = _next_collision(rx, ry, rvx, rvy,
                                                        geo, p1, p2)
        curved = _is_curved(w)
        ae = _alpha_for(w, alpha, mode)
        rvx2, rvy2, ru2 = _reflect(rvx, rvy, ru, ae, tx, ty, nx, ny)

        xn2, yn2, dt2, tx2, ty2, nx2, ny2, w2 = _next_collision(
            px, py, pvx, pvy, geo, p1, p2)
        ae2 = _alpha_for(w2, alpha, mode)
        pvx2, pvy2, pu2 = _reflect(pvx, pvy, pu, ae2, tx2, ty2, nx2, ny2)
        T += dt

        ex = xn2 - xn; ey = yn2 - yn
        pos2 = ex * ex + ey * ey
        pre_v2 = (pvx - rvx) ** 2 + (pvy - rvy) ** 2
        pre_s2 = alpha * (pu - ru) ** 2
        post_v2 = (pvx2 - rvx2) ** 2 + (pvy2 - rvy2) ** 2
        post_s2 = alpha * (pu2 - ru2) ** 2
        pre_r = math.sqrt(pos2 + pre_v2 + pre_s2)
        post_r = math.sqrt(pos2 + post_v2 + post_s2)
        if pre_r < 1e-300:
            pre_r = 1e-300
        if post_r < 1e-300:
            post_r = 1e-300
        sep = math.sqrt(pos2 + post_v2 + (pu2 - ru2) ** 2)   # original metric
        if sep < 1e-30:
            sep = 1e-30

        # S holds the log renormalization factors of all earlier steps, so
        # log(norm) + S is the log of the true (unrenormalized) norm.
        pre_log = math.log(pre_r) + S
        post_log = math.log(post_r) + S
        log_z = pre_log - prev_post_log
        log_a = post_log - pre_log
        acc[LZ_] += log_z
        Sr += log_z + log_a

        if curved:
            acc[NC_] += 1.0
            acc[LAC_] += log_a
            s_arr = pre_s2 / (pre_r * pre_r)
            acc[SARR_] += s_arr
            acc[HL_] += 0.5 * math.log(max(1.0 - s_arr, 1e-300))
            pt2 = pos2 + pre_v2
            if in_run:
                dlogPT = 0.5 * math.log(max(pt2, 1e-300)) + S - run_logPT0
                if run_nflat > 0:
                    acc[NRF_] += 1.0
                    acc[DPT_] += dlogPT
                    acc[DR_] += pre_log - run_logR0
                    acc[S0_] += run_s0
                    acc[S1_] += s_arr
                    acc[SV0_] += run_sv0
                    acc[SV1_] += pre_s2 / max(pre_v2 + pre_s2, 1e-300)
                    acc[NFL_] += run_nflat
                    if dlogPT < 0.0:
                        acc[NSHR_] += 1.0
                else:
                    acc[NR0_] += 1.0
                    acc[DPT0_] += dlogPT
            # start a new run from the post-collision vector
            in_run = True
            run_nflat = 0
            run_logPT0 = 0.5 * math.log(max(pos2 + post_v2, 1e-300)) + S
            run_logR0 = post_log
            run_s0 = post_s2 / (post_r * post_r)
            run_sv0 = post_s2 / max(post_v2 + post_s2, 1e-300)
        else:
            acc[NF_] += 1.0
            acc[LAF_] += log_a
            acc[ALAF_] += abs(log_a)
            run_nflat += 1

        prev_post_log = post_log
        S += math.log(sep / d0)
        b = d0 / sep
        px = xn + b * (xn2 - xn); py = yn + b * (yn2 - yn)
        pvx = rvx2 + b * (pvx2 - rvx2); pvy = rvy2 + b * (pvy2 - rvy2)
        pu = ru2 + b * (pu2 - ru2)
        rx = xn; ry = yn; rvx = rvx2; rvy = rvy2; ru = ru2
        # the renormalization rescales the vector; carry the log scale forward
        prev_post_log = post_log

    acc[T_] = T
    acc[S_] = S
    acc[SR_] = Sr


@njit(parallel=True, cache=True)
def _mech_cell(n_steps, ics, dirs, alpha, mode, geo, p1, p2, d0):
    n = ics.shape[0]
    acc = np.zeros((n, NACC))
    for k in prange(n):
        _mech_ic(n_steps, ics[k], dirs[k], alpha, mode, geo, p1, p2, d0, acc[k])
    return acc


def _ratio(num, den):
    out = np.full(num.shape, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def summarize(acc, n_steps):
    """Per-IC means, then ensemble mean and SEM over ICs (NaNs excluded)."""
    q = {
        "lambda": acc[:, S_] / acc[:, T_],
        "lambda_rescaled": acc[:, SR_] / acc[:, T_],
        "nu": n_steps / acc[:, T_],
        "lambda_coll": acc[:, S_] / n_steps,
        "curved_frac": acc[:, NC_] / n_steps,
        "log_a_curved": _ratio(acc[:, LAC_], acc[:, NC_]),
        "s_arrival": _ratio(acc[:, SARR_], acc[:, NC_]),
        "half_log_1ms": _ratio(acc[:, HL_], acc[:, NC_]),
        "log_a_flat": _ratio(acc[:, LAF_], acc[:, NF_]),
        "abs_log_a_flat": _ratio(acc[:, ALAF_], acc[:, NF_]),
        "log_z": acc[:, LZ_] / n_steps,
        "log_a_curved_per_coll": acc[:, LAC_] / n_steps,
        "dlogPT_run": _ratio(acc[:, DPT_], acc[:, NRF_]),
        "dlogR_run": _ratio(acc[:, DR_], acc[:, NRF_]),
        "s_start": _ratio(acc[:, S0_], acc[:, NRF_]),
        "s_end": _ratio(acc[:, S1_], acc[:, NRF_]),
        "sv_start": _ratio(acc[:, SV0_], acc[:, NRF_]),
        "sv_end": _ratio(acc[:, SV1_], acc[:, NRF_]),
        "frac_runs_PT_shrank": _ratio(acc[:, NSHR_], acc[:, NRF_]),
        "mean_n_flat_per_run": _ratio(acc[:, NFL_], acc[:, NRF_]),
        "dlogPT_run_noflat": _ratio(acc[:, DPT0_], acc[:, NR0_]),
    }
    mean = {}; sem = {}
    for k, v in q.items():
        v = v[np.isfinite(v)]
        mean[k] = v.mean() if v.size else np.nan
        sem[k] = v.std() / math.sqrt(v.size) if v.size > 1 else np.nan
    return q, mean, sem


def main():
    n_per_chunk = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    n_chunks = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    keys = None
    table_mean = []; table_sem = []; pooled = []; checks = []
    t0 = time.perf_counter()
    for gi, (gname, geo, p1, p2) in enumerate(GEOS):
        for ai in ALPHA_IDX:
            a = float(ALPHA41[ai])
            cell = gi * len(ALPHA41) + ai
            ics = []; seeds = []
            for ch in range(n_chunks):
                seed = 700003 + 1009 * cell + ch       # ablang10 seeds
                ics.append(draw_ics(50_000, geo, p1, p2, a, 0.5, seed)[:n_per_chunk])
                seeds.append(seed)
            ics = np.concatenate(ics)
            for vname in VARIANTS:
                mode = MODES[vname]
                dirs = _draw_dirs(ics.shape[0], 900001 + 97 * cell + 13 * mode)
                acc = _mech_cell(N_STEPS, ics, dirs, a, mode, geo, p1, p2, D0)
                q, mean, sem = summarize(acc, N_STEPS)
                keys = list(mean)
                table_mean.append([mean[k] for k in keys])
                table_sem.append([sem[k] for k in keys])
                pooled.append(acc.sum(axis=0))
                # check against the stored ablang10 per-IC lambda (same ICs)
                ref = []
                for ch in range(n_chunks):
                    f = os.path.join(ABLANG10, f"ablang10_{gname}_a{ai:02d}_c{ch:02d}.npz")
                    ref.append(np.load(f)[f"lam_{vname}"][:n_per_chunk].astype(float))
                ref = np.concatenate(ref)
                lam = q["lambda"]
                corr = np.corrcoef(lam, ref)[0, 1]
                dmean = lam.mean() - ref.mean()
                dsem = np.std(lam - ref) / math.sqrt(lam.size)
                checks.append([corr, dmean, dsem, np.max(np.abs(lam - ref))])
                print(f"{gname} a={a:.2f} {vname:6s} lam={mean['lambda']:.4f}"
                      f"(lam_r={mean['lambda_rescaled']:.4f}) nu={mean['nu']:.4f} "
                      f"lam_coll={mean['lambda_coll']:.4f} "
                      f"log_a_c={mean['log_a_curved']:.3f} s_arr={mean['s_arrival']:.3f} "
                      f"|log_a_f|={mean['abs_log_a_flat']:.1e} "
                      f"dlogPT={mean['dlogPT_run']:+.3f} s:{mean['s_start']:.3f}->{mean['s_end']:.3f} "
                      f"sv:{mean['sv_start']:.3f}->{mean['sv_end']:.3f} "
                      f"shrank={mean['frac_runs_PT_shrank']:.2f} "
                      f"| check vs ablang10: r={corr:.5f} dmean={dmean:+.1e}+-{dsem:.1e} "
                      f"[{time.perf_counter() - t0:.0f}s]", flush=True)
    shape = (len(GEOS), len(ALPHA_IDX), len(VARIANTS))
    np.savez(OUT,
             geometries=np.array([g[0] for g in GEOS]),
             alpha=ALPHA41[ALPHA_IDX], variants=np.array(VARIANTS),
             quantities=np.array(keys),
             mean=np.array(table_mean).reshape(shape + (len(keys),)),
             sem=np.array(table_sem).reshape(shape + (len(keys),)),
             pooled_sums=np.array(pooled).reshape(shape + (NACC,)),
             pooled_names=np.array(NAMES),
             check_vs_ablang10=np.array(checks).reshape(shape + (4,)),
             check_names=np.array(["corr", "dmean", "dmean_sem", "max_abs_diff"]),
             n_ics=n_per_chunk * n_chunks, n_steps=N_STEPS, d0=D0,
             script="compute_mechanism_diagnostics.py")
    print(f"wrote {OUT} ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
