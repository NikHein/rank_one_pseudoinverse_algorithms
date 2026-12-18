"""CPU time of every method for n/2 x n matrices of 5% and 10% rank as n grows."""

import gc
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import matplotlib.pyplot as plt

from algorithms import qb_pinv, direct_pseudoinverse_random
from algorithms import qb_pinv_known_rank, direct_pseudoinverse_random_known_rank
from qrginv import qrginv
from rsvd import rsvd
from generate_low_rank_matrix import generate_low_rank_matrix

EPS_ALGO = 1e-8
RCOND_REF = 1e-10
N_TRIALS = 3
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "figure.titlesize": 9,
        "text.latex.preamble": r"\usepackage{amsmath}",
    }
)

PLOT_METHODS = [
    ("direct", "Algorithm I", "s-"),
    ("qb", "Algorithm II", "o-"),
    ("qrginv", "qrginv", "d-"),
    ("numpy", r"\texttt{numpy} pinv", "^-"),
    ("rsvd", r"rsvd, $q=r+2$", "x-"),
    ("rsvd_quarter", r"rsvd, $q=\min(m,n)/4$", "+-"),
    ("direct_known", "Algorithm I, known rank", "s--"),
    ("qb_known", "Algorithm II, known rank", "o--"),
]
COLORS = {"direct": "C0", "qb": "C1", "qrginv": "C2", "numpy": "C3", "soto": "C4", "rsvd": "C5", "rsvd_quarter": "C6", "direct_known": "C0", "qb_known": "C1"}
METHOD_KEYS = [k for k, _, _ in PLOT_METHODS]
RUN_METHODS = METHOD_KEYS


def numpy_pinv(A):
    return np.linalg.pinv(A, rcond=RCOND_REF)


def save_npy(filename_base, x_data, y_dict):
    path = os.path.join(OUT_DIR, f"{filename_base}.npy")
    data = np.load(path, allow_pickle=True).item() if os.path.exists(path) else {}
    data["x_data"] = x_data
    data.update(y_dict)
    np.save(path, data)
    print(f"  Saved {filename_base}.npy")
    return data


def save_fig(fig, name):
    fig.savefig(
        os.path.join(OUT_DIR, f"{name}.eps"),
        format="eps",
        bbox_inches="tight",
        pad_inches=0.1,
    )
    fig.savefig(
        os.path.join(OUT_DIR, f"{name}.png"),
        format="png",
        dpi=200,
        bbox_inches="tight",
        pad_inches=0.1,
    )
    plt.close(fig)
    print(f"  Saved {name}.eps / {name}.png")


def _time_call(fn, A):
    gc.collect()
    t0 = time.process_time()
    fn(A)
    return time.process_time() - t0


def main():
    n_values = np.arange(1000, 20001, 1000)
    titles = ["Relative matrix rank = 5\\%", "Relative matrix rank = 10\\%"]

    fig_t, axes_t = plt.subplots(1, 2, figsize=(5.07, 3.1))

    for idx, rank_percent in enumerate([5, 10]):
        print(f"\n  Rank {rank_percent}%")
        times = {k: [] for k in RUN_METHODS}

        # time every method for each matrix size
        for n in n_values:
            m = n // 2
            actual_rank = max(1, int(round(min(m, n) * rank_percent / 100.0)))
            print(f"    {m}x{n}  rank={actual_rank}", flush=True)

            trial_t = {k: [] for k in RUN_METHODS}
            gc.collect()

            for trial in range(N_TRIALS):
                A = generate_low_rank_matrix(m, n, actual_rank, "normal", seed=trial)
                methods = [
                    (
                        "direct",
                        lambda A, trial=trial: direct_pseudoinverse_random(
                            A, epsilon=EPS_ALGO, seed=trial
                        ),
                    ),
                    ("qb", lambda A: qb_pinv(A, epsilon=EPS_ALGO)),
                    ("qrginv", lambda A: qrginv(A, tol=RCOND_REF)),
                    ("numpy", numpy_pinv),
                    ("rsvd", lambda A, trial=trial: rsvd(A, actual_rank + 2, tol=RCOND_REF, seed=trial)),
                    ("rsvd_quarter", lambda A, trial=trial: rsvd(A, min(A.shape) // 4, tol=RCOND_REF, seed=trial)),
                    ("direct_known", lambda A, trial=trial: direct_pseudoinverse_random_known_rank(A, actual_rank, epsilon=EPS_ALGO, seed=trial)),
                    ("qb_known", lambda A: qb_pinv_known_rank(A, actual_rank, epsilon=EPS_ALGO)),
                ]
                for key, fn in methods:
                    if key not in RUN_METHODS:
                        continue
                    try:
                        dt = _time_call(fn, A)
                    except Exception as e:
                        print(f"      {key} failed: {e}")
                        dt = np.nan
                    trial_t[key].append(dt)

            for k in RUN_METHODS:
                times[k].append(np.nanmean(trial_t[k]))

        data = save_npy(
            f"runtime_rectangular_rank{rank_percent}pct",
            n_values,
            {f"{k}_times": v for k, v in times.items()},
        )

        ax = axes_t[idx]
        for key, mlabel, marker in PLOT_METHODS:
            if f"{key}_times" not in data:
                continue
            face = "white" if key.endswith("_known") else COLORS[key]
            ax.semilogy(n_values, data[f"{key}_times"], marker, color=COLORS[key], markerfacecolor=face, label=mlabel, linewidth=0.7, markersize=2)
        ax.set_title(titles[idx])
        ax.set_xlabel("Matrix Size (n)")
        ax.set_ylabel("CPU Time (second)")
        ax.grid(True, which="both", linestyle="--", linewidth=0.3)

    fig_t.tight_layout(pad=0.5)
    fig_t.subplots_adjust(wspace=0.35, bottom=0.33)
    handles, labels = axes_t[0].get_legend_handles_labels()
    fig_t.legend(handles, labels, loc="lower center", ncol=3)
    save_fig(fig_t, "combined_runtime_rect")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"\nDone in {time.time() - t:.1f} s")
