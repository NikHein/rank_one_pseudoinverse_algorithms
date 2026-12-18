"""Relative Penrose error and forward error vs numpy as the row count m grows, for well- and ill-conditioned low-rank matrices."""
import gc
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import numpy.linalg as nla
import matplotlib.pyplot as plt

from algorithms import qb_pinv, direct_pseudoinverse_random
from algorithms import qb_pinv_known_rank, direct_pseudoinverse_random_known_rank
from soto import soto
from qrginv import qrginv
from rsvd import rsvd
from verify_moore_penrose import verify_moore_penrose
from generate_low_rank_matrix import generate_low_rank_matrix

EPS_ALGO = 1e-8
RCOND_REF = 1e-10
SOTO_TOL = 1e-15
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
    ("soto", "soto", "v-"),
    ("rsvd", r"rsvd, $q=r+2$", "x-"),
    ("rsvd_quarter", r"rsvd, $q=\min(m,n)/4$", "+-"),
]
COLORS = {"direct": "C0", "qb": "C1", "qrginv": "C2", "numpy": "C3", "soto": "C4", "rsvd": "C5", "rsvd_quarter": "C6", "direct_known": "C0", "qb_known": "C1"}
METHOD_KEYS = [k for k, _, _ in PLOT_METHODS] + ["direct_known", "qb_known"]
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
    fig.savefig(os.path.join(OUT_DIR, f"{name}.eps"), format="eps", bbox_inches="tight", pad_inches=0.1)
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), format="png", dpi=200, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"  Saved {name}.eps / {name}.png")


def main(n=10000, rank=100, seeds=(42, 123, 456)):
    m_values = np.arange(1000, 10001, 500)
    keys = [f"{k}_errors" for k in RUN_METHODS] + [
        f"{k}_forward_errors" for k in RUN_METHODS if k != "numpy"
    ]

    # run every method over m, for two conditioning regimes, averaged over seeds
    all_results = {}
    for singular_scale, label in [("normal", "normal"), ("big small", "ill-conditioned")]:
        print(f"\n  Condition: {label}")
        all_seed = {k: [] for k in keys}

        for seed in seeds:
            print(f"    seed {seed} ...", flush=True)
            seed_res = {k: [] for k in keys}

            for m in m_values:
                actual_rank = min(rank, min(m, n))
                gc.collect()
                A = generate_low_rank_matrix(m, n, actual_rank, singular_scale, seed=seed)
                Ap_numpy = numpy_pinv(A)
                nrm_ref = nla.norm(Ap_numpy, "fro")
                methods = [
                    ("direct", lambda A, seed=seed: direct_pseudoinverse_random(A, epsilon=EPS_ALGO, seed=seed)),
                    ("qb", lambda A: qb_pinv(A, epsilon=EPS_ALGO)),
                    ("qrginv", lambda A: qrginv(A, tol=RCOND_REF)),
                    ("numpy", lambda A: Ap_numpy),
                    ("soto", lambda A: soto(A, SOTO_TOL)),
                    ("rsvd", lambda A, seed=seed: rsvd(A, actual_rank + 2, tol=RCOND_REF, seed=seed)),
                    ("rsvd_quarter", lambda A, seed=seed: rsvd(A, min(A.shape) // 4, tol=RCOND_REF, seed=seed)),
                    ("direct_known", lambda A, seed=seed: direct_pseudoinverse_random_known_rank(A, actual_rank, epsilon=EPS_ALGO, seed=seed)),
                    ("qb_known", lambda A: qb_pinv_known_rank(A, actual_rank, epsilon=EPS_ALGO)),
                ]
                for key, fn in methods:
                    if key not in RUN_METHODS:
                        continue
                    try:
                        Ap = fn(A)
                        err = verify_moore_penrose(A, Ap)
                        fwd_err = nla.norm(Ap - Ap_numpy, "fro") / nrm_ref
                    except Exception as e:
                        print(f"      {key} failed at m={m}: {e}")
                        err, fwd_err = np.nan, np.nan
                    seed_res[f"{key}_errors"].append(err)
                    if key != "numpy":
                        seed_res[f"{key}_forward_errors"].append(fwd_err)

            for k in keys:
                all_seed[k].append(seed_res[k])

        results = {
            k: [np.nanmean([all_seed[k][si][mi] for si in range(len(seeds))]) for mi in range(len(m_values))]
            for k in keys
        }
        all_results[label] = save_npy(f"penrose_error_n{n}_rank{rank}_{label}", m_values, results)

    # 2x2 figure: Penrose error (top) and forward error (bottom), per regime
    fig, axes = plt.subplots(2, 2, figsize=(5.07, 5.5))
    for idx, (cond, title) in enumerate(
        zip(["normal", "ill-conditioned"], ["Well-conditioned matrices", "Ill-conditioned matrices"])
    ):
        results = all_results[cond]

        ax = axes[0, idx]
        for key, mlabel, marker in PLOT_METHODS:
            if f"{key}_errors" not in results:
                continue
            ax.semilogy(m_values, results[f"{key}_errors"], marker, color=COLORS[key], label=mlabel, linewidth=0.7, markersize=2)
        ax.set_title(title)
        ax.set_xlabel("Matrix Size (n)")
        ax.set_ylabel("Relative Penrose Error")
        ax.grid(True, which="both", linestyle="--", linewidth=0.3)

        ax2 = axes[1, idx]
        for key, mlabel, marker in PLOT_METHODS:
            if key == "numpy" or f"{key}_forward_errors" not in results:
                continue
            ax2.semilogy(m_values, results[f"{key}_forward_errors"], marker, color=COLORS[key], label=mlabel, linewidth=0.7, markersize=2)
        ax2.set_title(title)
        ax2.set_xlabel("Matrix Size (n)")
        ax2.set_ylabel("Relative Forward Error vs numpy")
        ax2.grid(True, which="both", linestyle="--", linewidth=0.3)

    plt.tight_layout(pad=0.5)
    plt.subplots_adjust(hspace=0.4, wspace=0.35, bottom=0.17)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    save_fig(fig, "combined_mp_error")


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"\nDone in {time.time() - t:.1f} s")
