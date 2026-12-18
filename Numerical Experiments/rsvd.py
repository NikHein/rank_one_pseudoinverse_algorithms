"""Moore-Penrose inverse via randomized SVD (torch.svd_lowrank, Algorithm 5.1 of Halko et al.)
N. Halko, P. G. Martinsson, J. A. Tropp, Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions, SIAM Review 53 (2) (2011) 217–288.
doi:10.1137/090771806
"""

import torch

torch.set_num_threads(1)


def rsvd(A, q, niter=0, tol=1e-10, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    U, s, V = torch.svd_lowrank(torch.from_numpy(A), q=q, niter=niter)
    U = U.resolve_conj().numpy()
    s = s.numpy()
    V = V.resolve_conj().numpy()

    r = int((s > tol * s[0]).sum())
    return (V[:, :r] / s[:r]) @ U[:, :r].conj().T
