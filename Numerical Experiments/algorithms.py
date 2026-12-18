"""Proposed Algorithms I and II from this paper"""

import numpy as np


def qb_decomposition(A, epsilon=1e-12):
    m, n = A.shape
    Q = np.zeros((n, m), dtype=A.dtype)
    B = np.zeros((n, n), dtype=A.dtype)
    k = 0
    j = 0
    while j < n:
        q_bar = A[:, j].copy()

        proj = Q[:k].conj() @ q_bar
        q_bar = q_bar - proj @ Q[:k]
        proj = Q[:k].conj() @ q_bar
        q_bar = q_bar - proj @ Q[:k]

        q_bar_norm = np.linalg.norm(q_bar)

        if q_bar_norm > epsilon * np.linalg.norm(A[:, j]):
            Q[k] = q_bar / q_bar_norm
            B[k, k:] = Q[k].conj() @ A[:, k:]
            k += 1
        j += 1

    return Q[:k].T, B[:k]


def qb_decomposition_known_rank(A, r, epsilon=1e-12):
    m, n = A.shape
    Q = np.zeros((r, m), dtype=A.dtype)
    B = np.zeros((r, n), dtype=A.dtype)
    k = 0
    j = 0
    while k < r:
        q_bar = A[:, j].copy()

        proj = Q[:k].conj() @ q_bar
        q_bar = q_bar - proj @ Q[:k]
        proj = Q[:k].conj() @ q_bar
        q_bar = q_bar - proj @ Q[:k]

        q_bar_norm = np.linalg.norm(q_bar)

        if q_bar_norm > epsilon * np.linalg.norm(A[:, j]):
            Q[k] = q_bar / q_bar_norm
            B[k, k:] = Q[k].conj() @ A[:, k:]
            k += 1
        j += 1

    return Q.T, B


def pseudo_inverse_matrix(A, epsilon=1e-12):
    m, n = A.shape
    B = np.zeros((m, n), dtype=A.dtype)
    Avec = np.zeros((m, m), dtype=A.dtype)
    r = 0
    j = 0
    while j < m:
        col_j = A[j, :]
        if r > 0:
            proj = B[:r].conj() @ col_j
            b_bar = col_j - proj @ B[:r]
            proj2 = B[:r].conj() @ b_bar
            b_bar = b_bar - proj2 @ B[:r]
        else:
            proj = None
            b_bar = col_j.copy()

        b_bar_norm = np.linalg.norm(b_bar)

        if b_bar_norm > epsilon * np.linalg.norm(col_j):
            B[r] = b_bar / b_bar_norm

            a_j = np.zeros(m, dtype=A.dtype)
            a_j[j] = 1.0
            if r > 0:
                a_j = a_j - proj @ Avec[:r]
            Avec[r] = a_j / b_bar_norm
            r += 1

        j += 1

    A_plus = B[:r].conj().T @ Avec[:r]
    return A_plus


def qb_pinv(A, epsilon=1e-6):
    m, n = A.shape
    transposed = n > m
    A_work = A.T if transposed else A
    Q, B = qb_decomposition(A_work, epsilon=epsilon)
    B_inv = pseudo_inverse_matrix(B, epsilon=epsilon)
    result = B_inv @ Q.conj().T
    return result.T if transposed else result


def qb_pinv_known_rank(A, r, epsilon=1e-6):
    m, n = A.shape
    transposed = n > m
    A_work = A.T if transposed else A
    Q, B = qb_decomposition_known_rank(A_work, r, epsilon=epsilon)
    B_inv = pseudo_inverse_matrix(B, epsilon=epsilon)
    result = B_inv @ Q.conj().T
    return result.T if transposed else result


def fisher_yates(n, seed=None):
    rng = np.random.default_rng(seed)
    return rng.permutation(n)


def direct_pseudoinverse_random(A, epsilon=1e-8, seed=None):
    m, n = A.shape
    if n > m:
        A = np.copy(A).T
        m, n = A.shape
        transpose = True
    else:
        transpose = False

    col_order = fisher_yates(n, seed=seed)
    row_order = fisher_yates(m, seed=seed + 1 if seed is not None else None)

    Q = np.zeros((n, m), dtype=A.dtype)
    rank = 0
    for col_idx in col_order:
        col_j = A[:, col_idx]
        q_bar = col_j.copy()
        if rank > 0:
            proj = Q[:rank].conj() @ col_j
            q_bar = q_bar - proj @ Q[:rank]
            proj = Q[:rank].conj() @ q_bar
            q_bar = q_bar - proj @ Q[:rank]
        q_bar_norm = np.linalg.norm(q_bar)
        if q_bar_norm > epsilon * np.linalg.norm(col_j):
            Q[rank] = q_bar / q_bar_norm
            rank += 1

    r = rank
    Qr = Q[:r]

    P = np.zeros((r, n), dtype=A.dtype)
    R = np.zeros((r, m), dtype=A.dtype)
    k = 0
    for row_idx in row_order:
        if k >= r:
            break
        row_j = A[row_idx, :]
        if k > 0:
            proj_row = P[:k].conj() @ row_j
            p_bar = row_j - proj_row @ P[:k]
            proj_pbar = P[:k].conj() @ p_bar
            p_bar = p_bar - proj_pbar @ P[:k]
        else:
            proj_row = None
            p_bar = row_j.copy()
        p_bar_norm = np.linalg.norm(p_bar)
        if p_bar_norm > epsilon * np.linalg.norm(row_j):
            e_j = np.zeros(m, dtype=A.dtype)
            e_j[row_idx] = 1.0
            r_bar = e_j if k == 0 else e_j - proj_row @ R[:k]
            R[k] = r_bar / p_bar_norm
            P[k] = p_bar / p_bar_norm
            k += 1

    if k == 0:
        A_plus = np.zeros((n, m), dtype=A.dtype)
        return A_plus.T if transpose else A_plus

    Pk = P[:k]
    Rk = R[:k]
    A_plus = Pk.conj().T @ ((Rk @ Qr.T) @ Qr.conj())
    return A_plus.T if transpose else A_plus


def direct_pseudoinverse_random_known_rank(A, r, epsilon=1e-8, seed=None):
    m, n = A.shape
    if n > m:
        A = np.copy(A).T
        m, n = A.shape
        transpose = True
    else:
        transpose = False

    col_order = fisher_yates(n, seed=seed)
    row_order = fisher_yates(m, seed=seed + 1 if seed is not None else None)

    Q = np.zeros((r, m), dtype=A.dtype)
    k = 0
    l = 0
    while k < r:
        col_j = A[:, col_order[l]]
        q_bar = col_j.copy()
        if k > 0:
            proj = Q[:k].conj() @ col_j
            q_bar = q_bar - proj @ Q[:k]
            proj = Q[:k].conj() @ q_bar
            q_bar = q_bar - proj @ Q[:k]
        q_bar_norm = np.linalg.norm(q_bar)
        if q_bar_norm > epsilon * np.linalg.norm(col_j):
            Q[k] = q_bar / q_bar_norm
            k += 1
        l += 1

    P = np.zeros((r, n), dtype=A.dtype)
    R = np.zeros((r, m), dtype=A.dtype)
    k = 0
    l = 0
    while k < r:
        row_idx = row_order[l]
        row_j = A[row_idx, :]
        if k > 0:
            proj_row = P[:k].conj() @ row_j
            p_bar = row_j - proj_row @ P[:k]
            proj_pbar = P[:k].conj() @ p_bar
            p_bar = p_bar - proj_pbar @ P[:k]
        else:
            proj_row = None
            p_bar = row_j.copy()
        p_bar_norm = np.linalg.norm(p_bar)
        if p_bar_norm > epsilon * np.linalg.norm(row_j):
            e_j = np.zeros(m, dtype=A.dtype)
            e_j[row_idx] = 1.0
            r_bar = e_j if k == 0 else e_j - proj_row @ R[:k]
            R[k] = r_bar / p_bar_norm
            P[k] = p_bar / p_bar_norm
            k += 1
        l += 1

    A_plus = P.conj().T @ ((R @ Q.T) @ Q.conj())
    return A_plus.T if transpose else A_plus
