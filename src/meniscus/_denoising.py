"""Adaptive-manifold Gamma-Poisson conjugate Empirical-Bayes count denoiser."""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
import torch

from ._doublet import gpu_batched_knn


def denoise_adaptive_manifold_eb(
    X_csr: sp.csr_matrix,
    Z_emb: np.ndarray,
    theta_g: np.ndarray,
    batch_idx: np.ndarray,
    device: torch.device,
    phi_b: np.ndarray | None = None,
    return_sparse_operator: bool = False,
) -> np.ndarray | tuple[sp.csr_matrix, np.ndarray]:
    """Compute local-manifold Gamma-Poisson conjugate Empirical-Bayes denoised expression rates.

    Uses strictly the cell's adaptive two-step manifold neighborhood X_nbr / L_nbr as the
    empirical-Bayes prior rate (never shrinking toward the mixed global batch bulk, which
    prevents leaking cross-lineage or cross-species expression onto non-expressed genes).
    """
    N, G = X_csr.shape
    if Z_emb.shape[0] != N:
        raise ValueError(f"Z length ({Z_emb.shape[0]}) does not match X n_obs ({N})")
    Z_t = torch.as_tensor(Z_emb, dtype=torch.float32, device=device)
    k_den = max(min(15, N), min(50, int(round(math.sqrt(N) * 0.35))))
    dists, nbrs = gpu_batched_knn(Z_t, Z_t, k=k_den)
    sig_col = min(k_den - 1, max(4, k_den // 3))
    sig = dists[:, sig_col : sig_col + 1].clamp(min=1e-4)
    W = torch.exp(-0.5 * (dists / sig) ** 2)
    W = W / W.sum(dim=1, keepdim=True)

    rows_k = np.repeat(np.arange(N, dtype=np.int32), k_den)
    cols_k = nbrs.detach().cpu().numpy().astype(np.int32).ravel()
    vals_k = W.detach().cpu().numpy().astype(np.float32).ravel()
    P_1 = sp.csr_matrix((vals_k, (rows_k, cols_k)), shape=(N, N), dtype=np.float32)
    P_2 = P_1 @ P_1

    if phi_b is not None:
        phi_cell = np.maximum(phi_b[batch_idx].astype(np.float64), 1.0)
        X_eff_csr = sp.diags(1.0 / phi_cell) @ X_csr
    else:
        phi_cell = np.ones(N, dtype=np.float64)
        X_eff_csr = X_csr

    L = np.asarray(X_eff_csr.sum(axis=1)).ravel().astype(np.float64)

    if return_sparse_operator:
        return P_2, L.astype(np.float32)

    L_safe = np.maximum(L, 1.0)
    L_nbr = np.maximum(P_2 @ L_safe, 1.0)

    # Strictly local manifold prior rate (zero global batch-bulk shrinkage!), row-chunked to bound peak RAM
    th = np.maximum(theta_g.astype(np.float64), 1.0)[None, :]
    mu_eb = np.empty((N, G), dtype=np.float32)
    chunk_rows = 2048
    for s0 in range(0, N, chunk_rows):
        e0 = min(N, s0 + chunk_rows)
        X_nbr_c = (P_2[s0:e0] @ X_eff_csr).toarray().astype(np.float64)
        X_arr_c = X_eff_csr[s0:e0].toarray().astype(np.float64)
        p_prior_c = X_nbr_c / L_nbr[s0:e0, None]
        mu_prior_c = p_prior_c * L_safe[s0:e0, None]
        mu_eb[s0:e0] = ((mu_prior_c * (th + X_arr_c) / (th + mu_prior_c)) * phi_cell[s0:e0, None]).astype(np.float32)
    return mu_eb
