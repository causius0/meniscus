"""Regression tests for phi_b-scaled return_sparse_operator, chunked denoise parity, and bounded k-NN slabs."""
import numpy as np
import scipy.sparse as sp
import torch

from meniscus import Meniscus
from meniscus._denoising import denoise_adaptive_manifold_eb
from meniscus._doublet import gpu_batched_knn


def test_return_sparse_operator_applies_phi_b_scaling():
    """return_sparse_operator=True must return 1/phi_b-scaled molecule depths matching dense denoise()."""
    rng = np.random.default_rng(77)
    N, G = 400, 150
    p = np.full((2, G), 0.1)
    p[0, :40] = 4.0
    p[1, 40:80] = 4.0
    p /= p.sum(axis=1, keepdims=True)
    types = rng.integers(0, 2, size=N)
    batches = np.array(["umi"] * 200 + ["pcr"] * 200)
    X_u = rng.poisson(600.0 * p[types[:200]])
    X_p = rng.poisson(600.0 * p[types[200:]]) * 40.0
    X = sp.csr_matrix(np.vstack([X_u, X_p]).astype(np.float32))

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X, batch_idx=batches)
    phi_pcr = m.phi_b_[m.batch_label_map_["pcr"]]
    phi_umi = m.phi_b_[m.batch_label_map_["umi"]]
    assert phi_pcr > 20.0

    P_2, L_op = m.denoise(X, batch_idx=batches, return_sparse_operator=True)
    raw_row_sums = np.asarray(X.sum(axis=1)).ravel()
    # L_op must be scaled by 1/phi_b (PCR batch ~600, NOT raw ~24,000!)
    assert float(np.median(L_op[200:])) < 2000.0, f"L_op was not scaled by 1/phi_b: {np.median(L_op[200:]):.1f}"
    phi_cell = np.array([phi_umi] * 200 + [phi_pcr] * 200, dtype=np.float64)
    np.testing.assert_allclose(L_op, raw_row_sums / phi_cell, rtol=1e-5, atol=1e-4)

    # Reconstructing EB denoised counts from (P_2, L_op) must match denoise() identically
    X_eff = sp.diags(1.0 / phi_cell) @ X
    L_safe = np.maximum(L_op.astype(np.float64), 1.0)
    L_nbr = np.maximum(P_2 @ L_safe, 1.0)
    mu_prior = ((P_2 @ X_eff).toarray().astype(np.float64) / L_nbr[:, None]) * L_safe[:, None]
    th = np.maximum(m.theta_full_.astype(np.float64), 1.0)[None, :]
    mu_from_op = ((mu_prior * (th + X_eff.toarray()) / (th + mu_prior)) * phi_cell[:, None]).astype(np.float32)
    mu_dense = m.denoise(X, batch_idx=batches)
    np.testing.assert_allclose(mu_from_op, mu_dense, rtol=1e-6, atol=1e-5)


def test_chunked_denoise_multi_chunk_exact_parity():
    """Chunked denoise (>2048 cells) must match unchunked Gamma-Poisson EB formula to float32 precision."""
    rng = np.random.default_rng(19)
    N, G = 2300, 40
    types = rng.integers(0, 3, size=N)
    p = np.full((3, G), 0.1)
    p[0, :10] = 4.0
    p[1, 10:20] = 4.0
    p[2, 20:30] = 4.0
    p /= p.sum(axis=1, keepdims=True)
    X = sp.csr_matrix(rng.poisson(120.0 * p[types]).astype(np.float32))
    Z = rng.normal(size=(N, 4)).astype(np.float32)
    Z[types == 0, 0] += 3.0
    Z[types == 1, 1] += 3.0
    Z[types == 2, 2] += 3.0
    theta_g = np.full(G, 10.0, dtype=np.float32)
    b = np.zeros(N, dtype=np.int64)
    phi = np.array([2.5], dtype=np.float32)

    P_2, L_op = denoise_adaptive_manifold_eb(X, Z, theta_g, b, torch.device("cpu"), phi_b=phi, return_sparse_operator=True)
    mu_chunked = denoise_adaptive_manifold_eb(X, Z, theta_g, b, torch.device("cpu"), phi_b=phi, return_sparse_operator=False)

    X_eff = sp.diags(1.0 / np.full(N, 2.5)) @ X
    L_safe = np.maximum(L_op.astype(np.float64), 1.0)
    L_nbr = np.maximum(P_2 @ L_safe, 1.0)
    mu_prior = ((P_2 @ X_eff).toarray().astype(np.float64) / L_nbr[:, None]) * L_safe[:, None]
    mu_ref = ((mu_prior * (10.0 + X_eff.toarray()) / (10.0 + mu_prior)) * 2.5).astype(np.float32)
    np.testing.assert_allclose(mu_chunked, mu_ref, rtol=1e-6, atol=1e-6)


def test_gpu_batched_knn_caps_slab_size_for_large_ref():
    """gpu_batched_knn must dynamically cap slab size when Nr is large to prevent OOM."""
    # Use a lazy-slice reference proxy or monkeypatch torch.topk call count to verify chunking for Nr > 31,250
    Nr = 40_000
    Nq = 128
    rng = np.random.default_rng(5)
    X_q = torch.tensor(rng.normal(size=(Nq, 3)).astype(np.float32))
    X_r = torch.tensor(rng.normal(size=(Nr, 3)).astype(np.float32))

    # For Nr=40,000 and Nq=2,000, eff_batch = 64_000_000 // 40_000 = 1,600 < 2,048 (must invoke >=2 slabs)
    X_q2 = torch.tensor(rng.normal(size=(2000, 3)).astype(np.float32))
    orig_topk = torch.topk
    slab_rows = []

    def spy_topk(inp, *args, **kwargs):
        slab_rows.append(inp.shape[0])
        return orig_topk(inp, *args, **kwargs)

    torch.topk = spy_topk
    try:
        d, idx = gpu_batched_knn(X_q2, X_r, k=5, batch_size=2048)
    finally:
        torch.topk = orig_topk

    assert max(slab_rows) <= 1600, f"Expected dynamic slab cap <= 1600 for Nr={Nr}, got {slab_rows}"
    assert d.shape == (2000, 5) and idx.shape == (2000, 5)
    # Exact parity check on first 128 queries
    d_ref = torch.cdist(X_q2[:Nq], X_r).topk(5, dim=1, largest=False).values
    torch.testing.assert_close(d[:Nq], d_ref, rtol=1e-4, atol=1e-4)
