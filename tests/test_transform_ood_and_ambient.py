"""Regression tests for multi-batch transform() space alignment, ambient guards, and opt-in conditional phi_b."""
from types import SimpleNamespace
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import KNeighborsClassifier
import torch

from meniscus import Meniscus
from meniscus._ambient import decontaminate_ambient_spike_slab
from meniscus.model import _extract_aligned_empty_profile


def test_multibatch_transform_ood_and_label_transfer_parity():
    """transform() must score OOD and align queries consistently with B>1 reference space."""
    rng = np.random.default_rng(7)
    N, G = 400, 120
    types = np.array([0] * 100 + [1] * 100 + [2] * 100 + [0] * 50 + [1] * 50)
    batches = np.array([0] * 300 + [1] * 100)
    p = np.full((3, G), 0.01)
    p[0, 0:40] = 5.0
    p[1, 40:80] = 5.0
    p[2, 80:120] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    b_mult = np.ones((2, G))
    b_mult[1] = np.exp(rng.normal(0.0, 0.8, size=G))
    X = sp.csr_matrix(rng.poisson(1000.0 * p[types] * b_mult[batches]).astype(np.float32))

    m = Meniscus(device="cpu", seed=0)
    out = m.fit_transform(X, batch_idx=batches)
    q_b1 = m.transform(X[batches == 1])

    ood_b1 = float(q_b1["ood_distance"].mean())
    assert ood_b1 < 0.15, f"Batch-1 OOD inflated due to unaligned Z_ref_ mismatch: {ood_b1:.3f}"

    # Verify Z_q itself lands in aligned Z_ref_ space (dist to Z_ref_ < 0.15, vs >0.5 on main)
    from meniscus._doublet import gpu_batched_knn
    d_aligned, _ = gpu_batched_knn(torch.tensor(q_b1["Z"]), m.Z_ref_, k=15)
    assert float(d_aligned.mean().item()) < 0.15

    knn = KNeighborsClassifier(n_neighbors=15).fit(out["Z"], types)
    acc_b1 = float((knn.predict(q_b1["Z"]) == types[batches == 1]).mean())
    assert acc_b1 >= 0.95, f"Batch-1 label transfer accuracy dropped to {acc_b1:.3f}"


def test_zero_umi_row_and_batch_absent_lineage_ambient_guards():
    """0-UMI cells must get ambient_fraction == 0.0 and single-lineage batches must not run 2-lineage lysis EM."""
    rng = np.random.default_rng(17)
    N, G = 400, 120
    types = np.array([0] * 150 + [1] * 150 + [0] * 100)
    batches = np.array([0] * 300 + [1] * 100)
    p = np.zeros((2, G))
    p[0, 0:60] = 1.0 / 60.0
    p[1, 60:120] = 1.0 / 60.0
    p_emp = 0.5 * p[0] + 0.5 * p[1]
    X = sp.csr_matrix(rng.poisson(800.0 * p[types] + 80.0 * p_emp[None, :]).astype(np.float32))

    # 1. Batch 1 has only Type 0 (M_present == 1); with empty_profile, p_amb[1] must stay anchored to p_emp
    coo = X.tocoo()
    amb = decontaminate_ambient_spike_slab(
        torch.tensor(coo.row, dtype=torch.int32),
        torch.tensor(coo.col, dtype=torch.int32),
        torch.tensor(coo.data, dtype=torch.float32),
        torch.tensor(types, dtype=torch.long),
        torch.ones(N, dtype=torch.float32),
        torch.tensor(batches, dtype=torch.long),
        torch.tensor(np.asarray(X.sum(axis=1)).ravel(), dtype=torch.float32),
        torch.full((G,), 20.0),
        M=2,
        B=2,
        G=G,
        empty_profile=p_emp * 10000.0,
    )
    assert float(amb["p_amb"][1, 60:120].sum()) >= 0.45

    # 2. 0-UMI row must have exact zero ambient_fraction
    X_z = X[:200].tolil()
    X_z[0, :] = 0.0
    X_z = X_z.tocsr()
    X_z.eliminate_zeros()
    out_z = Meniscus(device="cpu", seed=0).fit_transform(X_z)
    assert float(out_z["ambient_fraction"][0]) == 0.0
    assert out_z["X_clean"][0].nnz == 0


def test_conditional_phi_b_refinement_opt_in():
    """Opt-in refine_phi_conditional=True eliminates DE-driven phi_b inflation while preserving PCR scaling."""
    rng = np.random.default_rng(7)
    N, G = 400, 120
    types = np.array([0] * 100 + [1] * 100 + [0] * 100 + [1] * 100)
    batches = np.array([0] * 200 + [1] * 200)
    p = np.full((2, G), 0.01)
    p[0, 0:45] = 5.0
    p[1, 45:90] = 5.0
    p /= p.sum(axis=1, keepdims=True)
    X_u = rng.poisson(600.0 * p[types[:200]])
    X_p = rng.poisson(600.0 * p[types[200:]]) * 40.0
    X_mix = sp.csr_matrix(np.vstack([X_u, X_p]).astype(np.float32))

    out_default = Meniscus(device="cpu", seed=0).fit_transform(X_mix, batch_idx=batches)
    out_cond = Meniscus(device="cpu", seed=0).fit_transform(X_mix, batch_idx=batches, refine_phi_conditional=True)
    assert out_default["phi_b"][0] > 3.0
    assert out_cond["phi_b"][0] < 1.3, f"Conditional phi_b inflated on Poisson UMI batch: {out_cond['phi_b'][0]}"
    assert out_cond["phi_b"][1] > 20.0, f"Conditional phi_b lost 40x PCR scaling: {out_cond['phi_b'][1]}"


def test_lazy_empty_adata_slicing_parity():
    """_extract_aligned_empty_profile must slice 1<=UMI<=100 rows before copying and align genes."""
    rng = np.random.default_rng(9)
    G = 40
    genes = [f"G{i}" for i in range(G)]
    # 20 empty droplets (1..100 UMI), 5 high-UMI cells (>100), 10 zero-UMI barcodes, plus 5 extra genes in reversed order
    X_rows = np.vstack([
        rng.poisson(1.5, size=(20, G)),
        rng.poisson(20.0, size=(5, G)),
        np.zeros((10, G)),
    ]).astype(np.float32)
    X_emp_csr = sp.hstack([sp.csr_matrix(X_rows[:, ::-1]), sp.csr_matrix((35, 5), dtype=np.float32)], format="csr")

    class GuardedCSR(sp.csr_matrix):
        def tocsr(self, copy=False):
            if self.shape[0] >= 35:
                raise AssertionError("Copied/converted full empty_adata matrix before filtering 1<=UMI<=100 rows")
            return sp.csr_matrix(self).tocsr(copy=copy)

    ad_ref = SimpleNamespace(var_names=np.array(genes))
    ad_emp = SimpleNamespace(
        X=GuardedCSR(X_emp_csr),
        var_names=np.array(list(reversed(genes)) + [f"EXTRA_{i}" for i in range(5)]),
    )
    prof = _extract_aligned_empty_profile(ad_ref, ad_emp)
    expected = X_rows[:20].sum(axis=0).astype(np.float64)
    np.testing.assert_allclose(prof, expected, atol=1e-5)
