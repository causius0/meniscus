"""Public Meniscus v0.5.0 estimator supporting both AnnData and scipy.sparse inputs."""
from __future__ import annotations

import math
from typing import Any
import numpy as np
import scipy.sparse as sp
import torch

from ._spectral import (
    resolve_device,
    csr_to_coo_tensors,
    estimate_batch_pcr_factor,
    anscombe_nb_svd,
    project_anscombe_nb_frozen,
    estimate_conditional_eb_dispersion_from_clusters,
)
from ._ambient import decontaminate_ambient_spike_slab
from ._doublet import score_doublets_nb_pu, gpu_batched_knn
from ._alignment import fast_kmeans_anchors, batch_unique_safe_align
from ._denoising import denoise_adaptive_manifold_eb


def _is_anndata(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "var") and hasattr(obj, "obsm")


def _to_clean_csr(X: Any) -> sp.csr_matrix:
    if sp.issparse(X):
        X_csr = X.tocsr().astype(np.float32, copy=True)
        X_csr.sum_duplicates()
    else:
        arr = np.asarray(X, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input count matrix contains NaN or infinite values.")
        X_csr = sp.csr_matrix(arr)
    if X_csr.nnz > 0 and not np.all(np.isfinite(X_csr.data)):
        raise ValueError("Input count matrix contains NaN or infinite values.")
    if X_csr.nnz > 0 and float(X_csr.data.min()) < 0.0:
        raise ValueError("Input count matrix contains negative values; raw non-negative counts are required.")
    X_csr.eliminate_zeros()
    return X_csr


def _normalize_batch_idx(batch_idx: Any, n_obs: int, return_map: bool = False):
    """Validate and canonically remap batch labels to contiguous 0..B-1 int64 codes."""
    if batch_idx is None:
        codes = np.zeros(n_obs, dtype=np.int64)
        return (codes, None) if return_map else codes
    arr = np.asarray(batch_idx)
    if arr.ndim != 1 or arr.shape[0] != n_obs:
        raise ValueError(f"batch_idx must be 1-D of length {n_obs}, got shape {arr.shape}")
    if np.issubdtype(arr.dtype, np.floating):
        raise ValueError("batch_idx must contain integer or string/categorical labels, not floats.")
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size > 0 and int(arr.min()) < 0:
            raise ValueError("batch_idx cannot contain negative integers.")
        uniq, inv = np.unique(arr, return_inverse=True)
        lmap = {int(u): i for i, u in enumerate(uniq)}
        return (inv.astype(np.int64), lmap) if return_map else inv.astype(np.int64)
    uniq, inv = np.unique(arr.astype(str), return_inverse=True)
    lmap = {str(u): i for i, u in enumerate(uniq)}
    return (inv.astype(np.int64), lmap) if return_map else inv.astype(np.int64)


def _extract_aligned_empty_profile(adata: Any, empty_adata: Any) -> np.ndarray:
    """Extract empty-droplet gene sums strictly aligned to adata.var_names."""
    ref_genes = np.asarray(adata.var_names, dtype=str)
    emp_genes = np.asarray(empty_adata.var_names, dtype=str)
    if len(np.unique(emp_genes)) != len(emp_genes):
        raise ValueError("empty_adata.var_names contains duplicate gene names; call var_names_make_unique() first.")
    emp_index = {g: i for i, g in enumerate(emp_genes)}
    missing = [g for g in ref_genes if g not in emp_index]
    if missing:
        raise ValueError(
            f"empty_adata is missing {len(missing)} genes present in adata.var_names (e.g. {missing[:5]})."
        )
    col_order = np.array([emp_index[g] for g in ref_genes], dtype=np.int64)
    X_in = empty_adata.X
    if sp.issparse(X_in):
        if not isinstance(X_in, (sp.csr_matrix, sp.csc_matrix)):
            X_in = X_in.tocsr()
        data = np.asarray(X_in.data)
        if data.size > 0 and not np.all(np.isfinite(data)):
            raise ValueError("Input count matrix contains NaN or infinite values.")
        if data.size > 0 and float(data.min()) < 0.0:
            raise ValueError("Input count matrix contains negative values; raw non-negative counts are required.")
        rt = np.asarray(X_in.sum(axis=1)).ravel()
        em = (rt > 0) & (rt <= 100)
        X_emp = _to_clean_csr(X_in[em] if np.any(em) else X_in)
    else:
        arr = np.asarray(X_in, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input count matrix contains NaN or infinite values.")
        if arr.size > 0 and float(arr.min()) < 0.0:
            raise ValueError("Input count matrix contains negative values; raw non-negative counts are required.")
        rt = arr.sum(axis=1)
        em = (rt > 0) & (rt <= 100)
        X_emp = _to_clean_csr(arr[em] if np.any(em) else arr)
    raw_sum = np.asarray(X_emp.sum(axis=0)).ravel().astype(np.float64)
    return raw_sum[col_order]


class Meniscus:
    """Unified count-physics preprocessing for single-cell RNA-seq with zero-tuning defaults.

    Jointly estimates from a raw sparse count matrix (with optional batch covariates
    and optional empty-droplet background profile):
      - Ambient RNA decontamination (cleaned sparse counts and per-cell ambient fraction),
      - Doublet posterior probabilities and batch doublet prevalence,
      - Conditional Empirical-Bayes gene dispersion and variance-stabilized count denoising,
      - Batch-aware low-dimensional latent representation with zero-drift online
        ``transform(adata_new)``.
    """

    def __init__(self, device: str | torch.device = "auto", seed: int = 0):
        self.device = resolve_device(device)
        self.seed = int(seed)
        self.fitted_ = False

    def fit_transform(
        self,
        data: Any,
        batch_key: str | None = None,
        batch_idx: Any | None = None,
        layer: str | None = None,
        empty_profile: np.ndarray | None = None,
        empty_adata: Any | None = None,
        copy: bool = False,
    ) -> Any:
        """Fit Meniscus on raw UMI/read counts and return the processed object."""
        is_ad = _is_anndata(data)
        if is_ad:
            adata = data.copy() if copy else data
            X_in = adata.layers[layer] if layer is not None else adata.X
            X_full = _to_clean_csr(X_in)
            if batch_idx is None and batch_key is not None:
                if batch_key not in adata.obs.columns:
                    raise KeyError(f"batch_key '{batch_key}' not found in adata.obs")
                batch_idx_np, batch_lmap = _normalize_batch_idx(adata.obs[batch_key].astype(str).to_numpy(), X_full.shape[0], return_map=True)
            else:
                batch_idx_np, batch_lmap = _normalize_batch_idx(batch_idx, X_full.shape[0], return_map=True)

            if empty_profile is None and empty_adata is not None:
                empty_profile = _extract_aligned_empty_profile(adata, empty_adata)
        else:
            adata = None
            X_full = _to_clean_csr(data)
            batch_idx_np, batch_lmap = _normalize_batch_idx(batch_idx, X_full.shape[0], return_map=True)

        N_full, G_full = X_full.shape
        if N_full == 0 or G_full == 0:
            raise ValueError(f"Input count matrix must be non-empty, got shape {(N_full, G_full)}")

        gene_sum = np.asarray(X_full.sum(axis=0)).ravel()
        active_genes = gene_sum > 0
        if not np.any(active_genes):
            raise ValueError("Input count matrix contains only zeros.")
        X_csr = X_full[:, active_genes].tocsr()
        G_act = X_csr.shape[1]

        B = int(batch_idx_np.max()) + 1
        ep_act = None
        if empty_profile is not None:
            ep_arr = np.asarray(empty_profile, dtype=np.float64)
            if not np.all(np.isfinite(ep_arr)) or float(ep_arr.min()) < 0.0:
                raise ValueError("empty_profile must contain finite non-negative values.")
            if ep_arr.ndim == 1:
                if ep_arr.shape[0] != G_full:
                    raise ValueError(f"empty_profile length ({ep_arr.shape[0]}) != n_vars ({G_full})")
                ep_act = ep_arr[active_genes]
            elif ep_arr.ndim == 2:
                if ep_arr.shape != (B, G_full):
                    raise ValueError(f"2-D empty_profile must have shape ({B}, {G_full}), got {ep_arr.shape}")
                ep_act = ep_arr[:, active_genes]
            else:
                raise ValueError(f"empty_profile must be 1-D or 2-D, got {ep_arr.ndim}-D")

        device = self.device
        row, col, val_raw = csr_to_coo_tensors(X_csr, device)
        b_idx = torch.as_tensor(batch_idx_np, dtype=torch.long, device=device)

        # 1. Per-batch physical PCR amplification factor phi_b >= 1.0
        phi_b = estimate_batch_pcr_factor(row, col, val_raw, b_idx, B, N_full, G_act)
        val_eff = val_raw / phi_b[b_idx[row.long()]]

        # 2. Pass 1: Fast Anscombe-NB SVD -> aligned micro-states -> conditional EB NB dispersion theta_g
        th_init = torch.full((G_act,), 10.0, dtype=torch.float32, device=device)
        p1 = anscombe_nb_svd(row, col, val_eff, b_idx, B, N_full, G_act, th_init, compute_null=False, K_fixed=30, seed=self.seed)
        L_eff = p1["L"]
        M_micro = max(2, min(48, int(round(math.sqrt(N_full) * 0.5))))
        Z_for_theta = (
            batch_unique_safe_align(p1["Z"], b_idx, torch.ones(N_full, device=device), B, n_rounds=3, seed=self.seed)
            if B > 1
            else p1["Z"]
        )
        state_idx = fast_kmeans_anchors(Z_for_theta, M_micro, seed=self.seed)
        M = int(state_idx.max().item()) + 1
        theta_g = estimate_conditional_eb_dispersion_from_clusters(
            row, col, val_eff, state_idx, b_idx, L_eff, M, B, G_act
        )
        del p1, Z_for_theta

        # 3. Pass 2: Globally centered Anscombe-NB SVD with exact post-selection 3-draw exact NB null -> K*
        spec_raw = anscombe_nb_svd(
            row, col, val_eff, b_idx, B, N_full, G_act, theta_g, compute_null=True, K_fixed=None, seed=self.seed
        )
        K_star = spec_raw["K_star"]
        K_raw = spec_raw["K_raw"]

        # 4. Count-physics concave fixed-point Bayes PU Doublet Detection on frozen Anscombe-NB basis
        dbl = score_doublets_nb_pu(row, col, val_eff, spec_raw, b_idx, B, G_act, seed=self.seed)
        doublet_prob = dbl["doublet_prob"]
        singlet_w = (1.0 - doublet_prob).clamp(min=0.05)

        # 5. Deterministic JSD-Merged Lineage Spike-and-Slab Sparse Ambient Decontamination
        Z_for_amb = (
            batch_unique_safe_align(spec_raw["Z"], b_idx, singlet_w, B, n_rounds=3, seed=self.seed)
            if B > 1
            else spec_raw["Z"]
        )
        state_amb = fast_kmeans_anchors(Z_for_amb, M_micro, seed=self.seed)
        M_amb = int(state_amb.max().item()) + 1
        amb = decontaminate_ambient_spike_slab(
            row, col, val_eff, state_amb, singlet_w, b_idx, L_eff, theta_g, M_amb, B, G_act,
            empty_profile=ep_act, phi_b=phi_b, n_em=6,
        )
        del Z_for_amb
        x_cell_eff = amb["x_cell_nz"]
        rho_i = (amb["a"] / (amb["a"] + amb["s"]).clamp(min=1e-8)).detach().cpu().numpy()


        # 7. Exact Block-Coordinate Z_orig Ridge-Intercept Cross-Batch Alignment (weighted by singlet_w)
        Z_final = (
            batch_unique_safe_align(spec_raw["Z"], b_idx, singlet_w, B, n_rounds=10, seed=self.seed)
            if B > 1
            else spec_raw["Z"]
        )

        # Map cleaned sparse counts & theta back to full G_full dimensions
        active_idx = np.flatnonzero(active_genes)
        x_cell_orig = (x_cell_eff * phi_b[b_idx[row.long()]]).detach().cpu().numpy()
        col_full = active_idx[col.cpu().numpy()]
        X_clean = sp.csr_matrix(
            (x_cell_orig, (row.cpu().numpy(), col_full)),
            shape=(N_full, G_full),
            dtype=np.float32,
        )
        X_clean.eliminate_zeros()

        theta_full = np.full(G_full, float(torch.median(theta_g).item()), dtype=np.float32)
        theta_full[active_genes] = theta_g.detach().cpu().numpy()

        # Freeze reference state for exact zero-drift online transform(X_new)
        self.spec_state_ = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in spec_raw.items()}
        self.active_genes_ = active_genes
        self.n_vars_full_ = G_full
        self.var_names_ = np.asarray(adata.var_names, dtype=str) if is_ad else None
        self.theta_g_ = theta_g.detach()
        self.theta_full_ = theta_full
        self.phi_b_ = phi_b.detach().cpu().numpy().astype(np.float32)
        self.p_amb_ = amb["p_amb"].detach()
        self.K_star_ = K_star
        self.K_raw_ = K_raw
        self.M_lin_ = amb["M_lin"]
        self.Z_ref_ = Z_final.detach()
        self.batch_idx_fit_ = batch_idx_np
        self.batch_label_map_ = batch_lmap
        self.fitted_ = True

        Z_np = Z_final.detach().cpu().numpy().astype(np.float32)
        dbl_prob_np = doublet_prob.detach().cpu().numpy().astype(np.float32)
        dbl_score_np = dbl["log_bf"].detach().cpu().numpy().astype(np.float32)
        pred_dbl_np = dbl_prob_np >= 0.5

        if is_ad:
            adata.obsm["X_meniscus"] = Z_np
            adata.layers["meniscus_clean"] = X_clean
            adata.obs["meniscus_ambient_fraction"] = rho_i.astype(np.float32)
            adata.obs["meniscus_doublet_prob"] = dbl_prob_np
            adata.obs["meniscus_predicted_doublet"] = pred_dbl_np
            adata.obs["meniscus_doublet_score"] = dbl_score_np
            adata.var["meniscus_theta"] = theta_full
            adata.uns["meniscus"] = {
                "K_star": int(K_star),
                "K_raw": int(K_raw),
                "n_selected_genes": int(spec_raw["n_selected_genes"]),
                "M_lin": int(amb["M_lin"]),
                "phi_b": self.phi_b_.tolist(),
                "pi_d_batch": dbl["pi_d_batch"].detach().cpu().numpy().tolist(),
            }
            return adata

        return {
            "Z": Z_np,
            "X_clean": X_clean,
            "ambient_fraction": rho_i.astype(np.float32),
            "doublet_prob": dbl_prob_np,
            "predicted_doublet": pred_dbl_np,
            "doublet_log_bf": dbl_score_np,
            "pi_d_batch": dbl["pi_d_batch"].detach().cpu().numpy(),
            "theta_g": theta_full,
            "phi_b": self.phi_b_,
            "K_star": int(K_star),
            "K_raw": int(K_raw),
            "n_selected_genes": int(spec_raw["n_selected_genes"]),
            "M_lin": int(amb["M_lin"]),
        }

    def transform(
        self,
        data_new: Any,
        layer: str | None = None,
        unseen_batch: bool = False,
        copy: bool = False,
    ) -> Any:
        """Composition-safe zero-drift online projection onto the frozen Anscombe-NB basis."""
        if not self.fitted_:
            raise RuntimeError("Meniscus instance is not fitted yet. Call fit_transform first.")

        is_ad = _is_anndata(data_new)
        if is_ad:
            adata_q = data_new.copy() if copy else data_new
            X_in = adata_q.layers[layer] if layer is not None else adata_q.X
            X_full = _to_clean_csr(X_in)
        else:
            adata_q = None
            X_full = _to_clean_csr(data_new)

        if X_full.shape[1] != self.n_vars_full_:
            raise ValueError(
                f"Expected {self.n_vars_full_} genes matching fit_transform, got {X_full.shape[1]}"
            )
        if is_ad and self.var_names_ is not None:
            q_names = np.asarray(adata_q.var_names, dtype=str)
            if not np.array_equal(q_names, self.var_names_):
                raise ValueError("Query AnnData var_names do not match fit_transform gene order; align genes first.")

        device = self.device
        X_csr = X_full[:, self.active_genes_].tocsr()
        N = X_csr.shape[0]
        G_act = X_csr.shape[1]
        row, col, val_raw = csr_to_coo_tensors(X_csr, device)
        b_zero = torch.zeros(N, dtype=torch.long, device=device)
        phi_q = estimate_batch_pcr_factor(row, col, val_raw, b_zero, 1, N, G_act)[0]
        val_eff = val_raw / phi_q

        Z_q, _ = project_anscombe_nb_frozen(
            row, col, val_eff, N, self.spec_state_, recenter_cohort=bool(unseen_batch)
        )
        Z_raw_ref = self.spec_state_.get("Z")
        if not unseen_batch and len(self.phi_b_) > 1 and Z_raw_ref is not None:
            # Project and score OOD in the unaligned spec_raw space, then transport Z_q into Z_ref_
            d_q, nbr_raw = gpu_batched_knn(Z_q, Z_raw_ref, k=min(15, Z_raw_ref.shape[0]))
            k_eff = d_q.shape[1]
            sig_col = min(k_eff - 1, k_eff // 2)
            sig = d_q[:, sig_col : sig_col + 1].clamp(min=1e-4)
            w_loc = torch.exp(-0.5 * (d_q / sig) ** 2)
            w_loc = w_loc / w_loc.sum(dim=1, keepdim=True).clamp(min=1e-8)
            delta_ref = self.Z_ref_ - Z_raw_ref
            Z_shift = torch.empty_like(Z_q)
            for s0 in range(0, Z_q.shape[0], 2048):
                e0 = min(Z_q.shape[0], s0 + 2048)
                Z_shift[s0:e0] = (w_loc[s0:e0, :, None] * delta_ref[nbr_raw[s0:e0]]).sum(dim=1)
            Z_q = Z_q + Z_shift
        else:
            d_q, _ = gpu_batched_knn(Z_q, self.Z_ref_, k=min(15, self.Z_ref_.shape[0]))
        ood_score = d_q.mean(dim=1).detach().cpu().numpy().astype(np.float32)
        Z_q_np = Z_q.detach().cpu().numpy().astype(np.float32)

        if is_ad:
            adata_q.obsm["X_meniscus"] = Z_q_np
            adata_q.obs["meniscus_ood_distance"] = ood_score
            return adata_q

        return {
            "Z": Z_q_np,
            "ood_distance": ood_score,
        }

    def denoise(
        self,
        data: Any,
        layer: str | None = None,
        batch_key: str | None = None,
        batch_idx: Any | None = None,
        Z: np.ndarray | None = None,
        return_sparse_operator: bool = False,
    ) -> np.ndarray | tuple[sp.csr_matrix, np.ndarray]:
        """Compute adaptive-manifold Gamma-Poisson Empirical-Bayes denoised expression rates."""
        if not self.fitted_:
            raise RuntimeError("Meniscus instance is not fitted yet. Call fit_transform first.")

        if _is_anndata(data):
            X_in = data.layers[layer] if layer is not None else data.X
            X_csr = _to_clean_csr(X_in)
            Z_use = data.obsm["X_meniscus"] if Z is None else Z
            raw_b = data.obs[batch_key].astype(str).to_numpy() if (batch_idx is None and batch_key is not None) else batch_idx
        else:
            X_csr = _to_clean_csr(data)
            Z_use = self.Z_ref_.detach().cpu().numpy() if Z is None else Z
            raw_b = batch_idx

        phi_use = None
        if raw_b is not None:
            raw_arr = np.asarray(raw_b)
            b_np, sub_map = _normalize_batch_idx(raw_arr, X_csr.shape[0], return_map=True)
            if len(self.phi_b_) == 1 and sub_map is not None and len(sub_map) == 1:
                phi_use = self.phi_b_.copy()
            elif self.batch_label_map_ is not None and sub_map is not None:
                str_fit_map = {str(k): v for k, v in self.batch_label_map_.items()}
                phi_arr = np.ones(len(sub_map), dtype=np.float32)
                for lbl, sub_code in sub_map.items():
                    if lbl in self.batch_label_map_:
                        phi_arr[sub_code] = self.phi_b_[self.batch_label_map_[lbl]]
                    elif str(lbl) in str_fit_map:
                        phi_arr[sub_code] = self.phi_b_[str_fit_map[str(lbl)]]
                    else:
                        raise ValueError(
                            f"denoise() received unseen batch label {lbl!r}; fitted batches are {list(self.batch_label_map_.keys())}."
                        )
                phi_use = phi_arr
            else:
                raise ValueError("denoise() received multiple batches for a model fitted on a single batch.")
        else:
            if len(self.phi_b_) > 1:
                raise ValueError(
                    "Model was fitted with multiple batches; pass batch_key or batch_idx explicitly to denoise()."
                )
            b_np = np.zeros(X_csr.shape[0], dtype=np.int64)
            phi_use = self.phi_b_

        if X_csr.shape[1] != self.n_vars_full_:
            raise ValueError(f"Expected {self.n_vars_full_} genes matching fit_transform, got {X_csr.shape[1]}")
        if _is_anndata(data) and self.var_names_ is not None:
            if not np.array_equal(np.asarray(data.var_names, dtype=str), self.var_names_):
                raise ValueError("AnnData var_names do not match fit_transform gene order; align genes first.")

        return denoise_adaptive_manifold_eb(
            X_csr,
            np.asarray(Z_use, dtype=np.float32),
            self.theta_full_,
            b_np,
            self.device,
            phi_b=phi_use,
            return_sparse_operator=return_sparse_operator,
        )
