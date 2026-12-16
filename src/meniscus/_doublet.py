"""Count-physics PU doublet detector with local-depth, gene-richness, Wilks mixture LLR, and concave fixed-point calibration."""
from __future__ import annotations

import math
import numpy as np
import torch

from ._alignment import fast_kmeans_anchors
from ._ambient import merge_states_by_chi2_jsd
from ._spectral import project_anscombe_nb_frozen


def gpu_batched_knn(
    X_query: torch.Tensor,
    X_ref: torch.Tensor,
    k: int,
    self_ref_pos: torch.Tensor | None = None,
    batch_size: int = 2048,
):
    """Exact batched L2 k-NN with optional self-match masking at arbitrary reference positions."""
    device = X_query.device
    Nq = X_query.shape[0]
    Nr = X_ref.shape[0]
    k_eff = min(k, Nr)
    dists_out = torch.empty((Nq, k_eff), dtype=torch.float32, device=device)
    idx_out = torch.empty((Nq, k_eff), dtype=torch.long, device=device)
    ref_norm2 = (X_ref**2).sum(dim=1)[None, :]
    ref_T = X_ref.T
    eff_batch = min(batch_size, max(64, 64_000_000 // max(Nr, 1)))

    for s0 in range(0, Nq, eff_batch):
        e0 = min(Nq, s0 + eff_batch)
        q = X_query[s0:e0]
        q_norm2 = (q**2).sum(dim=1, keepdim=True)
        d2 = (q_norm2 + ref_norm2 - 2.0 * (q @ ref_T)).clamp(min=0.0)
        if self_ref_pos is not None:
            pos = self_ref_pos[s0:e0]
            valid = (pos >= 0) & (pos < Nr)
            if valid.any():
                local_rows = torch.nonzero(valid, as_tuple=False).squeeze(-1)
                d2[local_rows, pos[valid]] = float("inf")
        vals, inds = torch.topk(d2, k=k_eff, dim=1, largest=False, sorted=True)
        dists_out[s0:e0] = torch.sqrt(vals.clamp(min=0.0))
        idx_out[s0:e0] = inds
    return dists_out, idx_out


def _build_synthetic_doublet_coo(
    row: torch.Tensor,
    col: torch.Tensor,
    val: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    n_syn: int,
    N_total: int,
    G: int,
):
    """Form exact physical droplet sums X_{p1} + X_{p2} in vectorized sparse COO on device."""
    device = val.device
    if row.numel() > 1 and not bool(torch.all(row[:-1] <= row[1:]).item()):
        order = torch.argsort(row.long(), stable=True)
        row_s = row[order].long()
        col_s = col[order]
        val_s = val[order]
    else:
        row_s = row.long()
        col_s = col
        val_s = val
    counts = torch.bincount(row_s, minlength=N_total)
    starts = torch.zeros(N_total + 1, dtype=torch.long, device=device)
    starts[1:] = torch.cumsum(counts, dim=0)

    def gather_parents(parents: torch.Tensor):
        c_p = counts[parents]
        tot = int(c_p.sum().item())
        if tot == 0:
            return (
                torch.empty(0, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.int32, device=device),
                torch.empty(0, dtype=torch.float32, device=device),
            )
        p_starts = starts[parents]
        syn_id = torch.repeat_interleave(torch.arange(n_syn, dtype=torch.int32, device=device), c_p)
        cum_c = torch.cumsum(c_p, dim=0)
        group_offsets = torch.repeat_interleave(cum_c - c_p, c_p)
        within = torch.arange(tot, dtype=torch.long, device=device) - group_offsets
        src_pos = torch.repeat_interleave(p_starts, c_p) + within
        return syn_id, col_s[src_pos], val_s[src_pos]

    r1, c1, v1 = gather_parents(p1)
    r2, c2, v2 = gather_parents(p2)
    r_all = torch.cat([r1, r2])
    c_all = torch.cat([c1, c2])
    v_all = torch.cat([v1, v2])
    if r_all.numel() == 0:
        return r_all, c_all, v_all

    keys = r_all.long() * int(G) + c_all.long()
    ord_k = torch.argsort(keys, stable=True)
    keys_s = keys[ord_k]
    v_ord = v_all[ord_k]
    uniq_keys, inv = torch.unique_consecutive(keys_s, return_inverse=True)
    v_sum = torch.zeros(uniq_keys.numel(), dtype=torch.float32, device=device)
    v_sum.scatter_add_(0, inv, v_ord)
    r_out = (uniq_keys // int(G)).to(torch.int32)
    c_out = (uniq_keys % int(G)).to(torch.int32)
    return r_out, c_out, v_sum


def _orth_unit_sphere(Z: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Orthogonalize Z against span{1, sqrt(L), log(L)} and project onto the unit sphere S^{K-1}.

    On homogeneous noise at any dispersion theta and sequencing depth L, first-order radial variance
    contraction (1/sqrt(2)) of summed doublets cancels out on S^{K-1}.
    """
    N = Z.shape[0]
    L64 = L.to(dtype=torch.float64).clamp(min=1.0)
    ones = torch.ones((N, 1), dtype=torch.float64, device=Z.device)
    sL = torch.sqrt(L64)[:, None]
    lL = torch.log(L64)[:, None]
    B = torch.cat(
        [
            ones,
            (sL - sL.mean()) / sL.std().clamp(min=1e-4),
            (lL - lL.mean()) / lL.std().clamp(min=1e-4),
        ],
        dim=1,
    )
    U, S, _ = torch.linalg.svd(B, full_matrices=False)
    Ur = U[:, S > (1e-10 * S[0].clamp(min=1.0))]
    Z64 = Z.to(dtype=torch.float64)
    Zo = (Z64 - Ur @ (Ur.T @ Z64)).to(dtype=Z.dtype)
    return Zo / Zo.norm(dim=1, keepdim=True).clamp(min=1e-6)


def _knn_log_density_ratio(
    U_query: torch.Tensor,
    U_obs_ref: torch.Tensor,
    U_syn: torch.Tensor,
    k_comb: int,
    self_ref_pos: torch.Tensor | None,
) -> torch.Tensor:
    """Adaptive-bandwidth Gaussian k-NN log density ratio log(p_syn(u) / p_obs(u))."""
    n_ref_obs = U_obs_ref.shape[0]
    n_syn = U_syn.shape[0]
    U_all = torch.cat([U_obs_ref, U_syn], dim=0)
    dists, nbrs = gpu_batched_knn(U_query, U_all, k=k_comb, self_ref_pos=self_ref_pos)
    sig = dists[:, k_comb // 2 : k_comb // 2 + 1].clamp(min=1e-4)
    kw = torch.exp(-0.5 * (dists / sig) ** 2)
    is_syn = (nbrs >= n_ref_obs).float()
    eps_obs = 0.5 * (float(n_ref_obs) / float(n_syn))
    p_d = ((kw * is_syn).sum(dim=1) + 0.5) / (kw.sum(dim=1) + 0.5 + eps_obs)
    r = (p_d / (1.0 - p_d).clamp(min=1e-6)) * (float(n_ref_obs) / float(n_syn))
    return torch.log(r.clamp(min=1e-6, max=1e6))


def _compute_positive_wilks_mixture_llr(
    row_b: torch.Tensor,
    col_b: torch.Tensor,
    val_b: torch.Tensor,
    Z_b: torch.Tensor,
    L_b: torch.Tensor,
    Nb: int,
    G: int,
    seed: int = 0,
) -> torch.Tensor:
    """Positive Wilks 2-lineage Poisson mixture log-likelihood ratio log1p(max(0, LL2 - LL1) / sqrt(L)).

    Near zero on single-lineage cells and 2x-RNA cycling singlets; strictly positive on
    heterotypic doublets expressing marker sets from two distinct lineages.
    """
    device = val_b.device
    if Nb < 25 or row_b.numel() == 0:
        return torch.zeros(Nb, dtype=torch.float32, device=device)
    M_raw = max(2, min(32, int(round(math.sqrt(Nb) * 0.5))))
    st = fast_kmeans_anchors(Z_b, M_raw, seed=seed)
    lin, M_lin = merge_states_by_chi2_jsd(
        row_b, col_b, val_b, st, torch.ones(Nb, dtype=torch.float32, device=device), int(st.max().item()) + 1, G
    )
    if M_lin < 2:
        return torch.zeros(Nb, dtype=torch.float32, device=device)

    Y_mg = torch.zeros((M_lin, G), dtype=torch.float32, device=device)
    chunk = 16_000_000
    nnz_b = row_b.numel()
    for s0 in range(0, nnz_b, chunk):
        e0 = min(nnz_b, s0 + chunk)
        r_s = row_b[s0:e0].long()
        c_s = col_b[s0:e0].long()
        Y_mg.view(-1).scatter_add_(0, lin[r_s] * G + c_s, val_b[s0:e0])

    p_bulk = Y_mg.sum(dim=0) / Y_mg.sum().clamp(min=1.0)
    P_mg = ((Y_mg + 10.0 * p_bulk[None, :]) / (Y_mg.sum(dim=1, keepdim=True) + 10.0)).clamp(min=1e-9)
    logP1 = torch.log(P_mg)
    pairs = [
        torch.log((0.5 * P_mg[c1] + 0.5 * P_mg[c2]).clamp(min=1e-9))
        for c1 in range(M_lin)
        for c2 in range(c1 + 1, M_lin)
    ]
    logP2 = torch.stack(pairs, dim=0)

    # Compute exact sparse matmuls X @ logP1.T and X @ logP2.T in cell chunks for low VRAM on large batches
    b1 = torch.full((Nb,), -1e30, dtype=torch.float32, device=device)
    b2 = torch.full((Nb,), -1e30, dtype=torch.float32, device=device)
    # Build CSR indptr for chunked row slicing without allocating huge dense matrices
    if row_b.numel() > 1 and not bool(torch.all(row_b[:-1] <= row_b[1:]).item()):
        ord_r = torch.argsort(row_b.long(), stable=True)
        r_ord = row_b[ord_r].long()
        c_ord = col_b[ord_r].long()
        v_ord = val_b[ord_r]
    else:
        r_ord = row_b.long()
        c_ord = col_b.long()
        v_ord = val_b
    cnts = torch.bincount(r_ord, minlength=Nb)
    starts = torch.zeros(Nb + 1, dtype=torch.long, device=device)
    starts[1:] = torch.cumsum(cnts, dim=0)

    cell_blk = 32_768
    for c0 in range(0, Nb, cell_blk):
        c1_e = min(Nb, c0 + cell_blk)
        p0 = int(starts[c0].item())
        p1_e = int(starts[c1_e].item())
        if p1_e <= p0:
            b1[c0:c1_e] = 0.0
            b2[c0:c1_e] = 0.0
            continue
        rc = r_ord[p0:p1_e] - c0
        cc = c_ord[p0:p1_e]
        vc = v_ord[p0:p1_e]
        Xt = torch.sparse_coo_tensor(
            torch.stack([rc, cc], dim=0), vc, size=(c1_e - c0, G), device=device
        ).coalesce()
        b1[c0:c1_e] = torch.sparse.mm(Xt, logP1.T).max(dim=1).values
        cur_b2 = torch.full((c1_e - c0,), -1e30, dtype=torch.float32, device=device)
        for s0 in range(0, logP2.shape[0], 64):
            cur_b2 = torch.maximum(cur_b2, torch.sparse.mm(Xt, logP2[s0 : s0 + 64].T).max(dim=1).values)
        b2[c0:c1_e] = cur_b2

    return torch.log1p(((b2 - b1).clamp(min=0.0)) / torch.sqrt(L_b.clamp(min=1.0)))


def _calibrate_concave_fixed_point(r_in: np.ndarray, sep_sp: float):
    """Single-equation Knaster-Tarski concave fixed-point PU calibration.

    Given support-normalized density ratios r_i (normalized upstream by the empirical
    observed-support mass c_sup = min(1.0, max(mean(r_comp), 0.25))), approximates the largest
    fixed point of the monotone concave operator via up to 60 fixed-point iterations
      h(pi) = (1/N) * sum_i min(1, pi * r_i)  on  [0, 0.45]
    and weights smoothly by the scale-invariant unit-sphere separation factor
    w_sep = sep_sp^4 / (sep_sp^4 + 0.26^4). Zero EM saddle points, zero K_raw skip,
    and zero multi-tier fallback.
    """
    no = len(r_in)
    if no < 3:
        return np.zeros(no, dtype=np.float32), 0.0
    r = np.clip(r_in.astype(np.float64), 1e-6, 1e6)
    r_eff = r
    pi = 0.45
    for _ in range(60):
        pi_new = float(np.clip(np.mean(np.minimum(1.0, pi * r_eff)), 0.0, 0.45))
        if abs(pi_new - pi) < 1e-6:
            pi = pi_new
            break
        pi = pi_new
    sep_pos = max(0.0, float(sep_sp))
    w_sep = (sep_pos**4) / (sep_pos**4 + 0.26**4)
    pi_eff = w_sep * pi
    prob = np.clip(pi_eff * r_eff, 0.0, 1.0).astype(np.float32)
    return prob, float(pi_eff)


def score_doublets_nb_pu(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    spec_state: dict,
    batch_idx: torch.Tensor,
    n_batches: int,
    G: int,
    n_passes: int = 2,
    seed: int = 0,
):
    """Per-batch count-physics PU doublet scoring (local-depth + richness + Wilks LLR + concave fixed point)."""
    device = val_eff.device
    Z_obs_all = spec_state["Z"]
    L_obs_all = spec_state["L"]
    N = Z_obs_all.shape[0]

    dbl_prob_all = torch.zeros(N, dtype=torch.float32, device=device)
    log_bf_all = torch.zeros(N, dtype=torch.float32, device=device)
    pi_d_batch = torch.zeros(n_batches, dtype=torch.float32, device=device)

    # Precompute per-cell detected gene counts in O(nnz)
    ng_all = torch.bincount(row.long(), minlength=N).float().clamp(min=1.0)

    for b in range(n_batches):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        Nb = int(idx_b.numel())
        if Nb < 3:
            continue

        Z_b = Z_obs_all[idx_b]
        L_b = L_obs_all[idx_b]
        ng_b = ng_all[idx_b]
        n_syn = min(max(Nb * 2, 1000), 40_000)
        k_nn = max(15, min(60, int(round(math.sqrt(Nb)))))
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 19 + 37 * b)

        # Extract batch-local COO slice once for Positive Wilks 2-lineage LLR
        if n_batches == 1:
            row_b, col_b, val_b = row, col, val_eff
        else:
            inv_map = torch.full((N,), -1, dtype=torch.int32, device=device)
            inv_map[idx_b] = torch.arange(Nb, dtype=torch.int32, device=device)
            loc_r = inv_map[row.long()]
            mb_nz = loc_r >= 0
            row_b = loc_r[mb_nz]
            col_b = col[mb_nz]
            val_b = val_eff[mb_nz]

        llr_o = _compute_positive_wilks_mixture_llr(row_b, col_b, val_b, Z_b, L_b, Nb, G, seed=seed + 37 * b)

        Z_c = Z_b - Z_b.mean(dim=0, keepdim=True)
        var_d = (Z_c**2).mean(dim=0)
        tot_v = float(var_d.sum().item())
        pr = (tot_v * tot_v) / max(float((var_d**2).sum().item()), 1e-8)
        sigma_1axis = math.sqrt(max(tot_v / max(pr, 1.0), 1e-6))

        ls_obs = torch.log(L_b.clamp(min=1.0))

        # GPU memory cap: subsample observed reference to 40,000 when Nb > 40,000
        if Nb > 40_000:
            ref_sub = torch.randperm(Nb, device=device, generator=gen)[:40_000]
            Z_b_ref = Z_b[ref_sub]
            ls_ref = ls_obs[ref_sub]
            self_pos = torch.full((Nb,), -1, dtype=torch.long, device=device)
            self_pos[ref_sub] = torch.arange(ref_sub.numel(), dtype=torch.long, device=device)
        else:
            ref_sub = None
            Z_b_ref = Z_b
            ls_ref = ls_obs
            self_pos = torch.arange(Nb, dtype=torch.long, device=device)
        n_ref = Z_b_ref.shape[0]

        # 1. Local neighborhood library-size excess dL_obs (immune to inter-lineage cell-size differences)
        _, nb_lo = gpu_batched_knn(Z_b, Z_b_ref, k=min(k_nn, n_ref))
        dL_obs = ls_obs - ls_ref[nb_lo].median(dim=1).values
        dL_mad = float((torch.median(torch.abs(dL_obs - torch.median(dL_obs))) * 1.4826).clamp(min=0.15).item())
        size_scale = 0.5 * sigma_1axis / dL_mad

        # 2. Coupon-collector gene-detection richness excess rich_obs = log(n_genes) - quad(log L)
        X_dm = torch.stack([torch.ones_like(ls_obs), ls_obs, ls_obs * ls_obs], dim=1)
        coef_rich = torch.linalg.lstsq(X_dm, torch.log(ng_b)[:, None]).solution[:, 0]
        rich_obs = torch.log(ng_b) - (coef_rich[0] + coef_rich[1] * ls_obs + coef_rich[2] * ls_obs * ls_obs)
        r_mad = float((torch.median(torch.abs(rich_obs - torch.median(rich_obs))) * 1.4826).clamp(min=0.05).item())
        rich_scale = 0.35 * sigma_1axis / r_mad

        U_obs_j = torch.cat([Z_b, (dL_obs * size_scale)[:, None], (rich_obs * rich_scale)[:, None]], dim=1)
        U_ref_j = U_obs_j[ref_sub] if ref_sub is not None else U_obs_j

        singlet_w_b = torch.ones(Nb, dtype=torch.float32, device=device)
        score_obs = torch.zeros(Nb, dtype=torch.float32, device=device)
        prob_b = np.zeros(Nb, dtype=np.float32)
        pi_hat = 0.0

        kc = min(k_nn, n_ref + n_syn - 1)
        kc_sp = min(k_nn * 3, n_ref + n_syn - 1)
        n_s_eval = min(n_syn, 4000)
        syn_self = torch.arange(n_ref, n_ref + n_s_eval, dtype=torch.long, device=device)

        for _ in range(n_passes):
            p_w = singlet_w_b / singlet_w_b.sum().clamp(min=1e-8)
            p1_loc = torch.multinomial(p_w, n_syn, replacement=True, generator=gen)
            p2_loc = torch.multinomial(p_w, n_syn, replacement=True, generator=gen)
            p2_loc = torch.where(p2_loc == p1_loc, (p2_loc + 1) % Nb, p2_loc)

            r_syn, c_syn, v_syn = _build_synthetic_doublet_coo(
                row, col, val_eff, idx_b[p1_loc], idx_b[p2_loc], n_syn, N, G
            )
            Z_syn_full, L_syn_full = project_anscombe_nb_frozen(r_syn, c_syn, v_syn, n_syn, spec_state)

            # Scale-invariant unit-sphere separation sep_sp (exact 1/sqrt(2) cancellation on homogeneous noise!)
            Z_sp_all = _orth_unit_sphere(
                torch.cat([Z_b_ref, Z_syn_full], dim=0),
                torch.cat([L_b[ref_sub] if ref_sub is not None else L_b, L_syn_full], dim=0),
            )
            Zo_sp = Z_sp_all[:n_ref]
            Zs_sp = Z_sp_all[n_ref:]
            sp_self_o = torch.arange(n_ref, dtype=torch.long, device=device)
            sp_o = _knn_log_density_ratio(Zo_sp, Zo_sp, Zs_sp, kc_sp, sp_self_o)
            sp_s = _knn_log_density_ratio(Zs_sp[:n_s_eval], Zo_sp, Zs_sp, kc_sp, syn_self)
            sep_sp = float((torch.median(sp_s) - torch.median(sp_o)).item())

            ls_syn = torch.log(L_syn_full.clamp(min=1.0))
            _, nb_ls = gpu_batched_knn(Z_syn_full, Z_b_ref, k=min(k_nn, n_ref))
            dL_syn = ls_syn - ls_ref[nb_ls].median(dim=1).values
            ng_syn = torch.bincount(r_syn.long(), minlength=n_syn).float().clamp(min=1.0)
            rich_syn = torch.log(ng_syn) - (coef_rich[0] + coef_rich[1] * ls_syn + coef_rich[2] * ls_syn * ls_syn)
            U_syn_j = torch.cat([Z_syn_full, (dL_syn * size_scale)[:, None], (rich_syn * rich_scale)[:, None]], dim=1)

            sc_comp_o = _knn_log_density_ratio(Z_b, Z_b_ref, Z_syn_full, kc, self_pos)
            sc_joint_o = _knn_log_density_ratio(U_obs_j, U_ref_j, U_syn_j, kc, self_pos)
            r_comp = torch.exp(sc_comp_o.clamp(-15.0, 15.0))
            c_sup = min(1.0, max(float(r_comp.mean().item()), 0.25))
            r_arith = ((0.5 * r_comp + 0.5 * torch.exp(sc_joint_o.clamp(-15.0, 15.0))) / c_sup) * torch.exp(llr_o.clamp(0.0, 15.0))
            score_obs = torch.log(r_arith.clamp(min=1e-6, max=1e6))

            prob_b, pi_hat = _calibrate_concave_fixed_point(r_arith.detach().cpu().numpy(), sep_sp)
            singlet_w_b = torch.as_tensor(1.0 - prob_b, dtype=torch.float32, device=device).clamp(min=0.05)

        dbl_prob_all[idx_b] = torch.as_tensor(prob_b, dtype=torch.float32, device=device)
        log_bf_all[idx_b] = score_obs.detach()
        pi_d_batch[b] = float(pi_hat)

    return {
        "doublet_prob": dbl_prob_all,
        "log_bf": log_bf_all,
        "pi_d_batch": pi_d_batch,
    }
