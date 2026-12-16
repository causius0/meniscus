"""Spectral count-physics core for Meniscus v0.5.0.

Implements:
  1. Per-batch technical PCR-amplification factor phi_b = max(1, Fano_q25(b))
     with smooth small-sample shrinkage toward 1.0, unifying UMI and full-length
     read-count protocols onto effective molecule counts.
  2. Anscombe-Bartlett Negative Binomial Variance-Stabilizing Rate Transform
     (strictly O(nnz), 0 -> 0 identically):
       T_NB(X_ig, L_i; theta) = 2 * sqrt(theta) * arsinh(sqrt((L_ref * X_ig / L_i) / theta))
  3. Strictly-positive smooth continuous excess-dispersion gene weighting above
     the physical concave NB noise-variance curve v_noise(cm) = cm / (a + b * cm)
     (zero hard HVG cutoff, no minimum-count relaxation ladder; only a <4-gene degenerate guard).
  4. 3-draw exact Gamma-Poisson Negative Binomial parallel-analysis null edge
     (axis 0 against exact same-depth top singular value Sn[0]; axes k >= 1 against
     Marchenko-Pastur bulk edge Sn[1]) with exact Bessel-corrected conditional EB dispersion.
"""
from __future__ import annotations

import math
import warnings
import numpy as np
import scipy.sparse as sp
import torch


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def csr_to_coo_tensors(X_csr: sp.csr_matrix, device: torch.device):
    """Convert CSR to compact int32 (row, col) + float32 val tensors (12 bytes/nnz)."""
    X_coo = X_csr.tocoo()
    row = torch.as_tensor(np.array(X_coo.row, dtype=np.int32, copy=True), dtype=torch.int32, device=device)
    col = torch.as_tensor(np.array(X_coo.col, dtype=np.int32, copy=True), dtype=torch.int32, device=device)
    val = torch.as_tensor(np.array(X_coo.data, dtype=np.float32, copy=True), dtype=torch.float32, device=device)
    return row, col, val


def _chunked_scatter_add_1d(out: torch.Tensor, idx_i32: torch.Tensor, src: torch.Tensor, chunk: int = 16_000_000):
    n = idx_i32.numel()
    for s0 in range(0, n, chunk):
        e0 = min(n, s0 + chunk)
        out.scatter_add_(0, idx_i32[s0:e0].long(), src[s0:e0])


def estimate_batch_pcr_factor(
    row: torch.Tensor,
    col: torch.Tensor,
    val: torch.Tensor,
    batch_idx: torch.Tensor,
    n_batches: int,
    N: int,
    G: int,
) -> torch.Tensor:
    """Estimate per-batch technical PCR amplification factor phi_b >= 1.0."""
    device = val.device
    L = torch.zeros(N, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(L, row, val)

    phi_b = torch.ones(n_batches, dtype=torch.float32, device=device)
    nnz = row.numel()
    chunk = 12_000_000
    for b in range(n_batches):
        mb_cell = (batch_idx == b)
        n_b = int(mb_cell.sum().item())
        if n_b < 2:
            continue
        L_b = L[mb_cell]
        tot_L = float(L_b.sum().item())
        if tot_L <= 0:
            continue

        s_x = torch.zeros(G, dtype=torch.float64, device=device)
        s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
        s_xl = torch.zeros(G, dtype=torch.float64, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb_s = (batch_idx[r_s] == b)
            if not mb_s.any():
                continue
            c_s = col[s0:e0][mb_s].long()
            v_s = val[s0:e0][mb_s].double()
            l_s = L[r_s[mb_s]].double()
            s_x.scatter_add_(0, c_s, v_s)
            s_x2.scatter_add_(0, c_s, v_s * v_s)
            s_xl.scatter_add_(0, c_s, v_s * l_s)

        p_g = s_x / tot_L
        sum_L2 = float((L_b.double() ** 2).sum().item())
        ss_res = (s_x2 - 2.0 * p_g * s_xl + (p_g * p_g) * sum_L2).clamp(min=0.0)
        valid = s_x >= 20.0
        n_val = int(valid.sum().item())
        if n_val > 0:
            fano = (ss_res[valid] / s_x[valid]).float()
            phi_raw = max(1.0, float(torch.quantile(fano, 0.25).item()))
            w_conf = (float(n_b) / (float(n_b) + 10.0)) * (float(n_val) / (float(n_val) + 10.0))
            phi_b[b] = math.exp(w_conf * math.log(phi_raw))
    return phi_b


def estimate_conditional_batch_pcr_factor(
    row: torch.Tensor,
    col: torch.Tensor,
    val_raw: torch.Tensor,
    state_idx: torch.Tensor,
    batch_idx: torch.Tensor,
    M: int,
    n_batches: int,
    G: int,
) -> torch.Tensor:
    """Refine per-batch PCR factor phi_b >= 1.0 using within-cluster residual Fano quantiles."""
    device = val_raw.device
    N = batch_idx.shape[0]
    L_raw = torch.zeros(N, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(L_raw, row, val_raw)

    sb = batch_idx * M + state_idx
    SB = n_batches * M
    L_sb = torch.zeros(SB, dtype=torch.float32, device=device)
    L_sb.scatter_add_(0, sb, L_raw)
    L2_sb = torch.zeros(SB, dtype=torch.float32, device=device)
    L2_sb.scatter_add_(0, sb, L_raw * L_raw)

    phi_b = torch.ones(n_batches, dtype=torch.float32, device=device)
    nnz = row.numel()
    chunk = 16_000_000
    for b in range(n_batches):
        mb_cell = batch_idx == b
        n_b = int(mb_cell.sum().item())
        if n_b < 2:
            continue
        L_bm = L_sb[b * M : (b + 1) * M]
        n_occ_b = float(torch.count_nonzero(L_bm).item())
        if n_occ_b == 0.0:
            continue
        Y_mg = torch.zeros((M, G), dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = batch_idx[r_s] == b
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            Y_mg.view(-1).scatter_add_(0, state_idx[r_b] * G + c_b, val_raw[s0:e0][mb])

        P_mg = Y_mg / L_bm.clamp(min=1.0)[:, None]
        L2_bm = L2_sb[b * M : (b + 1) * M]
        sum_mu2 = ((P_mg.double() ** 2) * L2_bm.double()[:, None]).sum(dim=0)

        s_x = torch.zeros(G, dtype=torch.float64, device=device)
        s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
        sum_xmu = torch.zeros(G, dtype=torch.float64, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = batch_idx[r_s] == b
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            v_b = val_raw[s0:e0][mb].double()
            mu_b = L_raw[r_b].double() * P_mg[state_idx[r_b], c_b].double()
            s_x.scatter_add_(0, c_b, v_b)
            s_x2.scatter_add_(0, c_b, v_b * v_b)
            sum_xmu.scatter_add_(0, c_b, v_b * mu_b)

        bessel = float(n_b) / max(float(n_b) - n_occ_b, 1.0)
        ss_res = ((s_x2 - 2.0 * sum_xmu + sum_mu2) * bessel).clamp(min=0.0)
        valid = s_x >= 20.0
        n_val = int(valid.sum().item())
        if n_val > 0:
            fano = (ss_res[valid] / s_x[valid]).float()
            phi_raw = max(1.0, float(torch.quantile(fano, 0.25).item()))
            w_conf = (float(n_b) / (float(n_b) + 10.0)) * (float(n_val) / (float(n_val) + 10.0))
            phi_b[b] = math.exp(w_conf * math.log(phi_raw))
    return phi_b


def _build_int32_csr_pair(
    row_i32: torch.Tensor,
    col_i32: torch.Tensor,
    val_f32: torch.Tensor,
    N: int,
    G: int,
):
    """Build compact int32 CSR (N x G) and transposed CSR (G x N) using 8 bytes/nnz each."""
    device = val_f32.device
    if row_i32.numel() > 1 and not bool(torch.all(row_i32[:-1] <= row_i32[1:]).item()):
        order = torch.argsort(row_i32, stable=True)
        row_i32 = row_i32[order]
        col_i32 = col_i32[order]
        val_f32 = val_f32[order]
    counts_r = torch.bincount(row_i32.long(), minlength=N)
    crow = torch.zeros(N + 1, dtype=torch.int32, device=device)
    crow[1:] = torch.cumsum(counts_r, dim=0).to(torch.int32)

    col_order = torch.argsort(col_i32, stable=True)
    col_sorted = col_i32[col_order]
    row_by_col = row_i32[col_order]
    val_by_col = val_f32[col_order]
    counts_c = torch.bincount(col_sorted.long(), minlength=G)
    ccol = torch.zeros(G + 1, dtype=torch.int32, device=device)
    ccol[1:] = torch.cumsum(counts_c, dim=0).to(torch.int32)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        D_csr = torch.sparse_csr_tensor(crow, col_i32, val_f32, size=(N, G), device=device)
        D_csr_T = torch.sparse_csr_tensor(ccol, row_by_col, val_by_col, size=(G, N), device=device)
    return D_csr, D_csr_T


def _anscombe_nb_stats(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    batch_idx: torch.Tensor | None,
    n_batches: int,
    N: int,
    G: int,
    theta_scalar: float,
    L_ref: float | None = None,
):
    """Compute Anscombe-Bartlett NB transform values & global / within-batch gene variances in O(nnz)."""
    device = val_eff.device
    L = torch.zeros(N, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(L, row, val_eff)
    L_safe = L.clamp(min=1.0)
    if L_ref is None:
        L_ref = float(torch.median(L_safe).item())
    sc_i = L_ref / L_safe

    nnz = row.numel()
    t_nz = torch.empty(nnz, dtype=torch.float32, device=device)
    sum_t = torch.zeros(G, dtype=torch.float64, device=device)
    sum_t2 = torch.zeros(G, dtype=torch.float64, device=device)
    use_b = (batch_idx is not None) and (n_batches > 1)
    sum_tb = torch.zeros((n_batches, G), dtype=torch.float64, device=device) if use_b else None
    inv_th = 1.0 / max(float(theta_scalar), 1.0)
    c_th = 2.0 * math.sqrt(max(float(theta_scalar), 1.0))

    for s0 in range(0, nnz, 16_000_000):
        e0 = min(nnz, s0 + 16_000_000)
        rs = row[s0:e0].long()
        cs = col[s0:e0].long()
        vs = val_eff[s0:e0]
        ts = c_th * torch.asinh(torch.sqrt((vs * sc_i[rs] * inv_th).clamp(min=0.0)))
        t_nz[s0:e0] = ts
        td = ts.double()
        sum_t.scatter_add_(0, cs, td)
        sum_t2.scatter_add_(0, cs, td * td)
        if use_b:
            sum_tb.view(-1).scatter_add_(0, batch_idx[rs] * G + cs, td)

    cm = (sum_t / float(max(N, 1))).float()
    v_tot = ((sum_t2 - (sum_t * sum_t) / float(max(N, 1))) / float(max(N, 1))).clamp(min=1e-6).float()
    if use_b:
        Nb = torch.bincount(batch_idx, minlength=n_batches).double().clamp(min=1.0)
        ss_between = ((sum_tb * sum_tb) / Nb[:, None]).sum(dim=0)
        v_win = ((sum_t2 - ss_between) / float(max(N, 1))).clamp(min=0.0).float()
    else:
        v_win = v_tot

    return t_nz, cm, v_tot, v_win, L_safe, L_ref


def _wiener_gene_weights(
    cm: torch.Tensor,
    v_win: torch.Tensor,
    v_tot: torch.Tensor,
    nz_c: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Strictly-positive smooth excess-dispersion weights above the concave NB noise curve.

    Fits the physical 2-parameter concave Anscombe-NB noise-variance law
      v_noise(cm) = cm / (inter_a + slope_b * cm)   (inter_a > 0, slope_b >= 0)
    anchored at the 65th percentile of cm / v_win in lower and upper mean halves, then
    assigns every expressed gene a strictly-positive smooth logistic weight
      wiener_g = sigmoid(2.5 * (z_disp_g - 1.5))
    normalized by sqrt(v_tot_g) for genes with nz >= 3 (falling back to uniform active-gene
    weights only in the degenerate case of fewer than 4 fittable genes).
    """
    G = cm.shape[0]
    pos = (nz_c >= 3) & (v_win > 1e-6) & (cm > 1e-6) & (v_tot > 1e-6)
    if int(pos.sum().item()) < 4:
        act = (nz_c > 0) & (v_tot > 1e-6)
        return act.float() / torch.sqrt(v_tot.clamp(min=1e-6)), max(1, int(act.sum().item()))

    cm_p = cm[pos]
    v_p = v_win[pos]
    y_inv = (cm_p / v_p).clamp(min=1e-4, max=1e4)
    med_cm = torch.median(cm_p)
    lo_m = cm_p <= med_cm
    hi_m = cm_p > med_cm
    if lo_m.any() and hi_m.any():
        x_lo = float(torch.median(cm_p[lo_m]).item())
        y_lo = float(torch.quantile(y_inv[lo_m], 0.65).item())
        x_hi = float(torch.median(cm_p[hi_m]).item())
        y_hi = float(torch.quantile(y_inv[hi_m], 0.65).item())
        slope_b = max(0.0, (y_hi - y_lo) / max(x_hi - x_lo, 1e-6))
        inter_a = max(1e-4, y_lo - slope_b * x_lo)
    else:
        slope_b = 0.0
        inter_a = max(1e-4, float(torch.quantile(y_inv, 0.65).item()))

    v_pred_p = cm_p / (inter_a + slope_b * cm_p).clamp(min=1e-6)
    res_p = torch.log((v_p / v_pred_p.clamp(min=1e-8)).clamp(min=1e-6))
    resid = torch.full((G,), -10.0, dtype=torch.float32, device=cm.device)
    resid[pos] = res_p
    r_base = torch.quantile(res_p, 0.35)
    below = res_p[res_p <= r_base]
    rmad = (torch.median(r_base - below) * 1.4826).clamp(min=0.1) if below.numel() >= 2 else torch.tensor(0.1, device=cm.device)
    z_disp = (resid - r_base) / rmad

    wiener = torch.sigmoid(2.5 * (z_disp - 1.5)) * pos.float()
    w_g = wiener / torch.sqrt(v_tot.clamp(min=1e-6))
    return w_g, max(1, int(round(float(wiener.sum().item()))))


def _sample_exact_nb_null_edges(
    L_safe: torch.Tensor,
    p_glob: torch.Tensor,
    theta_g: torch.Tensor,
    theta_scalar: float,
    L_ref: float,
    N: int,
    G: int,
    n_draws: int = 3,
    seed: int = 0,
):
    """Compute exact Gamma-Poisson Negative Binomial parallel-analysis null edges (max over 3 draws).

    Every expressed gene is sampled from exact Gamma-Poisson NB(L_i * p_g, theta_g) in
    memory-bounded chunks (zero approximate low-rate truncation). Returns the normalized
    Marchenko-Pastur coefficients (s0_norm, s1_norm) for axis 0 and axes k >= 1.
    """
    device = L_safe.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 77)
    n_null = min(N, 15_000)
    act_g = torch.nonzero(p_glob > 0, as_tuple=False).squeeze(-1)
    if act_g.numel() == 0:
        return None

    s0_norm_max = 0.0
    s1_norm_max = 0.0
    ch = max(1, min(act_g.numel(), int(6_000_000 // max(n_null, 1))))

    for _ in range(n_draws):
        if n_null < N:
            sub = torch.randperm(N, device=device, generator=gen)[:n_null]
            L_n = L_safe[sub]
        else:
            L_n = L_safe

        rl, cl, vl = [], [], []
        for s in range(0, act_g.numel(), ch):
            gs = act_g[s : s + ch]
            mu_ch = L_n[:, None] * p_glob[gs][None, :]
            th_ch = theta_g[gs][None, :].clamp(min=1.0, max=500.0)
            gam = torch._standard_gamma(th_ch.expand_as(mu_ch), generator=gen) / th_ch
            cnt = torch.poisson((mu_ch * gam).clamp(min=0.0, max=1e6), generator=gen)
            nz = torch.nonzero(cnt > 0, as_tuple=False)
            if nz.numel() > 0:
                rl.append(nz[:, 0].to(torch.int32))
                cl.append(gs[nz[:, 1]].to(torch.int32))
                vl.append(cnt[nz[:, 0], nz[:, 1]])
        if len(rl) == 0:
            continue
        rn = torch.cat(rl)
        cn = torch.cat(cl)
        vn = torch.cat(vl)
        tn_nz, cm_n, v_n, _, _, _ = _anscombe_nb_stats(
            rn, cn, vn, None, 1, n_null, G, theta_scalar, L_ref=L_ref
        )
        nz_cn = torch.bincount(cn.long(), minlength=G)
        wn_g, _ = _wiener_gene_weights(cm_n, v_n, v_n, nz_cn)
        Dn_csr, Dn_csr_T = _build_int32_csr_pair(rn, cn, tn_nz * wn_g[cn.long()], n_null, G)
        cm_nw = cm_n * wn_g
        r_n = min(4, max(2, min(n_null, G) - 1))
        Om_n = torch.randn((G, r_n), dtype=torch.float32, device=device, generator=gen)
        Qn, _ = torch.linalg.qr(torch.matmul(Dn_csr, Om_n) - (cm_nw @ Om_n)[None, :], mode="reduced")
        for _ in range(10):
            Qzn, _ = torch.linalg.qr(torch.matmul(Dn_csr_T, Qn) - cm_nw[:, None] * Qn.sum(dim=0, keepdim=True), mode="reduced")
            Qn, _ = torch.linalg.qr(torch.matmul(Dn_csr, Qzn) - (cm_nw @ Qzn)[None, :], mode="reduced")
        _, Sn, _ = torch.linalg.svd(
            (torch.matmul(Dn_csr_T, Qn) - cm_nw[:, None] * Qn.sum(dim=0, keepdim=True)).T, full_matrices=False
        )
        wiener_null = wn_g * torch.sqrt(v_n.clamp(min=1e-6))
        e_null = max(float((wiener_null ** 2).sum().item()), 1.0)
        denom = math.sqrt(float(n_null)) + math.sqrt(e_null)
        s0_norm_max = max(s0_norm_max, float(Sn[0].item()) / denom)
        s1_val = float(Sn[1].item()) if Sn.numel() >= 2 else float(Sn[0].item())
        s1_norm_max = max(s1_norm_max, s1_val / denom)
        del Dn_csr, Dn_csr_T, rn, cn, vn, tn_nz

    if s0_norm_max <= 0.0:
        return None
    return s0_norm_max, s1_norm_max


def anscombe_nb_svd(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    batch_idx: torch.Tensor | None,
    n_batches: int,
    N: int,
    G: int,
    theta_g: torch.Tensor | None = None,
    K_fixed: int | None = None,
    compute_null: bool = True,
    seed: int = 0,
):
    """Globally centered Anscombe-NB SVD with 3-draw exact NB parallel-analysis null ([Sn[0], Sn[1]])."""
    device = val_eff.device
    if theta_g is None:
        th_med = 10.0
        theta_use = torch.full((G,), 10.0, dtype=torch.float32, device=device)
    else:
        th_med = float(torch.median(theta_g.clamp(min=1.0, max=500.0)).clamp(min=2.0, max=50.0).item())
        theta_use = theta_g

    t_nz, cm, v_tot, v_win, L_safe, L_ref = _anscombe_nb_stats(
        row, col, val_eff, batch_idx, n_batches, N, G, th_med, L_ref=None
    )

    p_glob = torch.zeros(G, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(p_glob, col, val_eff)
    p_glob = p_glob / L_safe.sum().clamp(min=1.0)

    nz_c = torch.bincount(col.long(), minlength=G)
    w_g, n_sel = _wiener_gene_weights(cm, v_win, v_tot, nz_c)

    D_csr, D_csr_T = _build_int32_csr_pair(row, col, t_nz * w_g[col.long()], N, G)
    cm_w = cm * w_g

    def mv(V: torch.Tensor) -> torch.Tensor:
        return torch.matmul(D_csr, V) - (cm_w @ V)[None, :]

    def mvt(U: torch.Tensor) -> torch.Tensor:
        return torch.matmul(D_csr_T, U) - cm_w[:, None] * U.sum(dim=0, keepdim=True)

    K_cap = min(50, max(2, min(N, G) - 2))
    k_try = min(K_fixed, K_cap) if K_fixed is not None else K_cap
    r_sub = min(k_try + 14, max(2, min(N, G) - 1))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 31)
    Omega = torch.randn((G, r_sub), dtype=torch.float32, device=device, generator=gen)
    Q, _ = torch.linalg.qr(mv(Omega), mode="reduced")
    for _ in range(3):
        Qz, _ = torch.linalg.qr(mvt(Q), mode="reduced")
        Q, _ = torch.linalg.qr(mv(Qz), mode="reduced")
    B_mat = mvt(Q).T
    U_b, S_vals, Vh = torch.linalg.svd(B_mat, full_matrices=False)
    U_full = Q @ U_b
    V_full = Vh.T
    del D_csr, D_csr_T, t_nz

    tau_null = 0.0
    K_raw = k_try
    if K_fixed is not None:
        K_star = min(K_fixed, S_vals.numel())
    elif compute_null:
        edges = _sample_exact_nb_null_edges(L_safe, p_glob, theta_use, th_med, L_ref, N, G, n_draws=3, seed=seed)
        if edges is not None:
            s0_norm, s1_norm = edges
            wiener_data = w_g * torch.sqrt(v_tot.clamp(min=1e-6))
            e_data = max(float((wiener_data ** 2).sum().item()), 1.0)
            scale_d = math.sqrt(float(N)) + math.sqrt(e_data)
            s0_edge = s0_norm * scale_d
            s1_edge = s1_norm * scale_d
            m_cmp = min(K_cap, S_vals.numel())
            tau_vec = torch.full((m_cmp,), s1_edge, dtype=S_vals.dtype, device=device)
            tau_vec[0] = s0_edge
            tau_null = s1_edge
            K_raw = int((S_vals[:m_cmp] > 1.08 * tau_vec).sum().item())
            K_star = max(2, min(K_cap, K_raw))
        else:
            K_star = min(K_cap, S_vals.numel())
    else:
        K_star = min(K_cap, S_vals.numel())

    K_star = min(K_star, S_vals.numel())
    U_k = U_full[:, :K_star]
    S_k = S_vals[:K_star]
    V_k = V_full[:, :K_star]
    Z = U_k * S_k[None, :]

    return {
        "Z": Z,
        "U": U_k,
        "S": S_k,
        "V": V_k,
        "cm_w": cm_w,
        "w_g": w_g,
        "th_med": th_med,
        "L_ref": L_ref,
        "L": L_safe,
        "K_star": K_star,
        "K_raw": K_raw,
        "tau_null": tau_null,
        "n_selected_genes": n_sel,
    }


def project_anscombe_nb_frozen(
    row_q: torch.Tensor,
    col_q: torch.Tensor,
    val_eff_q: torch.Tensor,
    N_q: int,
    spec_state: dict,
    recenter_cohort: bool = False,
):
    """Exact O(nnz * K*) frozen linear projection onto the Anscombe-NB basis."""
    device = val_eff_q.device
    V = spec_state["V"]
    K = V.shape[1]
    cm_w = spec_state["cm_w"]
    w_g = spec_state["w_g"]
    th_med = float(spec_state["th_med"])
    L_ref = float(spec_state["L_ref"])

    L_q = torch.zeros(N_q, dtype=torch.float32, device=device)
    _chunked_scatter_add_1d(L_q, row_q, val_eff_q)
    L_qs = L_q.clamp(min=1.0)
    sc_q = L_ref / L_qs
    inv_th = 1.0 / max(th_med, 1.0)
    c_th = 2.0 * math.sqrt(max(th_med, 1.0))

    Z_q = torch.zeros((N_q, K), dtype=torch.float32, device=device)
    nnz_q = row_q.numel()
    for s0 in range(0, nnz_q, 8_000_000):
        e0 = min(nnz_q, s0 + 8_000_000)
        rs = row_q[s0:e0].long()
        cs = col_q[s0:e0].long()
        vs = val_eff_q[s0:e0]
        ts = c_th * torch.asinh(torch.sqrt((vs * sc_q[rs] * inv_th).clamp(min=0.0))) * w_g[cs]
        Z_q.index_add_(0, rs, V[cs] * ts[:, None])
    Z_q = Z_q - (cm_w @ V)[None, :]
    if recenter_cohort and N_q >= 2:
        Z_q = Z_q - Z_q.mean(dim=0, keepdim=True)
    return Z_q, L_qs


def estimate_conditional_eb_dispersion_from_clusters(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    batch_idx: torch.Tensor,
    L_eff: torch.Tensor,
    M: int,
    B: int,
    G: int,
) -> torch.Tensor:
    """Conditional Empirical-Bayes NB overdispersion theta_g with Bessel df correction."""
    device = val_eff.device
    sb = batch_idx * M + state_idx
    SB = B * M
    L_sb = torch.zeros(SB, dtype=torch.float32, device=device)
    L_sb.scatter_add_(0, sb, L_eff)
    L2_sb = torch.zeros(SB, dtype=torch.float32, device=device)
    L2_sb.scatter_add_(0, sb, L_eff * L_eff)

    nnz = row.numel()
    chunk = 16_000_000
    s_x = torch.zeros(G, dtype=torch.float64, device=device)
    s_x2 = torch.zeros(G, dtype=torch.float64, device=device)
    sum_mu2 = torch.zeros(G, dtype=torch.float64, device=device)
    sum_xmu = torch.zeros(G, dtype=torch.float64, device=device)

    for b in range(B):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        if idx_b.numel() == 0:
            continue
        Y_mg = torch.zeros((M, G), dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            Y_mg.view(-1).scatter_add_(0, state_idx[r_b] * G + c_b, val_eff[s0:e0][mb])

        L_bm = L_sb[b * M : (b + 1) * M].clamp(min=1.0)
        L2_bm = L2_sb[b * M : (b + 1) * M]
        P_mg = Y_mg / L_bm[:, None]
        sum_mu2 += ((P_mg.double() ** 2) * L2_bm.double()[:, None]).sum(dim=0)

        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            v_b = val_eff[s0:e0][mb].double()
            mu_b = L_eff[r_b].double() * P_mg[state_idx[r_b], c_b].double()
            s_x.scatter_add_(0, c_b, v_b)
            s_x2.scatter_add_(0, c_b, v_b * v_b)
            sum_xmu.scatter_add_(0, c_b, v_b * mu_b)

    n_tot_c = float(L_eff.shape[0])
    n_occ = float(torch.count_nonzero(L_sb).item())
    bessel = n_tot_c / max(n_tot_c - n_occ, 1.0)
    ss_res = ((s_x2 - 2.0 * sum_xmu + sum_mu2) * bessel).clamp(min=0.0)
    alpha_raw = ((ss_res - s_x) / sum_mu2.clamp(min=1e-6)).float()
    valid = (s_x >= 20.0) & (sum_mu2 > 1e-3) & (alpha_raw > 1e-4) & (alpha_raw < 50.0)
    n_val = int(valid.sum().item())
    w_hp = float(n_val) / (float(n_val) + 10.0)
    if n_val > 0:
        log_a = torch.log(alpha_raw[valid])
        mu_emp = float(torch.median(log_a).clamp(-5.0, 2.0).item())
        mad = float((torch.median(torch.abs(log_a - mu_emp)) * 1.4826).item())
        tau2_emp = max(0.05, min(1.5, mad * mad))
    else:
        mu_emp, tau2_emp = -2.3, 0.5
    mu_prior = w_hp * mu_emp + (1.0 - w_hp) * (-2.3)
    tau2 = w_hp * tau2_emp + (1.0 - w_hp) * 0.5

    var_est = (2.0 / s_x.clamp(min=2.0)).float()
    w = tau2 / (tau2 + var_est)
    log_a_raw = torch.log(alpha_raw.clamp(min=1e-4, max=50.0))
    alpha_eb = torch.exp(w * log_a_raw + (1.0 - w) * mu_prior)
    return (1.0 / alpha_eb.clamp(min=1e-3, max=1.0)).clamp(min=1.0, max=1000.0)
