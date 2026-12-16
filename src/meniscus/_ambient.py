"""Continuous Empirical-Bayes Hurdle-NB Spike-and-Slab sparse ambient RNA decontamination."""
from __future__ import annotations

import math
import numpy as np
import torch


def merge_states_by_chi2_jsd(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    M: int,
    G: int,
):
    """Merge micro-states via equal-weight JSD excess above finite-sample chi-squared null plus 0.025 nats floor."""
    device = val_eff.device
    nnz = row.numel()
    chunk = 16_000_000
    Y_mg = torch.zeros((M, G), dtype=torch.float32, device=device)
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        r_s = row[s0:e0].long()
        c_s = col[s0:e0].long()
        Y_mg.view(-1).scatter_add_(0, state_idx[r_s] * G + c_s, val_eff[s0:e0] * singlet_w[r_s])

    g_tot = Y_mg.sum(dim=0)
    act_g = torch.nonzero(g_tot >= 5.0, as_tuple=False).squeeze(-1)
    if act_g.numel() == 0:
        return torch.zeros_like(state_idx), 1
    Y_sub = Y_mg[:, act_g].cpu().numpy().astype(np.float64)
    totals = Y_sub.sum(axis=1)
    active = [m for m in range(M) if totals[m] > 1.0]
    if len(active) <= 1:
        return torch.zeros_like(state_idx), 1

    groups = [[m] for m in active]
    g_counts = [Y_sub[m].copy() for m in active]

    def excess_jsd(c1: np.ndarray, c2: np.ndarray) -> float:
        L1 = float(c1.sum())
        L2 = float(c2.sum())
        p1 = (c1 + 1e-6) / (L1 + 1e-6 * len(c1))
        p2 = (c2 + 1e-6) / (L2 + 1e-6 * len(c2))
        mid = 0.5 * (p1 + p2)
        d = float(0.5 * (np.sum(p1 * np.log(p1 / mid)) + np.sum(p2 * np.log(p2 / mid))))
        df = max(float(np.sum((c1 + c2) >= 5.0)) - 1.0, 1.0)
        jsd_null = (df + 3.0 * math.sqrt(2.0 * df)) / max(2.0 * (L1 + L2), 2.0)
        return d - (jsd_null + 0.025)

    while len(groups) > 1:
        best_ex = 1e9
        best_pair = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                ex = excess_jsd(g_counts[i], g_counts[j])
                if ex < best_ex:
                    best_ex = ex
                    best_pair = (i, j)
        if best_ex >= 0.0 or best_pair is None:
            break
        i, j = best_pair
        groups[i] = groups[i] + groups[j]
        g_counts[i] = g_counts[i] + g_counts[j]
        groups.pop(j)
        g_counts.pop(j)

    map_arr = np.zeros(M, dtype=np.int64)
    for new_id, members in enumerate(groups):
        for m in members:
            map_arr[m] = new_id
    map_t = torch.as_tensor(map_arr, dtype=torch.long, device=device)
    return map_t[state_idx], len(groups)


# Backward-compatible alias
merge_states_by_bic_jsd = merge_states_by_chi2_jsd


def decontaminate_ambient_spike_slab(
    row: torch.Tensor,
    col: torch.Tensor,
    val_eff: torch.Tensor,
    state_idx: torch.Tensor,
    singlet_w: torch.Tensor,
    batch_idx: torch.Tensor,
    L_eff: torch.Tensor,
    theta_g: torch.Tensor,
    M: int,
    B: int,
    G: int,
    empty_profile: np.ndarray | None = None,
    phi_b: torch.Tensor | None = None,
    n_em: int = 6,
):
    """Unified continuous Hurdle-NB Spike-and-Slab ambient decontamination.

    Uses the exact Poisson-Jensen binary-detection likelihood (1 - exp(-phi_b * lam_amb),
    robust to stray outlier droplets in small clusters) paired smoothly with the saturated
    NB count-sum likelihood (weighted by q_amb^2), pure Gamma-Poisson posterior shrinkage,
    Quasi-Poisson BIC averaging in empty-droplet mode, and exact Law-of-Total-Expectation
    sparsity-preserving thinning (0 -> 0 identically).
    """
    device = val_eff.device
    N = L_eff.shape[0]
    nnz = row.numel()
    chunk = 16_000_000
    has_empty = empty_profile is not None

    p_bulk = torch.zeros((B, G), dtype=torch.float32, device=device)
    L_actual = torch.zeros(N, dtype=torch.float32, device=device)
    for s0 in range(0, nnz, chunk):
        e0 = min(nnz, s0 + chunk)
        r_s = row[s0:e0].long()
        c_s = col[s0:e0].long()
        v_s = val_eff[s0:e0]
        p_bulk.view(-1).scatter_add_(0, batch_idx[r_s] * G + c_s, v_s)
        L_actual.scatter_add_(0, r_s, v_s)
    p_bulk = p_bulk / p_bulk.sum(dim=1, keepdim=True).clamp(min=1.0)

    if has_empty:
        ep = np.asarray(empty_profile, dtype=np.float64)
        if ep.ndim == 1:
            ep = np.broadcast_to(ep[None, :], (B, G)).copy()
        ep = np.maximum(ep, 0.0)
        p_emp_all = torch.as_tensor(
            ep / np.maximum(ep.sum(axis=1, keepdims=True), 1e-12), dtype=torch.float32, device=device
        )
        p_emp_all = p_emp_all + 1e-10
        p_emp_all = p_emp_all / p_emp_all.sum(dim=1, keepdim=True)
        p_amb = p_emp_all.clone()
    else:
        p_emp_all = None
        p_amb = p_bulk + 1e-10
        p_amb = p_amb / p_amb.sum(dim=1, keepdim=True)

    lin_idx, M_lin = merge_states_by_chi2_jsd(row, col, val_eff, state_idx, singlet_w, M, G)

    a = torch.zeros(N, dtype=torch.float32, device=device)
    s = L_eff.clone().clamp(min=1.0)
    x_cell_nz = val_eff.clone()

    for b in range(B):
        idx_b = torch.nonzero(batch_idx == b, as_tuple=False).squeeze(-1)
        if idx_b.numel() == 0:
            continue
        cb = lin_idx[idx_b]
        wb = singlet_w[idx_b].clamp(min=1e-4)
        Lb = L_eff[idx_b]
        phi_val = float(phi_b[b].item()) if phi_b is not None else 1.0

        N_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        N_bc.scatter_add_(0, cb, wb)
        present_c = N_bc >= 1e-3
        M_present = int(present_c.sum().item())
        L_bc = torch.zeros(M_lin, dtype=torch.float32, device=device)
        L_bc.scatter_add_(0, cb, wb * Lb)
        w_lin = N_bc / (N_bc + 10.0)

        Y_cg = torch.zeros((M_lin, G), dtype=torch.float32, device=device)
        D_cg = torch.zeros((M_lin, G), dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            sw_b = singlet_w[r_b]
            flat = lin_idx[r_b] * G + c_b
            Y_cg.view(-1).scatter_add_(0, flat, val_eff[s0:e0][mb] * sw_b)
            D_cg.view(-1).scatter_add_(0, flat, sw_b)

        P_raw = Y_cg / L_bc.clamp(min=1.0)[:, None]
        g_tot_b = Y_cg.sum(dim=0)
        w_gene = g_tot_b / (g_tot_b + 15.0)
        p_amb_b = p_amb[b].clone()
        mean_L_c = L_bc / N_bc.clamp(min=1.0)
        d_hat = (D_cg / N_bc.clamp(min=1.0)[:, None]).clamp(1e-7, 1.0 - 1e-7)

        r_dep = (p_amb_b[None, :] / P_raw.clamp(min=1e-10) - 1.0).clamp(min=0.0)
        pi_sil_raw = ((r_dep / (r_dep + 1.5)) ** 2) * w_gene[None, :]
        pi_sil_cl = pi_sil_raw.clamp(1e-6, 1.0 - 1e-6)
        log_prior_odds = torch.log(pi_sil_cl / (1.0 - pi_sil_cl))

        w_init = pi_sil_raw * pi_sil_raw
        init_num = (w_init * Y_cg).sum(dim=1)
        init_den = (w_init * N_bc[:, None] * p_amb_b[None, :]).sum(dim=1)
        a_bar_c = torch.minimum((init_num / (init_den + 0.05)).clamp(min=0.0), 0.85 * mean_L_c)

        bic_pen = 0.5 * torch.log(N_bc.clamp(min=2.0) + 1.0)[:, None]
        q_sil = torch.zeros((M_lin, G), dtype=torch.float32, device=device)
        th_row = theta_g[None, :].clamp(min=1.0)

        for _ in range(n_em):
            lam_amb = (a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=1e-8)
            # Exact raw-count Poisson detection upper bound (Jensen's inequality across all NB dispersions)
            q_amb = (1.0 - torch.exp(-(phi_val * lam_amb))).clamp(1e-7, 1.0 - 1e-7)
            ll_det = torch.where(
                d_hat > q_amb,
                D_cg * torch.log(d_hat / q_amb)
                + (N_bc[:, None] - D_cg).clamp(min=0.0) * torch.log((1.0 - d_hat) / (1.0 - q_amb)),
                torch.zeros_like(D_cg),
            )
            mu_amb_cg = (N_bc[:, None] * lam_amb).clamp(min=1e-8)
            eff_th = (N_bc[:, None] * torch.minimum(th_row, torch.full_like(th_row, 2.0))).clamp(min=2.0)
            ll_cnt = torch.where(
                Y_cg > mu_amb_cg,
                Y_cg * torch.log((Y_cg / mu_amb_cg).clamp(min=1.0))
                - (Y_cg + eff_th) * torch.log(((Y_cg + eff_th) / (mu_amb_cg + eff_th)).clamp(min=1.0)),
                torch.zeros_like(Y_cg),
            )
            ll_gain = ll_det + (q_amb * q_amb) * ll_cnt
            q_sil = torch.sigmoid((log_prior_odds + bic_pen + 1.5 - ll_gain).clamp(-20.0, 20.0)) * (r_dep / (r_dep + 0.5))
            q_sil = q_sil * present_c[:, None].float()

            num_c = (q_sil * Y_cg).sum(dim=1)
            den_c = (N_bc[:, None] * q_sil * p_amb_b[None, :]).sum(dim=1)
            a_mle = num_c / (den_c + 1.0)
            w_sh = den_c / (den_c + 5.0)
            a_shared = float(((w_lin * N_bc * a_mle).sum() / (w_lin * N_bc).sum().clamp(min=1e-6)).item())
            a_bar_c = torch.minimum((w_sh * a_mle + (1.0 - w_sh) * a_shared).clamp(min=0.0), 0.85 * mean_L_c)

            if M_present >= 2:
                y_amb_g = (q_sil * Y_cg).sum(dim=0)
                if float(y_amb_g.sum().item()) > 1e-3:
                    Y_endo_cg = (Y_cg - N_bc[:, None] * a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=0.0) * (1.0 - q_sil)
                    P_endo = Y_endo_cg / Y_endo_cg.sum(dim=1, keepdim=True).clamp(min=1.0)
                    w_sil_g = q_sil[present_c].max(dim=0).values * w_gene
                    E_g = ((N_bc * a_bar_c)[:, None] * q_sil).sum(dim=0).clamp(min=1e-6)
                    y_w = y_amb_g * w_sil_g
                    E_w = E_g * w_sil_g
                    omega = N_bc / N_bc.sum().clamp(min=1.0)
                    for _ in range(10):
                        mix = (omega @ P_endo).clamp(min=1e-12)
                        omega = omega * ((P_endo @ (y_w / mix)) / (P_endo @ E_w).clamp(min=1e-8))
                        omega = omega / omega.sum().clamp(min=1e-12)
                    p_lysis = (omega @ P_endo).clamp(min=1e-10)
                    p_lysis = p_lysis / p_lysis.sum()

                    if has_empty:
                        mu_e = (E_w * p_emp_all[b]).clamp(min=1e-10)
                        mu_l = (E_w * p_lysis).clamp(min=1e-10)
                        ys = y_w.sum().clamp(min=1e-8)
                        mu_e = mu_e * (ys / mu_e.sum().clamp(min=1e-8))
                        mu_l = mu_l * (ys / mu_l.sum().clamp(min=1e-8))
                        nz_y = y_w > 1e-8
                        dev_e = float((2.0 * (torch.where(nz_y, y_w * torch.log((y_w / mu_e).clamp(min=1e-12)), torch.zeros_like(y_w)) - (y_w - mu_e))).sum().item())
                        dev_l = float((2.0 * (torch.where(nz_y, y_w * torch.log((y_w / mu_l).clamp(min=1e-12)), torch.zeros_like(y_w)) - (y_w - mu_l))).sum().item())
                        n_eff_g = max(float(w_sil_g.sum().item()), 2.0)
                        phi_sil = max(1.0, dev_l / max(n_eff_g - float(M_present), 1.0))
                        delta_bic = (dev_e - dev_l) / phi_sil - float(max(M_present - 1, 1)) * math.log(max(float(ys.item()), 2.0))
                        w_data = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 0.5 * delta_bic))))
                        p_amb_b = (1.0 - w_data) * p_emp_all[b] + w_data * p_lysis
                        p_amb_b = p_amb_b / p_amb_b.sum().clamp(min=1e-12)
                    else:
                        p_amb_b = p_lysis

            r_dep = (p_amb_b[None, :] / P_raw.clamp(min=1e-10) - 1.0).clamp(min=0.0)
            pi_sil_raw = ((r_dep / (r_dep + 1.5)) ** 2) * w_gene[None, :]
            pi_sil_cl = pi_sil_raw.clamp(1e-6, 1.0 - 1e-6)
            log_prior_odds = torch.log(pi_sil_cl / (1.0 - pi_sil_cl))

        p_amb[b] = p_amb_b

        obs_sil_glob = torch.zeros(N, dtype=torch.float32, device=device)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            obs_sil_glob.scatter_add_(0, r_b, val_eff[s0:e0][mb] * q_sil[lin_idx[r_b], c_b])
        obs_sil_b = obs_sil_glob[idx_b]
        mass_sil_i = (q_sil * p_amb_b[None, :]).sum(dim=1)[cb]

        log_L_b = torch.log(Lb.clamp(min=1.0))
        mu_logL_c = torch.zeros(M_lin, dtype=torch.float32, device=device)
        mu_logL_c.scatter_add_(0, cb, wb * log_L_b)
        mu_logL_c = mu_logL_c / N_bc.clamp(min=1.0)
        d_logL = log_L_b - mu_logL_c[cb]

        w_cell_reg = (obs_sil_b / (obs_sil_b + 1.0)) * (mass_sil_i / (mass_sil_i + 1e-3))
        log_a_emp = torch.log((obs_sil_b / mass_sil_i.clamp(min=1e-6)).clamp(min=0.5))
        w_sum = w_cell_reg.sum().clamp(min=1e-6)
        ds_mean = (w_cell_reg * d_logL).sum() / w_sum
        la_mean = (w_cell_reg * log_a_emp).sum() / w_sum
        ss_ds = (w_cell_reg * (d_logL - ds_mean) ** 2).sum()
        sp_ds = (w_cell_reg * (d_logL - ds_mean) * (log_a_emp - la_mean)).sum()
        beta_e = float(((sp_ds + 5.0 * 0.5) / (ss_ds + 5.0)).clamp(0.0, 1.0).item())

        prior_log_a = torch.log(a_bar_c[cb].clamp(min=1e-4)) + beta_e * d_logL
        u = prior_log_a.clone()
        u_max = torch.log((0.85 * Lb).clamp(min=1.0))
        for _ in range(4):
            eu = torch.exp(u).clamp(max=1e7)
            g_u = obs_sil_b - eu * mass_sil_i - (u - prior_log_a) * 2.0
            h_u = -(eu * mass_sil_i + 2.0)
            u = torch.minimum((u - g_u / h_u).clamp(min=-10.0), u_max)
        a_b = torch.exp(u)
        s_b = (Lb - a_b).clamp(min=1.0)
        zero_cell = L_actual[idx_b] <= 0.0
        if zero_cell.any():
            a_b[zero_cell] = 0.0
            s_b[zero_cell] = 0.0
        a[idx_b] = a_b
        s[idx_b] = s_b

        # Exact Law-of-Total-Expectation posterior thinning under Spike-and-Slab:
        #   E[X_endo | X] = (1 - q_sil) * X * mu_slab / (mu_slab + mu_amb)
        Y_slab_cg = (Y_cg - N_bc[:, None] * a_bar_c[:, None] * p_amb_b[None, :]).clamp(min=0.0)
        P_slab_cg = Y_slab_cg / Y_slab_cg.sum(dim=1, keepdim=True).clamp(min=1.0)
        for s0 in range(0, nnz, chunk):
            e0 = min(nnz, s0 + chunk)
            r_s = row[s0:e0].long()
            mb = (batch_idx[r_s] == b)
            if not mb.any():
                continue
            r_b = r_s[mb]
            c_b = col[s0:e0][mb].long()
            lb_c = lin_idx[r_b]
            mu_e = s[r_b] * P_slab_cg[lb_c, c_b]
            mu_a = a[r_b] * p_amb_b[c_b]
            frac = ((1.0 - q_sil[lb_c, c_b]) * (mu_e / (mu_e + mu_a).clamp(min=1e-12))).clamp(0.0, 1.0)
            x_cell_nz[s0:e0][mb] = val_eff[s0:e0][mb] * frac

    return {"x_cell_nz": x_cell_nz, "a": a, "s": s, "p_amb": p_amb, "M_lin": M_lin}
