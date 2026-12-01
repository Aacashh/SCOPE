"""MIMO-Adaptive Dual-Gain SCOPE-FD selector with causal CSI and cycle lookahead."""
from __future__ import annotations

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exps / exps.sum(axis=-1, keepdims=True)


def _center(logits: np.ndarray) -> np.ndarray:
    return logits - logits.mean(axis=-1, keepdims=True)


def _mean_downlink(server: np.ndarray, variance: float, round_idx: int) -> np.ndarray:
    """Estimate E[softmax(server + w)] using 16 antithetic Gaussian pairs."""
    if variance <= 0:
        return _softmax(server)
    rng = np.random.default_rng(np.random.SeedSequence([12491, round_idx]))
    noise = rng.standard_normal((16, *server.shape)) * np.sqrt(variance)
    return (_softmax(server + noise) + _softmax(server - noise)).sum(axis=0) / 32.0


def _batch_score_cohorts(
    cohorts,
    v_hat: np.ndarray,
    mass: np.ndarray,
    rms: np.ndarray,
    p: np.ndarray,
    p_self: float,
    gains: np.ndarray,
    beta: np.ndarray,
    rho_eff: np.ndarray,
    gram_hat: np.ndarray | None,
    scale_base: float,
    margin: int,
    moment_ratio: float,
    dl_scale_t2: float,
    J_srv_sq: float,
    c_srv_bar: float,
    variant: str,
    use_lookahead: bool,
    sum_mv_d0: np.ndarray | None,
    sum_m_d0: float,
    sum_inv_beta_d0: float,
    lam_rem: float,
    rem_scale: float,
    T: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized scoring of candidate cohorts (may be full size K or partial size s <= K)."""
    rows = np.asarray(cohorts, dtype=int)
    n_cohorts, cur_k = rows.shape
    risk_cyc = np.empty(n_cohorts, dtype=float)
    benefit = np.empty(n_cohorts, dtype=float)
    radio_cost = np.empty(n_cohorts, dtype=float)

    block = max(1, min(64, 1_500_000 // max(1, cur_k * int(np.prod(v_hat.shape[1:])))))
    has_hat_h = gram_hat is not None and bool(np.any(rho_eff > 0.0))
    idx_k = np.arange(cur_k)

    for start in range(0, n_cohorts, block):
        b_rows = rows[start:start + block]
        b_len = len(b_rows)
        b_mass = mass[b_rows]
        weights = b_mass / b_mass.sum(axis=-1, keepdims=True)
        combined = np.einsum("bk,bkac->bac", weights, v_hat[b_rows])
        log_q = combined - np.logaddexp.reduce(combined, axis=-1, keepdims=True)
        kl = p_self - (p * log_q).sum(axis=-1).mean(axis=-1)
        q = np.exp(log_q)

        b_rms = rms[b_rows]
        b_beta = beta[b_rows]
        if has_hat_h:
            G_batch = gram_hat[b_rows[:, :, None], b_rows[:, None, :]].copy()
            diag_reg = margin * ((1.0 - rho_eff[b_rows] ** 2) * b_beta)
            G_batch[:, idx_k, idx_k] += diag_reg
            try:
                G_inv = np.linalg.inv(G_batch)
                G_inv_real = G_inv.real
                tr_inv = np.trace(G_inv_real, axis1=-2, axis2=-1)
                coeff = weights * b_rms
                mu_ul = scale_base * np.einsum("bk,bkj,bj->b", coeff, G_inv_real, coeff)
            except np.linalg.LinAlgError:
                diag_inv = 1.0 / (margin * b_beta)
                tr_inv = diag_inv.sum(axis=-1)
                mu_ul = scale_base * ((weights * b_rms) ** 2 * diag_inv).sum(axis=-1)
        else:
            diag_inv = 1.0 / (margin * b_beta)
            tr_inv = diag_inv.sum(axis=-1)
            mu_ul = scale_base * ((weights * b_rms) ** 2 * diag_inv).sum(axis=-1)

        mu_ul = np.maximum(0.0, mu_ul)
        if variant == "zero_radio_penalty" or scale_base <= 0.0:
            mu_ul = np.zeros(b_len, dtype=float)

        universal = mu_ul * (1.0 - 1.0 / q.shape[-1]) / 2.0
        penalty = universal
        if scale_base > 0.0 and variant != "zero_radio_penalty" and np.isfinite(moment_ratio):
            curvature = (1.0 - (q ** 2).sum(axis=-1)).mean(axis=-1)
            span_sq = (np.ptp(q, axis=-1) ** 2).mean(axis=-1)
            bound = (
                mu_ul * curvature / 2.0
                + (mu_ul ** 2) * moment_ratio * span_sq / 8.0
            )
            penalty = np.minimum(universal, bound)

        r_imm = kl + penalty

        if use_lookahead and sum_mv_d0 is not None:
            rem_mass = np.maximum(1e-12, sum_m_d0 - b_mass.sum(axis=-1))
            rem_mv = sum_mv_d0[None, :, :] - np.einsum("bk,bkac->bac", b_mass, v_hat[b_rows])
            v_u = rem_mv / rem_mass[:, None, None]
            log_qu = v_u - np.logaddexp.reduce(v_u, axis=-1, keepdims=True)
            kl_u = p_self - (p * log_qu).sum(axis=-1).mean(axis=-1)
            if scale_base > 0.0 and variant != "zero_radio_penalty":
                q_u = np.exp(log_qu)
                curv_u = (1.0 - (q_u ** 2).sum(axis=-1)).mean(axis=-1)
                sub_inv_beta = ((b_mass * b_rms) ** 2 / b_beta).sum(axis=-1)
                rem_inv_beta = np.maximum(0.0, sum_inv_beta_d0 - sub_inv_beta)
                mu_rem = rem_scale * rem_inv_beta / (rem_mass ** 2)
                r_rem = kl_u + 0.5 * mu_rem * curv_u
            else:
                r_rem = kl_u
            r_total = r_imm + lam_rem * r_rem
        else:
            r_total = r_imm

        if dl_scale_t2 > 0.0 and variant != "zero_radio_penalty":
            psi_dl = 0.25 * np.minimum(c_srv_bar, dl_scale_t2 * tr_inv * J_srv_sq)
        else:
            psi_dl = np.zeros(b_len, dtype=float)

        end = start + b_len
        risk_cyc[start:end] = r_total
        benefit[start:end] = gains[b_rows].mean(axis=-1) - psi_dl
        radio_cost[start:end] = mu_ul + psi_dl

    return risk_cyc, benefit, radio_cost


def _choose_final(
    risk: np.ndarray,
    benefit: np.ndarray,
    radio_cost: np.ndarray,
    variant: str,
    omega_r: float,
) -> int:
    if variant == "server_only":
        return int(np.argmin(risk))
    if variant == "recipient_only":
        return int(np.argmax(benefit))
    if variant == "radio_only":
        return int(np.argmin(radio_cost))

    improvements = np.column_stack((risk[0] - risk, benefit - benefit[0]))
    viable = (improvements[:, 0] >= -1e-12) & (improvements[:, 1] >= -1e-12)
    if not viable.any():
        return 0
    v_imp = np.maximum(0.0, improvements[viable])
    dr_max = float(v_imp[:, 0].max())
    db_max = float(v_imp[:, 1].max())
    has_r = dr_max > 1e-12
    has_b = db_max > 1e-12
    if not has_r and not has_b:
        return 0

    best_idx = 0
    best_score = -1.0
    for idx in np.flatnonzero(viable):
        dr = max(0.0, float(improvements[idx, 0]))
        db = max(0.0, float(improvements[idx, 1]))
        if has_r and has_b:
            score = omega_r * (dr / dr_max) + (1.0 - omega_r) * (db / db_max)
        elif has_r:
            score = dr / dr_max
        else:
            score = db / db_max
        if score > best_score + 1e-15 or (abs(score - best_score) <= 1e-15 and idx < best_idx):
            best_score = score
            best_idx = int(idx)
    return best_idx


def select_clients(round_idx, K, clients, history, rng, time_budget=None, device=None, **kwargs):
    if not clients or K <= 0:
        return [], None, {}
    ordered = sorted(clients, key=lambda c: c.id)
    N = len(ordered)
    ids = np.array([c.id for c in ordered], dtype=int)
    counts = np.array([c.participation_count for c in ordered], dtype=int)
    mass = np.array([max(1.0, float(c.data_size)) for c in ordered], dtype=float)
    k = min(int(K), N)
    baseline = tuple(sorted(np.lexsort((ids, counts))[:k].tolist()))

    ctx = (history or {}).get("state", {}).get("scope_gain_context", {})
    cache = ctx.get("client_logits", {})
    variant = str(ctx.get("variant", "default"))
    T = float(ctx.get("temperature", 1.0))
    if T <= 0:
        T = 1.0

    diag = {
        "status": "forced",
        "forecast_clients": len(cache),
        "candidate_count": 1,
        "server_risk_reduction": 0.0,
        "client_gain_increase": 0.0,
        "changed": False,
        "variant": variant,
    }

    c_min = int(counts.min())
    d0 = np.flatnonzero(counts == c_min)
    if len(d0) >= k:
        locked: tuple[int, ...] = ()
        pool = d0
        pick_k = k
    else:
        locked = tuple(sorted(d0.tolist()))
        pool = np.flatnonzero(counts == c_min + 1)
        pick_k = k - len(locked)

    if len(pool) <= pick_k:
        selected_ids = ids[list(baseline)].tolist()
        chosen_set = set(selected_ids)
        return selected_ids, [float(c.id in chosen_set) for c in clients], {"scope_gain_diag": diag}

    # --- Model outputs & MMSE anchor logit denoising ---
    server_logits = ctx.get("server_logits")
    if server_logits is not None:
        A, C = np.asarray(server_logits).shape
        v_srv = _center(np.asarray(server_logits, dtype=float)) / T
        tau_srv_sq = max(float(np.var(v_srv)), 0.25)
    elif cache:
        sample_arr = np.asarray(next(iter(cache.values())), dtype=float)
        A, C = sample_arr.shape
        v_srv = np.zeros((A, C), dtype=float)
        tau_srv_sq = 1.0
    else:
        A, C = (1, 10)
        v_srv = np.zeros((A, C), dtype=float)
        tau_srv_sq = 1.0

    v_hat = np.empty((N, A, C), dtype=float)
    rx_vars = ctx.get("client_rx_var", {})
    for i, c in enumerate(ordered):
        if c.id in cache:
            v_rx = _center(np.asarray(cache[c.id], dtype=float)) / T
            rx_var = float(rx_vars.get(c.id, 0.0))
            lam = rx_var / (tau_srv_sq + rx_var) if server_logits is not None else 0.0
            v_hat[i] = (1.0 - lam) * v_rx + lam * v_srv
        else:
            v_hat[i] = v_srv

    rms_map = ctx.get("client_rms", {})
    seen_rms = [float(rms_map[c.id]) for c in ordered if c.id in rms_map]
    default_rms = float(np.median(seen_rms)) if seen_rms else 1.0
    rms = np.array([float(rms_map.get(c.id, default_rms)) for c in ordered], dtype=float)

    p = _softmax(np.einsum("n,nac->ac", mass / mass.sum(), v_hat))
    log_p = np.log(p.clip(min=np.finfo(float).tiny))
    p_self = float((p * log_p).sum(axis=-1).mean())

    # --- Wireless parameters & causal admission CSI ---
    M = int(ctx.get("n_bs_antennas", max(k + 1, 64)))
    margin = max(1, M - k)
    moment_ratio = margin / (margin - 1) if margin > 1 else np.inf
    beta = np.asarray(ctx.get("beta"), dtype=float) if ctx.get("beta") is not None else np.ones(N, dtype=float)
    rho_eff = np.asarray(ctx.get("rho_eff"), dtype=float) if ctx.get("rho_eff") is not None else np.zeros(N, dtype=float)
    hat_h = ctx.get("hat_h")
    gram_hat = (np.asarray(hat_h).conj() @ np.asarray(hat_h).T) if (hat_h is not None and np.any(rho_eff > 0.0)) else None

    ul_var_scale = float(ctx.get("ul_variance_scale", 0.0))
    if ctx.get("spatial_zf"):
        # ul_variance_scale = 1 / (2 * snr_ul * margin); scale_base = 1 / (2 * snr_ul * T^2)
        scale_base = (ul_var_scale * margin) / (T ** 2)
    else:
        scale_base = (ul_var_scale * margin) / (T ** 2)
    if variant == "zero_radio_penalty":
        scale_base = 0.0

    dl_var = float(ctx.get("dl_noise_variance", 0.0)) / (T ** 2)
    dl_scale_raw = float(ctx.get("dl_noise_scale", 0.0))
    dl_scale_t2 = (dl_scale_raw / (T ** 2)) if (server_logits is not None and ctx.get("spatial_zf_dl")) else 0.0

    if server_logits is not None:
        d0_dl = _mean_downlink(v_srv, dl_var, round_idx)
        currents = _softmax(v_hat)
        directions = currents - d0_dl[None, :, :]
        alignments = ((currents - p[None, :, :]) * directions).sum(axis=-1)
        step_costs = (directions ** 2).sum(axis=-1) / 4.0
        gains = (alignments - step_costs).mean(axis=-1)
        q_srv = _softmax(v_srv)
        q2_sum = (q_srv ** 2).sum(axis=-1)
        q3_sum = (q_srv ** 3).sum(axis=-1)
        J_srv_sq = float((q2_sum - 2.0 * q3_sum + q2_sum ** 2).mean())
        c_srv_bar = float((1.0 - q2_sum).mean())
    else:
        gains = np.zeros(N, dtype=float)
        J_srv_sq = 0.0
        c_srv_bar = 0.0

    use_lookahead = (len(d0) > k) and (variant != "no_lookahead") and (len(locked) == 0)
    if use_lookahead:
        sum_mv_d0 = (mass[d0, None, None] * v_hat[d0]).sum(axis=0)
        sum_m_d0 = float(mass[d0].sum())
        sum_inv_beta_d0 = float(((mass[d0] * rms[d0]) ** 2 / beta[d0]).sum())
        lam_rem = 0.5 * k / (len(d0) - k)
        rem_scale = scale_base * (len(d0) - k) / (k * margin)
    else:
        sum_mv_d0 = None
        sum_m_d0 = 0.0
        sum_inv_beta_d0 = 0.0
        lam_rem = 0.0
        rem_scale = 0.0

    omega_r = 0.85 - 0.30 * (1.0 - min(len(d0), N) / float(N))

    def score_list(cohorts):
        return _batch_score_cohorts(
            cohorts=cohorts,
            v_hat=v_hat,
            mass=mass,
            rms=rms,
            p=p,
            p_self=p_self,
            gains=gains,
            beta=beta,
            rho_eff=rho_eff,
            gram_hat=gram_hat,
            scale_base=scale_base,
            margin=margin,
            moment_ratio=moment_ratio,
            dl_scale_t2=dl_scale_t2,
            J_srv_sq=J_srv_sq,
            c_srv_bar=c_srv_bar,
            variant=variant,
            use_lookahead=use_lookahead,
            sum_mv_d0=sum_mv_d0,
            sum_m_d0=sum_m_d0,
            sum_inv_beta_d0=sum_inv_beta_d0,
            lam_rem=lam_rem,
            rem_scale=rem_scale,
            T=1.0,
        )

    # --- Multi-slot greedy seed construction inside active tier `pool` ---
    pool_list = pool.tolist()
    seed_cohorts = {baseline}

    def greedy_build(mode: str) -> tuple[int, ...]:
        chosen_p: list[int] = []
        rem_p = list(pool_list)
        for _ in range(pick_k):
            trials = [tuple(sorted((*locked, *chosen_p, cand))) for cand in rem_p]
            # Evaluate partial cohorts without residual lookahead until full size K
            r_p, b_p, rad_p = _batch_score_cohorts(
                cohorts=trials,
                v_hat=v_hat,
                mass=mass,
                rms=rms,
                p=p,
                p_self=p_self,
                gains=gains,
                beta=beta,
                rho_eff=rho_eff,
                gram_hat=gram_hat,
                scale_base=scale_base,
                margin=max(1, M - len(trials[0])),
                moment_ratio=moment_ratio,
                dl_scale_t2=dl_scale_t2,
                J_srv_sq=J_srv_sq,
                c_srv_bar=c_srv_bar,
                variant=variant,
                use_lookahead=(use_lookahead and len(trials[0]) == k),
                sum_mv_d0=sum_mv_d0,
                sum_m_d0=sum_m_d0,
                sum_inv_beta_d0=sum_inv_beta_d0,
                lam_rem=lam_rem,
                rem_scale=rem_scale,
                T=1.0,
            )
            if mode == "risk":
                pick_idx = int(np.argmin(r_p))
            elif mode == "benefit":
                pick_idx = int(np.argmax(b_p))
            elif mode == "radio":
                pick_idx = int(np.argmin(rad_p))
            else:
                r_span = max(1e-12, float(r_p.max() - r_p.min()))
                b_span = max(1e-12, float(b_p.max() - b_p.min()))
                joint = omega_r * (r_p - r_p.min()) / r_span - (1.0 - omega_r) * (b_p - b_p.min()) / b_span
                pick_idx = int(np.argmin(joint))
            chosen_p.append(rem_p.pop(pick_idx))
        return tuple(sorted((*locked, *chosen_p)))

    if variant == "radio_only":
        seed_cohorts.add(greedy_build("radio"))
    elif variant == "server_only":
        seed_cohorts.add(greedy_build("risk"))
    elif variant == "recipient_only":
        seed_cohorts.add(greedy_build("benefit"))
    else:
        seed_cohorts.add(greedy_build("risk"))
        seed_cohorts.add(greedy_build("benefit"))
        seed_cohorts.add(greedy_build("mix"))

    # --- Up to 2 passes of 1-swap local search inside `pool` ---
    if len(pool_list) > 35:
        # Cap swap targets cleanly for large N (e.g. N=100, K=20)
        pool_arr = np.asarray(pool_list, dtype=int)
        proxy = (
            (gains[pool_arr] - gains[pool_arr].mean()) / max(1e-9, gains[pool_arr].std())
            - (rms[pool_arr] ** 2 / beta[pool_arr]) / max(1e-9, np.std(rms[pool_arr] ** 2 / beta[pool_arr]))
        )
        top_idx = pool_arr[np.argsort(-proxy)[:24]].tolist()
        swap_targets = sorted(set(top_idx).union(c for s in seed_cohorts for c in s if c in set(pool_list)))
    else:
        swap_targets = pool_list

    pool_set = set(pool_list)
    evaluated: dict[tuple[int, ...], tuple[float, float, float]] = {}

    def eval_and_cache(cands: list[tuple[int, ...]]) -> None:
        missing = [c for c in cands if c not in evaluated]
        if not missing:
            return
        r_m, b_m, rad_m = score_list(missing)
        for c, rv, bv, radv in zip(missing, r_m, b_m, rad_m):
            evaluated[c] = (float(rv), float(bv), float(radv))

    frontier = list(seed_cohorts)
    eval_and_cache(frontier)
    for _ in range(2):
        neighbors = set()
        for coh in frontier:
            c_set = set(coh)
            mutable = [x for x in coh if x in pool_set]
            for old in mutable:
                for new in swap_targets:
                    if new not in c_set:
                        neighbors.add(tuple(sorted(c_set.difference([old]).union([new]))))
        new_cands = [c for c in neighbors if c not in evaluated]
        if not new_cands:
            break
        eval_and_cache(new_cands)
        # Advance frontier using top-2 best seeds under the variant objective
        all_cands = [baseline, *[c for c in evaluated if c != baseline]]
        r_all = np.array([evaluated[c][0] for c in all_cands])
        b_all = np.array([evaluated[c][1] for c in all_cands])
        rad_all = np.array([evaluated[c][2] for c in all_cands])
        best_now = _choose_final(r_all, b_all, rad_all, variant, omega_r)
        frontier = [all_cands[best_now]]

    cohorts_list = [baseline, *[c for c in sorted(evaluated) if c != baseline]]
    risk = np.array([evaluated[c][0] for c in cohorts_list], dtype=float)
    benefit = np.array([evaluated[c][1] for c in cohorts_list], dtype=float)
    radio_cost = np.array([evaluated[c][2] for c in cohorts_list], dtype=float)

    best_idx = _choose_final(risk, benefit, radio_cost, variant, omega_r)
    chosen = cohorts_list[best_idx]
    selected_ids = ids[list(chosen)].tolist()
    chosen_set = set(selected_ids)

    diag.update(
        status="optimized",
        changed=(chosen != baseline),
        candidate_count=len(cohorts_list),
        server_risk_reduction=float(risk[0] - risk[best_idx]),
        client_gain_increase=float(benefit[best_idx] - benefit[0]),
        debt_server_risk=float(risk[0]),
        selected_server_risk=float(risk[best_idx]),
        debt_client_gain=float(benefit[0]),
        selected_client_gain=float(benefit[best_idx]),
        omega_r=float(omega_r),
    )
    return selected_ids, [float(c.id in chosen_set) for c in clients], {"scope_gain_diag": diag}
