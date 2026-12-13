"""Within-day item trajectory, user-session clock, and cross-search features (v3).

All within-day features are computed strictly within a single day using only
observable feature columns (no targets, no future days), ensuring identical
behavior on train days, validation day 4, and test days.

Cross-day historical features strictly use `past_df` (`day < target_day`) only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _fast_z_arr(values: np.ndarray, group_codes: np.ndarray, n_groups: int) -> np.ndarray:
    v = np.nan_to_num(values.astype(np.float64), nan=0.0)
    cnt = np.bincount(group_codes, minlength=n_groups).astype(np.float64)
    s1 = np.bincount(group_codes, weights=v, minlength=n_groups)
    s2 = np.bincount(group_codes, weights=v * v, minlength=n_groups)
    mean = s1 / np.maximum(cnt, 1.0)
    var = np.maximum(s2 / np.maximum(cnt, 1.0) - mean * mean, 0.0)
    std = np.maximum(np.sqrt(var), 1e-6)
    return ((v - mean[group_codes]) / std[group_codes]).astype(np.float32)


def _gap_to_second_max(values: np.ndarray, group_codes: np.ndarray, n_groups: int) -> np.ndarray:
    """For each row, return value - second_largest_value_in_group (positive iff unique argmax)."""
    v = np.nan_to_num(values.astype(np.float32), nan=-1e9)
    max1 = np.full(n_groups, -1e9, dtype=np.float32)
    max2 = np.full(n_groups, -1e9, dtype=np.float32)
    # Vectorized two-pass max / second-max
    np.maximum.at(max1, group_codes, v)
    is_max1 = v == max1[group_codes]
    # Count how many equal max1 per group
    cnt_max1 = np.bincount(group_codes, weights=is_max1.astype(np.float32), minlength=n_groups)
    # Second max from elements strictly less than max1
    v_nonmax = np.where(is_max1, -1e9, v)
    np.maximum.at(max2, group_codes, v_nonmax)
    # If >=2 items achieve max1, second max equals max1
    eff_max2 = np.where(cnt_max1 >= 2.0, max1, max2)
    # If all items are -1e9 or single item, return 0
    eff_max2_row = eff_max2[group_codes]
    res = np.where(eff_max2_row > -1e8, v - eff_max2_row, 0.0)
    res = np.where(v > -1e8, res, 0.0)
    return res.astype(np.float32)


def _token_overlap(queries: pd.Series, titles: pd.Series) -> np.ndarray:
    q_list = queries.fillna("").astype(str).str.lower().str.split().tolist()
    t_list = titles.fillna("").astype(str).str.lower().str.split().tolist()
    out = np.zeros(len(q_list), dtype=np.float32)
    for i, (q, t) in enumerate(zip(q_list, t_list)):
        if q and t:
            qs = set(q)
            out[i] = len(qs & set(t)) / len(qs)
    return out


def _union_find_components(n: int, edges_u: np.ndarray, edges_v: np.ndarray) -> np.ndarray:
    parent = np.arange(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in zip(edges_u.tolist(), edges_v.tolist()):
        ru, rv = find(u), find(v)
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv
    for i in range(n):
        parent[i] = find(i)
    return parent


def _add_e5_session_and_spillover(d: pd.DataFrame, out: dict[str, np.ndarray]) -> None:
    """Add E5 cosine similarities to next/prev query, next/prev search centroid, and jumped peers."""
    try:
        from .semantic_features import encode_unique
    except Exception:
        return

    title_clean = d["title"].astype("string").str.replace("[скрыто]", "", regex=False).fillna("")
    t_codes, t_vecs = encode_unique(title_clean)
    n = len(d)
    chunk = 32768

    for col, out_col in [("sess_next_q", "title_next_q_e5_cos"), ("sess_prev_q", "title_prev_q_e5_cos")]:
        q_series = d[col].fillna("").astype(str)
        q_codes, q_vecs = encode_unique(q_series)
        res = np.full(n, np.nan, dtype=np.float32)
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            tv = t_vecs[t_codes[sl]]
            qv = q_vecs[q_codes[sl]]
            valid = np.any(tv != 0, axis=1) & np.any(qv != 0, axis=1)
            if valid.any():
                res[sl] = np.where(valid, np.einsum("ij,ij->i", tv, qv), np.nan)
        out[out_col] = res

    sid_codes, sid_uniques = pd.factorize(d["search_id"], sort=False)
    n_sids = len(sid_uniques)
    dim = t_vecs.shape[1]
    centroids = np.zeros((n_sids, dim), dtype=np.float32)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        np.add.at(centroids, sid_codes[sl], t_vecs[t_codes[sl]])
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    centroids = np.divide(centroids, np.maximum(norms, 1e-12), where=norms > 1e-6, out=np.zeros_like(centroids))
    sid_to_idx = pd.Series(np.arange(n_sids, dtype=np.int32), index=sid_uniques)

    for sid_col, out_col in [("sess_next_sid", "title_next_centroid_e5_cos"), ("sess_prev_sid", "title_prev_centroid_e5_cos")]:
        mapped = d[sid_col].map(sid_to_idx)
        res = np.full(n, np.nan, dtype=np.float32)
        valid_sid = mapped.notna().to_numpy()
        idx_arr = mapped.fillna(-1).to_numpy(dtype=np.int32)
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            v = valid_sid[sl]
            if not v.any():
                continue
            tv = t_vecs[t_codes[sl]][v]
            cv = centroids[idx_arr[sl][v]]
            ok = np.any(tv != 0, axis=1) & np.any(cv != 0, axis=1)
            sub_res = np.full(v.sum(), np.nan, dtype=np.float32)
            if ok.any():
                sub_res[ok] = np.einsum("ij,ij->i", tv[ok], cv[ok])
            res_slice = res[sl]
            res_slice[v] = sub_res
            res[sl] = res_slice
        out[out_col] = res

    dp_pos = np.clip(np.nan_to_num(out["dp_next"], nan=0.0), 0.0, 0.2)
    u_dp_pos = np.clip(np.nan_to_num(out["u_dp_next"], nan=0.0), 0.0, 0.2)
    w_jump = np.maximum(dp_pos, 2.0 * u_dp_pos)
    w_jump = np.where(w_jump > 0.008, w_jump, 0.0).astype(np.float32)

    jump_sum = np.zeros((n_sids, dim), dtype=np.float32)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        w = w_jump[sl]
        if (w > 0).any():
            np.add.at(jump_sum, sid_codes[sl], t_vecs[t_codes[sl]] * w[:, None])

    cos_to_jumped = np.full(n, np.nan, dtype=np.float32)
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        tv = t_vecs[t_codes[sl]]
        peer_j = jump_sum[sid_codes[sl]] - tv * w_jump[sl, None]
        pnorm = np.linalg.norm(peer_j, axis=1)
        ok = (pnorm > 1e-6) & np.any(tv != 0, axis=1)
        if ok.any():
            sub = np.full(len(tv), np.nan, dtype=np.float32)
            sub[ok] = np.einsum("ij,ij->i", tv[ok], peer_j[ok]) / pnorm[ok]
            cos_to_jumped[sl] = sub
    out["cos_to_jumped_peers"] = cos_to_jumped


def build_day_session_trajectory_features(day_df: pd.DataFrame, include_e5: bool = True) -> pd.DataFrame:
    """Compute within-day item trajectory and user-session features for a single day (v3)."""
    orig_index = day_df.index
    n = len(day_df)
    d = day_df[[
        "search_id", "item_id", "pctr", "price", "item_age_days",
        "category", "location_id", "user_known", "user_history_present",
        "user_views_7d", "user_logcat_views_7d", "user_logcat_hours_since_view",
        "user_logcat_median_view_price_7d", "query", "title",
    ]].copy().reset_index(drop=True)
    d["_orig_pos"] = np.arange(n, dtype=np.int64)

    eps = 1e-5
    pctr_clip = d["pctr"].astype("float64").clip(eps, 1.0 - eps)
    d["_logit"] = np.log(pctr_clip / (1.0 - pctr_clip)).astype("float32")
    d["_log_price"] = np.log1p(d["price"].clip(lower=0)).astype("float32")

    gs0 = d.groupby("search_id", sort=False)
    d["_q_pctr_mean"] = gs0["pctr"].transform("mean").astype("float32")
    d["_q_pctr_med"] = gs0["pctr"].transform("median").astype("float32")
    d["_q_pctr_std"] = gs0["pctr"].transform("std").fillna(0.0).clip(lower=1e-6).astype("float32")
    d["_q_logit_mean"] = gs0["_logit"].transform("mean").astype("float32")
    d["_pctr_c"] = (d["pctr"] - d["_q_pctr_mean"]).astype("float32")
    d["_pctr_m"] = (d["pctr"] - d["_q_pctr_med"]).astype("float32")
    d["_pctr_z"] = ((d["pctr"] - d["_q_pctr_mean"]) / d["_q_pctr_std"]).astype("float32")
    d["_pctr_rk"] = gs0["pctr"].rank(pct=True).astype("float32")
    d["_logit_c"] = (d["_logit"] - d["_q_logit_mean"]).astype("float32")

    ufp_cols = [
        "location_id", "user_known", "user_history_present",
        "user_views_7d", "user_logcat_views_7d", "user_logcat_median_view_price_7d",
    ]
    d["_ufp"] = pd.util.hash_pandas_object(d[ufp_cols].fillna(-999), index=False)
    ub_cols = ["location_id", "user_known", "user_history_present", "user_views_7d"]
    d["_ub"] = pd.util.hash_pandas_object(d[ub_cols].fillna(-999), index=False)

    out: dict[str, np.ndarray] = {}

    def put(name: str, values: np.ndarray, orig_pos: np.ndarray) -> None:
        arr = np.empty(n, dtype=np.float32)
        arr[orig_pos] = values.astype(np.float32, copy=False)
        out[name] = arr

    # =========================================================================
    # 1. Any-user item chronological trajectory (sorted by item_age_days)
    # =========================================================================
    ds = d.sort_values(["item_id", "item_age_days", "search_id"], kind="mergesort").reset_index(drop=True)
    op = ds["_orig_pos"].to_numpy()
    gi = ds.groupby("item_id", sort=False)

    item_cnt = gi["pctr"].transform("count").to_numpy(dtype=np.float32)
    item_pos = gi.cumcount().to_numpy(dtype=np.float32)
    item_p_mean = gi["pctr"].transform("mean").to_numpy(dtype=np.float32)
    item_p_std = gi["pctr"].transform("std").fillna(0.0).clip(lower=1e-6).to_numpy(dtype=np.float32)
    p = ds["pctr"].to_numpy(dtype=np.float32)
    l = ds["_logit"].to_numpy(dtype=np.float32)
    pc_arr = ds["_pctr_c"].to_numpy(dtype=np.float32)
    pm_arr = ds["_pctr_m"].to_numpy(dtype=np.float32)
    pz_arr = ds["_pctr_z"].to_numpy(dtype=np.float32)
    prk_arr = ds["_pctr_rk"].to_numpy(dtype=np.float32)
    lc_arr = ds["_logit_c"].to_numpy(dtype=np.float32)
    qm_arr = ds["_q_pctr_mean"].to_numpy(dtype=np.float32)
    qmed_arr = ds["_q_pctr_med"].to_numpy(dtype=np.float32)
    age = ds["item_age_days"].to_numpy(dtype=np.float64)

    put("item_cnt_day", item_cnt, op)
    put("item_pos_day", item_pos, op)
    put("item_pos_frac", item_pos / np.maximum(item_cnt - 1.0, 1.0), op)
    put("item_pctr_mean_day", item_p_mean, op)
    put("item_pctr_std_day", item_p_std, op)
    put("item_pctr_diff_mean", p - item_p_mean, op)
    put("item_pctr_z_day", (p - item_p_mean) / item_p_std, op)

    next_p = gi["pctr"].shift(-1).to_numpy(dtype=np.float32)
    prev_p = gi["pctr"].shift(1).to_numpy(dtype=np.float32)
    next2_p = gi["pctr"].shift(-2).to_numpy(dtype=np.float32)
    prev2_p = gi["pctr"].shift(2).to_numpy(dtype=np.float32)
    next3_p = gi["pctr"].shift(-3).to_numpy(dtype=np.float32)
    next_l = gi["_logit"].shift(-1).to_numpy(dtype=np.float32)
    prev_l = gi["_logit"].shift(1).to_numpy(dtype=np.float32)
    next_pc = gi["_pctr_c"].shift(-1).to_numpy(dtype=np.float32)
    next_pm = gi["_pctr_m"].shift(-1).to_numpy(dtype=np.float32)
    next_pz = gi["_pctr_z"].shift(-1).to_numpy(dtype=np.float32)
    next_prk = gi["_pctr_rk"].shift(-1).to_numpy(dtype=np.float32)
    next_lc = gi["_logit_c"].shift(-1).to_numpy(dtype=np.float32)
    next_qm = gi["_q_pctr_mean"].shift(-1).to_numpy(dtype=np.float32)
    next_qmed = gi["_q_pctr_med"].shift(-1).to_numpy(dtype=np.float32)
    next_a = gi["item_age_days"].shift(-1).to_numpy(dtype=np.float64)
    prev_a = gi["item_age_days"].shift(1).to_numpy(dtype=np.float64)
    next2_a = gi["item_age_days"].shift(-2).to_numpy(dtype=np.float64)
    next3_a = gi["item_age_days"].shift(-3).to_numpy(dtype=np.float64)
    next_q = gi["query"].shift(-1)
    prev_q = gi["query"].shift(1)
    next_ufp = gi["_ufp"].shift(-1)
    prev_ufp = gi["_ufp"].shift(1)
    next_ub = gi["_ub"].shift(-1)
    next_sid = gi["search_id"].shift(-1)
    prev_sid = gi["search_id"].shift(1)

    has_next = (~np.isnan(next_p)).astype(np.float32)
    has_prev = (~np.isnan(prev_p)).astype(np.float32)
    dp_next = next_p - p
    dp_prev = p - prev_p
    dp_next2 = next2_p - p
    dp_prev2 = p - prev2_p
    dp_next3 = next3_p - p
    dt_next_h = ((next_a - age) * 24.0).astype(np.float32)
    dt_prev_h = ((age - prev_a) * 24.0).astype(np.float32)
    dt_next2_h = ((next2_a - age) * 24.0).astype(np.float32)
    dt_next3_h = ((next3_a - age) * 24.0).astype(np.float32)

    put("has_next", has_next, op)
    put("has_prev", has_prev, op)
    put("has_next2", (~np.isnan(next2_p)).astype(np.float32), op)
    put("dp_next", dp_next, op)
    put("dp_prev", dp_prev, op)
    put("dp_accel", dp_next - dp_prev, op)
    put("dp_next2", dp_next2, op)
    put("dp_prev2", dp_prev2, op)
    put("dp_next3", dp_next3, op)
    put("dp_next_ratio", next_p / (p + 1e-4), op)
    put("dl_next", next_l - l, op)
    put("dl_prev", l - prev_l, op)
    put("dp_c_next", next_pc - pc_arr, op)
    put("dp_med_adj", next_pm - pm_arr, op)
    put("dp_z_adj", next_pz - pz_arr, op)
    put("dp_rank_adj", next_prk - prk_arr, op)
    put("dl_c_next", next_lc - lc_arr, op)
    put("next_q_pctr_mean_diff", next_qm - qm_arr, op)
    put("next_q_pctr_med_diff", next_qmed - qmed_arr, op)
    put("next_same_regime", (np.abs(next_qmed - qmed_arr) < 0.03).astype(np.float32), op)

    put("dt_next_h", dt_next_h, op)
    put("dt_prev_h", dt_prev_h, op)
    put("dt_next2_h", dt_next2_h, op)
    put("dp_next_rate", dp_next / (np.clip(dt_next_h, 0.0, None) + 0.05), op)
    put("dp_prev_rate", dp_prev / (np.clip(dt_prev_h, 0.0, None) + 0.05), op)
    put("dp_next_abs", np.abs(dp_next), op)
    put("dp_next_is_flat", ((has_next > 0) & (np.abs(dp_next) < 0.001)).astype(np.float32), op)
    put("dp_next_is_flat_fast", ((has_next > 0) & (np.abs(dp_next) < 0.001) & (dt_next_h < 1.0)).astype(np.float32), op)
    put("dp_next_is_tiny_neg", ((has_next > 0) & (dp_next <= 0.0) & (dp_next > -0.002)).astype(np.float32), op)

    dp_max_30m = np.full(n, np.nan, dtype=np.float32)
    dp_max_2h = np.full(n, np.nan, dtype=np.float32)
    for dp_k, dt_k in [(dp_next, dt_next_h), (dp_next2, dt_next2_h), (dp_next3, dt_next3_h)]:
        m30 = (~np.isnan(dp_k)) & (dt_k >= 0) & (dt_k <= 0.5)
        dp_max_30m = np.where(m30, np.fmax(dp_max_30m, dp_k), dp_max_30m)
        m2h = (~np.isnan(dp_k)) & (dt_k >= 0) & (dt_k <= 2.0)
        dp_max_2h = np.where(m2h, np.fmax(dp_max_2h, dp_k), dp_max_2h)
    put("dp_future_max_30m", dp_max_30m, op)
    put("dp_future_max_2h", dp_max_2h, op)

    known_s = (ds["user_history_present"] == 1).to_numpy()
    put("next_same_q", ((has_next > 0) & (ds["query"] == next_q).to_numpy()).astype(np.float32), op)
    put("prev_same_q", ((has_prev > 0) & (ds["query"] == prev_q).to_numpy()).astype(np.float32), op)
    put("next_same_ufp", ((has_next > 0) & known_s & (ds["_ufp"] == next_ufp).to_numpy()).astype(np.float32), op)
    put("prev_same_ufp", ((has_prev > 0) & known_s & (ds["_ufp"] == prev_ufp).to_numpy()).astype(np.float32), op)
    put("next_same_ub", ((has_next > 0) & known_s & (ds["_ub"] == next_ub).to_numpy()).astype(np.float32), op)

    rev_gi = ds.iloc[::-1].groupby("item_id", sort=False)["pctr"]
    put("dp_future_max", rev_gi.cummax().iloc[::-1].to_numpy(dtype=np.float32) - p, op)
    put("dp_future_min", rev_gi.cummin().iloc[::-1].to_numpy(dtype=np.float32) - p, op)
    put("dp_past_max", p - gi["pctr"].cummax().to_numpy(dtype=np.float32), op)
    put("dp_past_min", p - gi["pctr"].cummin().to_numpy(dtype=np.float32), op)

    hn = next_sid.notna().to_numpy()
    pair_cnt_next = np.zeros(n, dtype=np.float32)
    pair_med_dp_next = np.full(n, np.nan, dtype=np.float32)
    dp_pair_adj = np.full(n, np.nan, dtype=np.float32)
    dl_pair_adj = np.full(n, np.nan, dtype=np.float32)
    dp_pair_max_diff = np.full(n, np.nan, dtype=np.float32)
    if hn.any():
        tmp = pd.DataFrame({
            "search_id": ds["search_id"].to_numpy()[hn],
            "next_sid": next_sid.to_numpy()[hn],
            "dp_next": dp_next[hn],
            "dl_next": (next_l - l)[hn],
        })
        gp = tmp.groupby(["search_id", "next_sid"], sort=False)
        pc = gp["dp_next"].transform("count").to_numpy(dtype=np.float32)
        pm = gp["dp_next"].transform("median").to_numpy(dtype=np.float32)
        pmax = gp["dp_next"].transform("max").to_numpy(dtype=np.float32)
        pml = gp["dl_next"].transform("median").to_numpy(dtype=np.float32)
        pair_cnt_next[hn] = pc
        pair_med_dp_next[hn] = pm
        dp_pair_adj[hn] = tmp["dp_next"].to_numpy() - np.where(pc >= 2, pm, 0.0)
        dl_pair_adj[hn] = tmp["dl_next"].to_numpy() - np.where(pc >= 2, pml, 0.0)
        dp_pair_max_diff[hn] = tmp["dp_next"].to_numpy() - pmax
    put("pair_cnt_next", pair_cnt_next, op)
    put("pair_med_dp_next", pair_med_dp_next, op)
    put("dp_pair_adj", dp_pair_adj, op)
    put("dl_pair_adj", dl_pair_adj, op)
    put("dp_pair_max_diff", dp_pair_max_diff, op)

    hp = prev_sid.notna().to_numpy()
    pair_cnt_prev = np.zeros(n, dtype=np.float32)
    dp_prev_pair_adj = np.full(n, np.nan, dtype=np.float32)
    if hp.any():
        tmp = pd.DataFrame({
            "prev_sid": prev_sid.to_numpy()[hp],
            "search_id": ds["search_id"].to_numpy()[hp],
            "dp_prev": dp_prev[hp],
        })
        gp = tmp.groupby(["prev_sid", "search_id"], sort=False)["dp_prev"]
        pc = gp.transform("count").to_numpy(dtype=np.float32)
        pm = gp.transform("median").to_numpy(dtype=np.float32)
        pair_cnt_prev[hp] = pc
        dp_prev_pair_adj[hp] = tmp["dp_prev"].to_numpy() - np.where(pc >= 2, pm, 0.0)
    put("pair_cnt_prev", pair_cnt_prev, op)
    put("dp_prev_pair_adj", dp_prev_pair_adj, op)

    # =========================================================================
    # 1b. Same-Query Item Trajectory
    # =========================================================================
    dsq = d.sort_values(["item_id", "query", "item_age_days", "search_id"], kind="mergesort").reset_index(drop=True)
    opq = dsq["_orig_pos"].to_numpy()
    giq = dsq.groupby(["item_id", "query"], sort=False, dropna=False)
    pq_next = giq["pctr"].shift(-1).to_numpy(dtype=np.float32)
    aq_next = giq["item_age_days"].shift(-1).to_numpy(dtype=np.float64)
    put("sq_dp_next", pq_next - dsq["pctr"].to_numpy(dtype=np.float32), opq)
    put("sq_dt_next_h", ((aq_next - dsq["item_age_days"].to_numpy(dtype=np.float64)) * 24.0).astype(np.float32), opq)

    # =========================================================================
    # 2. Same-UFP, Same-UFP-Same-Query & Broad-UFP item trajectories
    # =========================================================================
    du = d.sort_values(["_ufp", "item_id", "item_age_days", "search_id"], kind="mergesort").reset_index(drop=True)
    opu = du["_orig_pos"].to_numpy()
    gui = du.groupby(["_ufp", "item_id"], sort=False)
    known = (du["user_history_present"] == 1).to_numpy()
    u_np = gui["pctr"].shift(-1).to_numpy(dtype=np.float32)
    u_pp = gui["pctr"].shift(1).to_numpy(dtype=np.float32)
    u_n2p = gui["pctr"].shift(-2).to_numpy(dtype=np.float32)
    u_nl = gui["_logit"].shift(-1).to_numpy(dtype=np.float32)
    u_npc = gui["_pctr_c"].shift(-1).to_numpy(dtype=np.float32)
    u_npm = gui["_pctr_m"].shift(-1).to_numpy(dtype=np.float32)
    u_npz = gui["_pctr_z"].shift(-1).to_numpy(dtype=np.float32)
    u_nprk = gui["_pctr_rk"].shift(-1).to_numpy(dtype=np.float32)
    u_nqm = gui["_q_pctr_mean"].shift(-1).to_numpy(dtype=np.float32)
    u_nqmed = gui["_q_pctr_med"].shift(-1).to_numpy(dtype=np.float32)
    u_na = gui["item_age_days"].shift(-1).to_numpy(dtype=np.float64)
    u_n2a = gui["item_age_days"].shift(-2).to_numpy(dtype=np.float64)
    u_pa = gui["item_age_days"].shift(1).to_numpy(dtype=np.float64)
    u_nsid = gui["search_id"].shift(-1)

    p_u = du["pctr"].to_numpy(dtype=np.float32)
    l_u = du["_logit"].to_numpy(dtype=np.float32)
    pc_u = du["_pctr_c"].to_numpy(dtype=np.float32)
    pm_u = du["_pctr_m"].to_numpy(dtype=np.float32)
    pz_u = du["_pctr_z"].to_numpy(dtype=np.float32)
    prk_u = du["_pctr_rk"].to_numpy(dtype=np.float32)
    qm_u = du["_q_pctr_mean"].to_numpy(dtype=np.float32)
    qmed_u = du["_q_pctr_med"].to_numpy(dtype=np.float32)
    a_u = du["item_age_days"].to_numpy(dtype=np.float64)

    u_has_next = (known & ~np.isnan(u_np)).astype(np.float32)
    u_dp_next = np.where(known, u_np - p_u, np.nan).astype(np.float32)
    u_dp_prev = np.where(known, p_u - u_pp, np.nan).astype(np.float32)
    u_dp_next2 = np.where(known, u_n2p - p_u, np.nan).astype(np.float32)
    u_dt_next_h = np.where(known, (u_na - a_u) * 24.0, np.nan).astype(np.float32)
    u_dt_next2_h = np.where(known, (u_n2a - a_u) * 24.0, np.nan).astype(np.float32)

    put("u_has_next", u_has_next, opu)
    put("u_has_prev", (known & ~np.isnan(u_pp)).astype(np.float32), opu)
    put("u_item_cnt", np.where(known, gui["pctr"].transform("count").to_numpy(), 1.0), opu)
    put("u_dp_next", u_dp_next, opu)
    put("u_dp_prev", u_dp_prev, opu)
    put("u_dp_accel", u_dp_next - u_dp_prev, opu)
    put("u_dp_next2", u_dp_next2, opu)
    put("u_dp_next_ratio", np.where(known, u_np / (p_u + 1e-4), np.nan), opu)
    put("u_dl_next", np.where(known, u_nl - l_u, np.nan), opu)
    put("u_dp_c_next", np.where(known, u_npc - pc_u, np.nan), opu)
    put("u_dp_med_adj", np.where(known, u_npm - pm_u, np.nan), opu)
    put("u_dp_z_adj", np.where(known, u_npz - pz_u, np.nan), opu)
    put("u_dp_rank_adj", np.where(known, u_nprk - prk_u, np.nan), opu)
    put("u_next_q_pctr_mean_diff", np.where(known, u_nqm - qm_u, np.nan), opu)
    put("u_next_q_pctr_med_diff", np.where(known, u_nqmed - qmed_u, np.nan), opu)
    put("u_dt_next_h", u_dt_next_h, opu)
    put("u_dt_prev_h", np.where(known, (a_u - u_pa) * 24.0, np.nan), opu)
    put("u_dp_next_rate", u_dp_next / (np.clip(u_dt_next_h, 0.0, None) + 0.05), opu)

    u_m30 = np.full(n, np.nan, dtype=np.float32)
    u_m2h = np.full(n, np.nan, dtype=np.float32)
    for dpk, dtk in [(u_dp_next, u_dt_next_h), (u_dp_next2, u_dt_next2_h)]:
        m30 = (~np.isnan(dpk)) & (dtk >= 0) & (dtk <= 0.5)
        u_m30 = np.where(m30, np.fmax(u_m30, dpk), u_m30)
        m2h = (~np.isnan(dpk)) & (dtk >= 0) & (dtk <= 2.0)
        u_m2h = np.where(m2h, np.fmax(u_m2h, dpk), u_m2h)
    put("u_dp_future_max_30m", u_m30, opu)
    put("u_dp_future_max_2h", u_m2h, opu)

    rev_u = du.iloc[::-1].groupby(["_ufp", "item_id"], sort=False)["pctr"]
    put("u_dp_future_max", np.where(known, rev_u.cummax().iloc[::-1].to_numpy(dtype=np.float32) - p_u, np.nan), opu)
    put("u_dp_future_min", np.where(known, rev_u.cummin().iloc[::-1].to_numpy(dtype=np.float32) - p_u, np.nan), opu)

    uhn = u_has_next > 0
    u_dp_pair_adj = np.full(n, np.nan, dtype=np.float32)
    if uhn.any():
        tmp = pd.DataFrame({
            "search_id": du["search_id"].to_numpy()[uhn],
            "u_nsid": u_nsid.to_numpy()[uhn],
            "u_dp_next": u_dp_next[uhn],
        })
        gp = tmp.groupby(["search_id", "u_nsid"], sort=False)["u_dp_next"]
        pc = gp.transform("count").to_numpy(dtype=np.float32)
        pm = gp.transform("median").to_numpy(dtype=np.float32)
        u_dp_pair_adj[uhn] = tmp["u_dp_next"].to_numpy() - np.where(pc >= 2, pm, 0.0)
    put("u_dp_pair_adj", u_dp_pair_adj, opu)

    duq = d.sort_values(["_ufp", "item_id", "query", "item_age_days", "search_id"], kind="mergesort").reset_index(drop=True)
    opuq = duq["_orig_pos"].to_numpy()
    k_uq = (duq["user_history_present"] == 1).to_numpy()
    guiq = duq.groupby(["_ufp", "item_id", "query"], sort=False, dropna=False)
    uq_np = guiq["pctr"].shift(-1).to_numpy(dtype=np.float32)
    uq_na = guiq["item_age_days"].shift(-1).to_numpy(dtype=np.float64)
    put("uq_dp_next", np.where(k_uq, uq_np - duq["pctr"].to_numpy(dtype=np.float32), np.nan), opuq)
    put("uq_dt_next_h", np.where(k_uq, (uq_na - duq["item_age_days"].to_numpy(dtype=np.float64)) * 24.0, np.nan), opuq)

    dub = d.sort_values(["_ub", "item_id", "item_age_days", "search_id"], kind="mergesort").reset_index(drop=True)
    opub = dub["_orig_pos"].to_numpy()
    k_ub = (dub["user_history_present"] == 1).to_numpy()
    gub = dub.groupby(["_ub", "item_id"], sort=False)
    ub_np = gub["pctr"].shift(-1).to_numpy(dtype=np.float32)
    ub_na = gub["item_age_days"].shift(-1).to_numpy(dtype=np.float64)
    put("ub_has_next", (k_ub & ~np.isnan(ub_np)).astype(np.float32), opub)
    put("ub_dp_next", np.where(k_ub, ub_np - dub["pctr"].to_numpy(dtype=np.float32), np.nan), opub)
    put("ub_dt_next_h", np.where(k_ub, (ub_na - dub["item_age_days"].to_numpy(dtype=np.float64)) * 24.0, np.nan), opub)

    # =========================================================================
    # 2b. Anonymous Session Connected Components (for user_history_present == 0!)
    # =========================================================================
    sid_codes_all, sid_uniques_all = pd.factorize(d["search_id"], sort=False)
    n_sids = len(sid_uniques_all)
    sid_to_int = pd.Series(np.arange(n_sids, dtype=np.int32), index=sid_uniques_all)

    anon_edge_mask = (
        (ds["user_history_present"] == 0).to_numpy()
        & hn
        & (dt_next_h >= 0.0)
        & (dt_next_h < 1.0)
        & (ds["location_id"].to_numpy() == gi["location_id"].shift(-1).to_numpy())
        & (ds["user_known"].to_numpy() == gi["user_known"].shift(-1).to_numpy())
    )
    anon_dp_next = np.full(n, np.nan, dtype=np.float32)
    anon_dt_next_h = np.full(n, np.nan, dtype=np.float32)
    if anon_edge_mask.any():
        e_df = pd.DataFrame({
            "u": ds["search_id"].to_numpy()[anon_edge_mask],
            "v": next_sid.to_numpy()[anon_edge_mask],
        })
        e_cnt = e_df.groupby(["u", "v"], sort=False).size().reset_index(name="c")
        e_cnt = e_cnt[e_cnt["c"] >= 2]
        if len(e_cnt) > 0:
            eu = e_cnt["u"].map(sid_to_int).to_numpy(dtype=np.int32)
            ev = e_cnt["v"].map(sid_to_int).to_numpy(dtype=np.int32)
            comps = _union_find_components(n_sids, eu, ev)
            comp_per_row = comps[sid_codes_all]
            da = pd.DataFrame({
                "_orig_pos": d["_orig_pos"].to_numpy(),
                "comp": comp_per_row,
                "item_id": d["item_id"].to_numpy(),
                "item_age_days": d["item_age_days"].to_numpy(),
                "pctr": d["pctr"].to_numpy(),
                "uhp": d["user_history_present"].to_numpy(),
            })
            da = da[da["uhp"] == 0].sort_values(["comp", "item_id", "item_age_days"], kind="mergesort")
            ga = da.groupby(["comp", "item_id"], sort=False)
            a_np = ga["pctr"].shift(-1).to_numpy(dtype=np.float32)
            a_na = ga["item_age_days"].shift(-1).to_numpy(dtype=np.float64)
            opa = da["_orig_pos"].to_numpy()
            anon_dp_next[opa] = a_np - da["pctr"].to_numpy(dtype=np.float32)
            anon_dt_next_h[opa] = ((a_na - da["item_age_days"].to_numpy(dtype=np.float64)) * 24.0).astype(np.float32)
    out["anon_u_dp_next"] = anon_dp_next
    out["anon_u_dt_next_h"] = anon_dt_next_h
    out["unified_u_dp_next"] = np.where(~np.isnan(out["u_dp_next"]), out["u_dp_next"], anon_dp_next).astype(np.float32)
    out["unified_u_dt_next_h"] = np.where(~np.isnan(out["u_dt_next_h"]), out["u_dt_next_h"], anon_dt_next_h).astype(np.float32)

    # =========================================================================
    # 3. Exact User Session Chronology (multi-hop 1..4) + Anon Fallback
    # =========================================================================
    s = d.groupby("search_id", sort=False).agg(
        _ufp=("_ufp", "first"),
        user_history_present=("user_history_present", "first"),
        user_logcat_hours_since_view=("user_logcat_hours_since_view", "first"),
        query=("query", "first"),
        category=("category", "first"),
        med_price=("price", "median"),
        min_price=("price", "min"),
        max_price=("price", "max"),
    ).reset_index()

    has_clock = (s["user_history_present"] == 1) & s["user_logcat_hours_since_view"].notna()
    s_c = s.loc[has_clock].sort_values(["_ufp", "user_logcat_hours_since_view", "search_id"], kind="mergesort").reset_index(drop=True)
    gu = s_c.groupby("_ufp", sort=False)
    s_c["sess_next_sid"] = gu["search_id"].shift(-1)
    s_c["sess_next2_sid"] = gu["search_id"].shift(-2)
    s_c["sess_next3_sid"] = gu["search_id"].shift(-3)
    s_c["sess_next4_sid"] = gu["search_id"].shift(-4)
    s_c["sess_prev_sid"] = gu["search_id"].shift(1)
    s_c["sess_dt_next_h"] = (gu["user_logcat_hours_since_view"].shift(-1) - s_c["user_logcat_hours_since_view"]).astype("float32")
    s_c["sess_dt_prev_h"] = (s_c["user_logcat_hours_since_view"] - gu["user_logcat_hours_since_view"].shift(1)).astype("float32")
    s_c["sess_pos"] = gu.cumcount().astype("float32")
    s_c["sess_len"] = gu["search_id"].transform("count").astype("float32")
    s_c["sess_pos_frac"] = (s_c["sess_pos"] / (s_c["sess_len"] - 1.0).clip(lower=1.0)).astype("float32")

    s_nc_ids = set(s.loc[~has_clock, "search_id"])
    anon_mask = ds["search_id"].isin(s_nc_ids).to_numpy() & hn & (dt_next_h >= 0) & (dt_next_h < 1.0)
    anon_next_map, anon_dt_next_map = {}, {}
    if anon_mask.any():
        pairs = pd.DataFrame({
            "search_id": ds["search_id"].to_numpy()[anon_mask],
            "next_sid": next_sid.to_numpy()[anon_mask],
            "dt_h": dt_next_h[anon_mask],
        })
        agg = pairs.groupby(["search_id", "next_sid"], sort=False).agg(cnt=("dt_h", "size"), dt_h=("dt_h", "median")).reset_index()
        agg = agg[agg["cnt"] >= 2].sort_values(["cnt", "dt_h"], ascending=[False, True]).drop_duplicates("search_id")
        anon_next_map = dict(zip(agg["search_id"], agg["next_sid"]))
        anon_dt_next_map = dict(zip(agg["search_id"], agg["dt_h"]))

    s_meta = s[["search_id", "query", "category", "med_price", "min_price", "max_price"]].set_index("search_id")
    sess_cols = [
        "search_id", "sess_next_sid", "sess_next2_sid", "sess_next3_sid", "sess_next4_sid",
        "sess_prev_sid", "sess_dt_next_h", "sess_dt_prev_h", "sess_pos", "sess_len", "sess_pos_frac",
    ]
    s_full = s[["search_id"]].merge(s_c[sess_cols], on="search_id", how="left")
    if anon_next_map:
        fill_mask = s_full["sess_next_sid"].isna() & s_full["search_id"].isin(anon_next_map)
        s_full.loc[fill_mask, "sess_next_sid"] = s_full.loc[fill_mask, "search_id"].map(anon_next_map)
        s_full.loc[fill_mask, "sess_dt_next_h"] = s_full.loc[fill_mask, "search_id"].map(anon_dt_next_map).astype("float32")

    s_full["sess_next_q"] = s_full["sess_next_sid"].map(s_meta["query"])
    s_full["sess_prev_q"] = s_full["sess_prev_sid"].map(s_meta["query"])
    s_full["sess_next_cat"] = s_full["sess_next_sid"].map(s_meta["category"])
    s_full["sess_next_med_price"] = s_full["sess_next_sid"].map(s_meta["med_price"]).astype("float32")
    s_full["sess_next_min_price"] = s_full["sess_next_sid"].map(s_meta["min_price"]).astype("float32")
    s_full["sess_next_max_price"] = s_full["sess_next_sid"].map(s_meta["max_price"]).astype("float32")
    s_full["sess_prev_med_price"] = s_full["sess_prev_sid"].map(s_meta["med_price"]).astype("float32")

    dm = d.merge(s_full, on="search_id", how="left")
    sid_item_pctr = dm.set_index(["search_id", "item_id"])["pctr"]
    if not sid_item_pctr.index.is_unique:
        sid_item_pctr = sid_item_pctr[~sid_item_pctr.index.duplicated(keep="first")]

    p_orig = dm["pctr"].to_numpy(dtype=np.float32)
    next_sess_p = sid_item_pctr.reindex(pd.MultiIndex.from_arrays([dm["sess_next_sid"], dm["item_id"]])).to_numpy(dtype=np.float32)
    next2_sess_p = sid_item_pctr.reindex(pd.MultiIndex.from_arrays([dm["sess_next2_sid"], dm["item_id"]])).to_numpy(dtype=np.float32)
    next3_sess_p = sid_item_pctr.reindex(pd.MultiIndex.from_arrays([dm["sess_next3_sid"], dm["item_id"]])).to_numpy(dtype=np.float32)
    next4_sess_p = sid_item_pctr.reindex(pd.MultiIndex.from_arrays([dm["sess_next4_sid"], dm["item_id"]])).to_numpy(dtype=np.float32)
    prev_sess_p = sid_item_pctr.reindex(pd.MultiIndex.from_arrays([dm["sess_prev_sid"], dm["item_id"]])).to_numpy(dtype=np.float32)

    has_sn = dm["sess_next_sid"].notna().to_numpy().astype(np.float32)
    has_sp = dm["sess_prev_sid"].notna().to_numpy().astype(np.float32)
    in_sn = (~np.isnan(next_sess_p)).astype(np.float32)
    in_sn2 = (~np.isnan(next2_sess_p)).astype(np.float32)
    in_sn3 = (~np.isnan(next3_sess_p)).astype(np.float32)
    in_sn4 = (~np.isnan(next4_sess_p)).astype(np.float32)
    in_sp = (~np.isnan(prev_sess_p)).astype(np.float32)
    sn_dp = next_sess_p - p_orig
    sn2_dp = next2_sess_p - p_orig
    sn3_dp = next3_sess_p - p_orig
    sn4_dp = next4_sess_p - p_orig
    sp_dp = p_orig - prev_sess_p

    out["sess_dt_next_h"] = dm["sess_dt_next_h"].to_numpy(dtype=np.float32)
    out["sess_dt_prev_h"] = dm["sess_dt_prev_h"].to_numpy(dtype=np.float32)
    out["sess_pos"] = dm["sess_pos"].to_numpy(dtype=np.float32)
    out["sess_len"] = dm["sess_len"].to_numpy(dtype=np.float32)
    out["sess_pos_frac"] = dm["sess_pos_frac"].to_numpy(dtype=np.float32)
    out["has_sess_next"] = has_sn
    out["has_sess_prev"] = has_sp
    out["in_sess_next"] = in_sn
    out["in_sess_next4_cnt"] = (in_sn + in_sn2 + in_sn3 + in_sn4).astype(np.float32)
    out["in_sess_prev"] = in_sp
    out["sess_next_dp"] = sn_dp
    out["sess_next2_dp"] = sn2_dp
    out["sess_next3_dp"] = sn3_dp
    out["sess_next4_dp"] = sn4_dp
    out["sess_prev_dp"] = sp_dp
    # Max dp across next 1..4 session searches!
    sn_max4 = np.fmax(np.fmax(sn_dp, sn2_dp), np.fmax(sn3_dp, sn4_dp)).astype(np.float32)
    out["sess_next_max4_dp"] = sn_max4

    sn_s = pd.Series(sn_dp)
    sn_med = sn_s.groupby(dm["search_id"], sort=False).transform("median").to_numpy(dtype=np.float32)
    sn_cnt = pd.Series(in_sn).groupby(dm["search_id"], sort=False).transform("sum").to_numpy(dtype=np.float32)
    out["sess_overlap_ratio_next"] = pd.Series(in_sn).groupby(dm["search_id"], sort=False).transform("mean").to_numpy(dtype=np.float32)
    out["sess_overlap_ratio_prev"] = pd.Series(in_sp).groupby(dm["search_id"], sort=False).transform("mean").to_numpy(dtype=np.float32)
    out["sess_next_dp_adj"] = (sn_dp - np.where(sn_cnt >= 2, sn_med, 0.0)).astype(np.float32)
    out["sess_next_dp_flat"] = ((in_sn > 0) & (np.abs(sn_dp) < 0.001)).astype(np.float32)
    same_qn = (has_sn > 0) & (dm["query"] == dm["sess_next_q"]).to_numpy()
    out["sess_disappeared_same_q"] = (same_qn & (in_sn == 0)).astype(np.float32)
    out["sess_next_same_q"] = same_qn.astype(np.float32)
    out["sess_prev_same_q"] = ((has_sp > 0) & (dm["query"] == dm["sess_prev_q"]).to_numpy()).astype(np.float32)
    out["sess_next_same_cat"] = ((has_sn > 0) & (dm["category"] == dm["sess_next_cat"]).to_numpy()).astype(np.float32)

    cur_ov = _token_overlap(dm["query"], dm["title"])
    next_ov = _token_overlap(dm["sess_next_q"], dm["title"])
    prev_ov = _token_overlap(dm["sess_prev_q"], dm["title"])
    out["title_next_q_ov"] = np.where(has_sn > 0, next_ov, np.nan).astype(np.float32)
    out["title_prev_q_ov"] = np.where(has_sp > 0, prev_ov, np.nan).astype(np.float32)
    out["title_next_q_ov_gain"] = np.where(has_sn > 0, next_ov - cur_ov, np.nan).astype(np.float32)

    out["price_in_next_sess_rng"] = np.where(
        has_sn > 0,
        ((dm["price"] >= dm["sess_next_min_price"]) & (dm["price"] <= dm["sess_next_max_price"])).to_numpy(dtype=np.float32),
        np.nan,
    ).astype(np.float32)
    lp_vs_nm = dm["_log_price"].to_numpy(dtype=np.float32) - np.log1p(np.clip(dm["sess_next_med_price"].to_numpy(dtype=np.float32), 0.0, None))
    out["log_price_vs_next_sess_med"] = lp_vs_nm.astype(np.float32)
    out["log_price_vs_next_sess_med_abs"] = np.abs(lp_vs_nm).astype(np.float32)
    out["log_price_vs_prev_sess_med"] = (
        dm["_log_price"].to_numpy(dtype=np.float32) - np.log1p(np.clip(dm["sess_prev_med_price"].to_numpy(dtype=np.float32), 0.0, None))
    ).astype(np.float32)

    dp_pos = np.clip(np.nan_to_num(out["dp_next"], nan=0.0), 0.0, 0.2)
    u_dp_pos = np.clip(np.nan_to_num(out["unified_u_dp_next"], nan=0.0), 0.0, 0.2)
    w_jump = np.where(np.maximum(dp_pos, 2.0 * u_dp_pos) > 0.008, np.maximum(dp_pos, 2.0 * u_dp_pos), 0.0).astype(np.float64)
    lp = dm["_log_price"].to_numpy(dtype=np.float64)
    w_sum = np.bincount(sid_codes_all, weights=w_jump, minlength=n_sids)
    wp_sum = np.bincount(sid_codes_all, weights=w_jump * lp, minlength=n_sids)
    peer_w = w_sum[sid_codes_all] - w_jump
    peer_lp = np.where(peer_w > 1e-6, (wp_sum[sid_codes_all] - w_jump * lp) / np.maximum(peer_w, 1e-6), np.nan)
    out["log_price_dist_to_jumped_peers"] = np.abs(lp - peer_lp).astype(np.float32)

    if include_e5:
        _add_e5_session_and_spillover(dm, out)

    # =========================================================================
    # 4. Within-search relative rankings, top-2 margins & slate context
    # =========================================================================
    rank_targets = [
        "dp_next", "dp_pair_adj", "dp_med_adj", "u_dp_next", "u_dp_pair_adj",
        "u_dp_med_adj", "unified_u_dp_next", "sess_next_dp", "sess_next_dp_adj",
        "sess_next_max4_dp", "dp_future_max", "dp_future_max_30m",
        "u_dp_future_max_30m", "dl_next", "item_pctr_diff_mean", "sq_dp_next", "uq_dp_next",
    ]
    if include_e5 and "title_next_q_e5_cos" in out:
        rank_targets.extend(["title_next_q_e5_cos", "title_next_centroid_e5_cos", "cos_to_jumped_peers"])

    sids = dm["search_id"]
    for col in rank_targets:
        f_arr = np.nan_to_num(out[col], nan=0.0)
        f_ser = pd.Series(f_arr)
        g_col = f_ser.groupby(sids, sort=False)
        out[f"{col}_q_rank"] = g_col.rank(pct=True).to_numpy(dtype=np.float32)
        out[f"{col}_q_z"] = _fast_z_arr(f_arr, sid_codes_all, n_sids)
        out[f"{col}_q_gap_max"] = (f_arr - g_col.transform("max").to_numpy(dtype=np.float32)).astype(np.float32)

    for col in ["dp_next", "u_dp_next", "u_dp_med_adj", "unified_u_dp_next", "sess_next_max4_dp"]:
        out[f"{col}_gap_2nd"] = _gap_to_second_max(out[col], sid_codes_all, n_sids)

    out["q_has_next_frac"] = pd.Series(out["has_next"]).groupby(sids, sort=False).transform("mean").to_numpy(dtype=np.float32)
    out["q_u_has_next_frac"] = pd.Series(out["u_has_next"]).groupby(sids, sort=False).transform("mean").to_numpy(dtype=np.float32)
    out["q_dp_next_max"] = pd.Series(out["dp_next"]).groupby(sids, sort=False).transform("max").to_numpy(dtype=np.float32)
    out["q_u_dp_next_max"] = pd.Series(out["unified_u_dp_next"]).groupby(sids, sort=False).transform("max").to_numpy(dtype=np.float32)
    out["q_sess_dp_max"] = pd.Series(out["sess_next_max4_dp"]).groupby(sids, sort=False).transform("max").to_numpy(dtype=np.float32)
    out["q_flat_fast_frac"] = pd.Series(out["dp_next_is_flat_fast"]).groupby(sids, sort=False).transform("mean").to_numpy(dtype=np.float32)

    # Exact-zero negative signals (0.17% click rate — 11.5x below baseline!)
    hn_arr = out["has_next"]
    uhn_arr = out["u_has_next"]
    hp_arr = out["has_prev"]
    uhp_arr = out["u_has_prev"]
    dp_arr = out["dp_next"]
    udp_arr = out["u_dp_next"]
    dpp_arr = out["dp_prev"]
    udpp_arr = out["u_dp_prev"]
    dt_arr = out["dt_next_h"]
    udt_arr = out["u_dt_next_h"]

    out["dp_next_exact_zero"] = ((hn_arr > 0) & (np.abs(dp_arr) < 1e-6)).astype(np.float32)
    out["u_dp_next_exact_zero"] = ((uhn_arr > 0) & (np.abs(udp_arr) < 1e-6)).astype(np.float32)
    out["dp_prev_exact_zero"] = ((hp_arr > 0) & (np.abs(dpp_arr) < 1e-6)).astype(np.float32)
    out["u_dp_prev_exact_zero"] = ((uhp_arr > 0) & (np.abs(udpp_arr) < 1e-6)).astype(np.float32)
    out["dp_next_sub5e4_fast"] = ((hn_arr > 0) & (np.abs(dp_arr) < 5e-4) & (dt_arr < 1.0)).astype(np.float32)
    out["u_dp_next_sub5e4_fast"] = ((uhn_arr > 0) & (np.abs(udp_arr) < 5e-4) & (udt_arr < 1.0)).astype(np.float32)
    out["dp_next_dt_tiny"] = ((hn_arr > 0) & (dt_arr < 0.002)).astype(np.float32)
    out["u_dp_next_dt_tiny"] = ((uhn_arr > 0) & (udt_arr < 0.002)).astype(np.float32)
    out["q_exact_zero_frac"] = pd.Series(out["dp_next_exact_zero"]).groupby(sids, sort=False).transform("mean").to_numpy(dtype=np.float32)
    out["q_u_exact_zero_frac"] = pd.Series(out["u_dp_next_exact_zero"]).groupby(sids, sort=False).transform("mean").to_numpy(dtype=np.float32)

    # Item-level within-day hotness (helps even when has_next == 0!)
    items_s = dm["item_id"]
    out["item_day_max_dp"] = pd.Series(dp_arr).groupby(items_s, sort=False).transform("max").to_numpy(dtype=np.float32)
    out["item_day_u_max_dp"] = pd.Series(udp_arr).groupby(items_s, sort=False).transform("max").to_numpy(dtype=np.float32)
    item_jcnt = pd.Series((dp_arr > 0.015).astype(np.float32)).groupby(items_s, sort=False).transform("sum").to_numpy(dtype=np.float32)
    item_ujcnt = pd.Series((udp_arr > 0.015).astype(np.float32)).groupby(items_s, sort=False).transform("sum").to_numpy(dtype=np.float32)
    item_ezcnt = pd.Series(out["dp_next_exact_zero"]).groupby(items_s, sort=False).transform("sum").to_numpy(dtype=np.float32)
    out["item_day_jump_cnt"] = item_jcnt
    out["item_day_u_jump_cnt"] = item_ujcnt
    out["item_day_jump_rate"] = (item_jcnt / np.maximum(out["item_cnt_day"] - 1.0, 1.0)).astype(np.float32)
    out["item_day_exact_zero_rate"] = (item_ezcnt / np.maximum(out["item_cnt_day"] - 1.0, 1.0)).astype(np.float32)
    out["item_day_max_dp_q_z"] = _fast_z_arr(out["item_day_max_dp"], sid_codes_all, n_sids)

    result = pd.DataFrame(out, index=orig_index)
    result = result.replace([np.inf, -np.inf], np.nan).astype("float32")
    return result


def build_cross_day_history_features(past_df: pd.DataFrame, target_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly leak-free historical item/query stats computed from `past_df` (`day < target_day`)."""
    out = pd.DataFrame(index=target_df.index)
    if len(past_df) == 0:
        for col in [
            "hist_item_imp", "hist_item_clk_rate", "hist_item_gain_mean",
            "hist_item_pctr_diff", "hist_item_price_ratio", "hist_item_price_dropped",
            "hist_query_imp", "hist_query_gain_mean",
        ]:
            out[col] = np.float32(np.nan)
        return out

    p_clk = (past_df["target"] > 0).astype("float32")
    p_gain = past_df["target"].astype("float32")
    prior_clk = float(p_clk.mean())
    prior_gain = float(p_gain.mean())

    # Item historical aggregates
    p_sorted = past_df.sort_values(["item_id", "day", "item_age_days"], kind="mergesort")
    gi = p_sorted.groupby("item_id", sort=False)
    item_agg = pd.DataFrame({
        "imp": gi["pctr"].size().astype("float32"),
        "clk_sum": p_clk.reindex(p_sorted.index).groupby(p_sorted["item_id"], sort=False).sum().astype("float32"),
        "gain_sum": p_gain.reindex(p_sorted.index).groupby(p_sorted["item_id"], sort=False).sum().astype("float32"),
        "last_pctr": gi["pctr"].last().astype("float32"),
        "last_price": gi["price"].last().astype("float32"),
    })
    item_agg["clk_rate"] = (item_agg["clk_sum"] + 5.0 * prior_clk) / (item_agg["imp"] + 5.0)
    item_agg["gain_mean"] = (item_agg["gain_sum"] + 5.0 * prior_gain) / (item_agg["imp"] + 5.0)

    mi = target_df[["item_id", "pctr", "price"]].merge(item_agg, on="item_id", how="left")
    out["hist_item_imp"] = mi["imp"].fillna(0.0).to_numpy(dtype=np.float32)
    out["hist_item_clk_rate"] = mi["clk_rate"].to_numpy(dtype=np.float32)
    out["hist_item_gain_mean"] = mi["gain_mean"].to_numpy(dtype=np.float32)
    out["hist_item_pctr_diff"] = (mi["pctr"] - mi["last_pctr"]).to_numpy(dtype=np.float32)
    out["hist_item_price_ratio"] = (
        np.log1p(mi["price"].clip(lower=0)) - np.log1p(mi["last_price"].clip(lower=0))
    ).to_numpy(dtype=np.float32)
    out["hist_item_price_dropped"] = (
        mi["last_price"].notna() & (mi["price"] < mi["last_price"] * 0.99)
    ).to_numpy(dtype=np.float32)

    # Query historical aggregates
    gq = past_df.groupby("query", sort=False)
    q_imp = gq["pctr"].size().astype("float32")
    q_gain = p_gain.groupby(past_df["query"], sort=False).sum().astype("float32")
    q_agg = pd.DataFrame({
        "q_imp": q_imp,
        "q_gain_mean": (q_gain + 20.0 * prior_gain) / (q_imp + 20.0),
    })
    mq = target_df[["query"]].merge(q_agg, on="query", how="left")
    out["hist_query_imp"] = mq["q_imp"].fillna(0.0).to_numpy(dtype=np.float32)
    out["hist_query_gain_mean"] = mq["q_gain_mean"].to_numpy(dtype=np.float32)
    return out


def build_all_days_trajectory_features(frame: pd.DataFrame, include_e5: bool = True) -> pd.DataFrame:
    """Apply `build_day_session_trajectory_features` independently to each day."""
    parts = []
    for _, day_df in frame.groupby("day", sort=True):
        parts.append(build_day_session_trajectory_features(day_df, include_e5=include_e5))
    out = pd.concat(parts, axis=0)
    return out.reindex(frame.index)
