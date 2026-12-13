"""Ranking and candidate features used by the AvitoWinter iteration."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from .session_trajectory_features import build_day_session_trajectory_features

DATA_COLS = [
    "search_id", "item_id", "day", "pctr", "price", "item_age_days",
    "category", "location_id", "query", "title", "user_known",
    "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]

DECAY_BY_SHIFT = {0: 1.0, 1: 0.88, 2: 0.72, 3: 0.48, 4: 0.39}

def build_base_features(frame: pd.DataFrame) -> pd.DataFrame:
    """BaseV3 query-relative, tabular and lexical features (40 columns)."""
    out = pd.DataFrame(index=frame.index)
    sids = frame["search_id"]
    sid_codes, uniques = pd.factorize(sids, sort=False)
    n_groups = len(uniques)

    def fast_z(values: np.ndarray) -> np.ndarray:
        v = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        counts = np.bincount(sid_codes, minlength=n_groups).astype(np.float64)
        sums = np.bincount(sid_codes, weights=v, minlength=n_groups)
        sums2 = np.bincount(sid_codes, weights=v * v, minlength=n_groups)
        means = sums / np.maximum(counts, 1.0)
        stds = np.maximum(np.sqrt(np.maximum(sums2 / np.maximum(counts, 1.0) - means * means, 0.0)), 1e-6)
        return ((v - means[sid_codes]) / stds[sid_codes]).astype(np.float32)

    p = frame["pctr"].to_numpy(dtype=np.float64)
    pclip = np.clip(p, 1e-5, 1.0 - 1e-5)
    logit = np.log(pclip / (1.0 - pclip))
    lp = np.log1p(np.clip(frame["price"].to_numpy(dtype=np.float64), 0.0, None))
    la = np.log1p(np.clip(frame["item_age_days"].fillna(0).to_numpy(dtype=np.float64), 0.0, None))

    out["pctr"] = p.astype(np.float32)
    out["pctr_logit"] = logit.astype(np.float32)
    out["log_price"] = lp.astype(np.float32)
    out["log_age"] = la.astype(np.float32)
    out["category"] = frame["category"].astype(np.float32)
    out["location_id"] = frame["location_id"].astype(np.float32)
    out["user_logcat_view_share_7d"] = frame["user_logcat_view_share_7d"].fillna(0).astype(np.float32)
    out["price_vs_user_logcat_median_7d"] = frame["price_vs_user_logcat_median_7d"].astype(np.float32)
    out["user_item_views_7d"] = frame["user_item_views_7d"].astype(np.float32)
    uih = frame["user_item_hours_since_view"].fillna(1e6).to_numpy(dtype=np.float32)
    out["uiv_recency"] = (1.0 / (1.0 + uih)).astype(np.float32)
    out["log_u_views_7d"] = np.log1p(np.clip(frame["user_views_7d"].fillna(0).to_numpy(dtype=np.float32), 0, None))
    out["log_lc_views_7d"] = np.log1p(np.clip(frame["user_logcat_views_7d"].fillna(0).to_numpy(dtype=np.float32), 0, None))
    out["log_lc_hrs"] = np.log1p(np.clip(frame["user_logcat_hours_since_view"].fillna(-1).to_numpy(dtype=np.float32), -0.99, None))

    gs = frame.groupby("search_id", sort=False)
    p_s = pd.Series(p, index=frame.index)
    lp_s = pd.Series(lp, index=frame.index)
    la_s = pd.Series(la, index=frame.index)
    out["q_size"] = gs["pctr"].transform("size").astype(np.float32)
    out["pctr_qz"] = fast_z(p)
    out["logit_qz"] = fast_z(logit)
    out["pctr_qrank"] = gs["pctr"].rank(pct=True).astype(np.float32)
    pmax = gs["pctr"].transform("max").to_numpy(dtype=np.float64)
    pmed = gs["pctr"].transform("median").to_numpy(dtype=np.float64)
    out["pctr_qmax_diff"] = (p - pmax).astype(np.float32)
    out["pctr_qmed_diff"] = (p - pmed).astype(np.float32)
    out["pctr_qratio_max"] = (p / np.maximum(pmax, 1e-5)).astype(np.float32)
    out["pctr_q_med"] = gs["pctr"].transform("median").astype(np.float32)
    out["pctr_q_max"] = gs["pctr"].transform("max").astype(np.float32)
    out["pctr_q_std"] = gs["pctr"].transform("std").fillna(0.0).astype(np.float32)
    out["lp_qz"] = fast_z(lp)
    out["lp_qrank"] = lp_s.groupby(sids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    out["lp_qmed_diff"] = (lp - lp_s.groupby(sids, sort=False).transform("median").to_numpy(dtype=np.float64)).astype(np.float32)
    out["la_qz"] = fast_z(la)
    out["la_qrank"] = la_s.groupby(sids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)
    out["pvm_qz"] = fast_z(frame["price_vs_user_logcat_median_7d"].to_numpy(dtype=np.float64))

    q_str = frame["query"].fillna("").astype(str).str.lower()
    t_str = frame["title"].fillna("").astype(str).str.lower()
    out["q_len"] = q_str.str.len().astype(np.float32)
    out["t_len"] = t_str.str.len().astype(np.float32)
    out["t_len_qz"] = fast_z(out["t_len"].to_numpy())
    out["has_hidden"] = t_str.str.contains(r"\[скрыто\]", regex=True).astype(np.float32)
    ov_q = np.zeros(len(frame), dtype=np.float32)
    ov_j = np.zeros(len(frame), dtype=np.float32)
    for i, (qtext, ttext) in enumerate(zip(q_str.to_numpy(), t_str.to_numpy())):
        qtokens = set(qtext.split())
        ttokens = set(ttext.split())
        if qtokens and ttokens:
            overlap = len(qtokens & ttokens)
            ov_q[i] = overlap / len(qtokens)
            ov_j[i] = overlap / len(qtokens | ttokens)
    out["tok_cov_q"] = ov_q
    out["tok_jaccard"] = ov_j
    out["tok_cov_qz"] = fast_z(ov_q)
    out["tok_jac_qz"] = fast_z(ov_j)
    out["pctr_x_cov"] = (p * ov_q).astype(np.float32)
    out["pctr_x_uiv"] = (p * out["uiv_recency"].to_numpy()).astype(np.float32)
    out["pctr_x_lcshare"] = (p * frame["user_logcat_view_share_7d"].fillna(0).to_numpy(dtype=np.float32)).astype(np.float32)
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)

def qz(values: np.ndarray, sids: pd.Series | np.ndarray) -> np.ndarray:
    s = pd.Series(np.asarray(values, dtype=np.float64))
    groups = pd.Series(np.asarray(sids))
    g = s.groupby(groups, sort=False)
    return ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan).fillna(1.0)).fillna(0.0).to_numpy(dtype=np.float32)

def q_has_next(tf: pd.DataFrame, sids: pd.Series) -> np.ndarray:
    row_has_next = pd.Series(tf["has_next"].to_numpy() > 0)
    return row_has_next.groupby(sids.to_numpy(), sort=False).transform("any").to_numpy(dtype=bool)

def build_tf_33(day_raw: pd.DataFrame, seed: int) -> pd.DataFrame:
    uniq = day_raw["search_id"].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    shard_by_sid = np.empty(len(uniq), dtype=np.int8)
    shard_by_sid[perm] = np.arange(len(uniq), dtype=np.int64) % 3
    shard_map = dict(zip(uniq, shard_by_sid))
    row_shard = day_raw["search_id"].map(shard_map).to_numpy()
    parts = []
    for shard in range(3):
        part = day_raw.loc[row_shard == shard]
        parts.append(build_day_session_trajectory_features(part, include_e5=False))
    return pd.concat(parts, axis=0).reindex(day_raw.index)

def de_shift_test_day(frame: pd.DataFrame) -> pd.DataFrame:
    """Undo the measured day-wise frozen-history shift from test (days 8..12)."""
    out = frame.copy()
    shifts = (out["day"].to_numpy(dtype=np.int16) - 8).clip(0, 4)
    for col in ["user_item_hours_since_view", "user_logcat_hours_since_view"]:
        v = out[col].to_numpy(dtype=np.float32, copy=True)
        valid = np.isfinite(v) & (v >= 0.0) & (v < 500.0)
        v[valid] = np.maximum(0.0, v[valid] - 24.0 * shifts[valid])
        out[col] = v
    decay = np.asarray([DECAY_BY_SHIFT[int(s)] for s in shifts], dtype=np.float32)
    for col in ["user_views_7d", "user_logcat_views_7d"]:
        v = out[col].to_numpy(dtype=np.float32, copy=True)
        valid = np.isfinite(v)
        v[valid] = v[valid] / decay[valid]
        out[col] = v
    return out

def active_mask(raw: pd.DataFrame) -> np.ndarray:
    return raw.groupby("search_id", sort=False)["target"].transform("max").to_numpy() > 0

def trajectory_models(xtr: np.ndarray, y_raw: np.ndarray, seed: int = 42):
    y_bin = (y_raw > 0).astype(np.int32)
    y_mc = np.where(y_raw == 3, 2, y_bin).astype(np.int32)
    cb = CatBoostClassifier(
        loss_function="MultiClass", iterations=550, learning_rate=0.06, depth=6,
        border_count=64, l2_leaf_reg=18.0, rsm=0.35, random_seed=seed,
        thread_count=6, verbose=False,
    )
    cb.fit(Pool(xtr, y_mc))
    lgbm = lgb.train(
        {"objective": "binary", "learning_rate": 0.04, "num_leaves": 31,
         "min_child_samples": 120, "colsample_bytree": 0.35, "subsample": 0.8,
         "subsample_freq": 1, "reg_lambda": 15.0, "n_jobs": 6,
         "verbose": -1, "seed": seed},
        lgb.Dataset(xtr, label=y_bin), num_boost_round=500,
    )
    return cb, lgbm

def predict_trajectory(models, x: np.ndarray, sids: pd.Series) -> np.ndarray:
    cb, lgbm = models
    pm = cb.predict_proba(x)
    scb = qz(pm[:, 1] + 3.0 * pm[:, 2], sids)
    slg = qz(lgbm.predict(x, raw_score=True), sids)
    return qz(0.65 * scb + 0.35 * slg, sids)
