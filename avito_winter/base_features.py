"""BaseFull feature builder: BaseV3, static E5, ColBERT, neighbors and history."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .colbert_features import compute_colbert_and_lexical_cross
from .ranking_core import build_base_features, qz
from .semantic_features import semantic_features
from .session_trajectory_features import _fast_z_arr, build_cross_day_history_features


def _neighbor_features(frame: pd.DataFrame) -> pd.DataFrame:
    n = len(frame)
    tmp = pd.DataFrame({
        "sid": frame["search_id"].to_numpy(),
        "p": frame["pctr"].to_numpy(dtype=np.float32),
        "lp": np.log1p(frame["price"].clip(lower=0).to_numpy(dtype=np.float32)),
        "op": np.arange(n, dtype=np.int64),
    }).sort_values(["sid", "p"], ascending=[True, False], kind="mergesort").reset_index(drop=True)
    g = tmp.groupby("sid", sort=False)
    original_pos = tmp["op"].to_numpy()
    p = tmp["p"].to_numpy(dtype=np.float32)
    lp = tmp["lp"].to_numpy(dtype=np.float32)
    result: dict[str, np.ndarray] = {}
    values = [
        ("rn_p_diff_prev", p - g["p"].shift(1).to_numpy(dtype=np.float32)),
        ("rn_p_diff_next", p - g["p"].shift(-1).to_numpy(dtype=np.float32)),
        ("rn_p_ratio_top1", p / np.maximum(g["p"].transform("first").to_numpy(dtype=np.float32), 1e-4)),
        ("rn_lp_diff_top1", lp - g["lp"].transform("first").to_numpy(dtype=np.float32)),
    ]
    for name, val in values:
        restored = np.empty(n, dtype=np.float32)
        restored[original_pos] = val
        result[name] = restored
    return pd.DataFrame(result, index=frame.index)


def _history_features(past: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=target.index)
    if len(past):
        h = build_cross_day_history_features(past, target)
        for col in h.columns:
            out[col] = h[col].to_numpy(dtype=np.float32)
        sid_codes, sid_uniques = pd.factorize(target["search_id"], sort=False)
        n_sids = len(sid_uniques)
        for col in ["hist_item_clk_rate", "hist_item_gain_mean", "hist_item_pctr_diff"]:
            out[f"{col}_q_z"] = _fast_z_arr(out[col].to_numpy(), sid_codes, n_sids)

        p_clk = (past["target"] > 0).astype("float32")
        p_c3 = (past["target"] == 3).astype("float32")
        prior_clk = float(p_clk.mean())
        prior_c3 = float(p_c3.mean())
        prior_pctr = float(past["pctr"].mean())
        for col, smooth in [("category", 50.0), ("location_id", 100.0)]:
            group = past.groupby(col, sort=False)
            count = group["pctr"].size().astype("float32")
            click_sum = p_clk.groupby(past[col], sort=False).sum().astype("float32")
            contact_sum = p_c3.groupby(past[col], sort=False).sum().astype("float32")
            pctr_sum = group["pctr"].sum().astype("float32")
            stats = pd.DataFrame({
                f"hist_{col}_clk": (click_sum + smooth * prior_clk) / (count + smooth),
                f"hist_{col}_c3": (contact_sum + smooth * prior_c3) / (count + smooth),
                f"hist_{col}_calib": (click_sum + smooth * prior_clk) / (pctr_sum + smooth * prior_pctr),
            })
            merged = target[[col]].merge(stats, on=col, how="left")
            for name in stats.columns:
                out[name] = merged[name].to_numpy(dtype=np.float32)
    else:
        for col in [
            "hist_item_imp", "hist_item_clk_rate", "hist_item_gain_mean", "hist_item_pctr_diff",
            "hist_item_price_ratio", "hist_item_price_dropped", "hist_query_imp", "hist_query_gain_mean",
            "hist_item_clk_rate_q_z", "hist_item_gain_mean_q_z", "hist_item_pctr_diff_q_z",
            "hist_category_clk", "hist_category_c3", "hist_category_calib",
            "hist_location_id_clk", "hist_location_id_c3", "hist_location_id_calib",
        ]:
            out[col] = np.nan
    return out


def build_basefull_features(frame: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:
    """Build aligned, target-safe features for one complete day or test block."""
    base = build_base_features(frame)
    semantic = semantic_features(frame)
    colbert = compute_colbert_and_lexical_cross(frame)
    neighbors = _neighbor_features(frame)
    history = _history_features(past, frame)
    parts = [base, semantic, colbert, neighbors, history]
    out = pd.concat(parts, axis=1)
    out = out.loc[:, ~out.columns.duplicated()]
    return out.replace([np.inf, -np.inf], np.nan).astype(np.float32)
