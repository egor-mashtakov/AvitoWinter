"""Train the BaseFull + density-aware T100/T33 ranking pipeline.

The model uses a five-day tabular/semantic base, target-safe cross-day history,
within-day item trajectories, a frozen-history de-shift, and a holdout-selected
gate. It creates both a CSV and the official BOOTCAMP-TOP10-1 payload.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from avito_winter.ranking_core import (
    DATA_COLS,
    DECAY_BY_SHIFT,
    active_mask,
    build_tf_33,
    de_shift_test_day,
    predict_trajectory,
    q_has_next,
    qz,
    trajectory_models,
)
from avito_winter.colbert_features import align_day_hours_with_past
from avito_winter.base_features import build_basefull_features
from avito_winter.session_trajectory_features import build_day_session_trajectory_features
from avito_winter.submission import pack_submission, write_submission
from avito_winter.validation import evaluate_frame


ROOT = Path(__file__).resolve().parent
FINAL_MODEL_DIR = ROOT / "reports" / "models" / "avito_winter"
RUN_DIR = ROOT / "reports" / "predictions"
N_THREADS = 6


def build_day_features(train: pd.DataFrame):
    by_day: dict[int, np.ndarray] = {}
    meta: dict[int, dict[str, np.ndarray]] = {}
    raw_days: dict[int, pd.DataFrame] = {}
    feature_names: list[str] | None = None
    for day in sorted(train["day"].unique()):
        d = int(day)
        cur = train.loc[train["day"] == d].reset_index(drop=True)
        past = train.loc[train["day"] < d, [
            "item_id", "day", "target", "pctr", "price", "item_age_days",
            "query", "category", "location_id",
        ]]
        t0 = time.time()
        features = build_basefull_features(cur, past)
        if feature_names is None:
            feature_names = list(features.columns)
        elif list(features.columns) != feature_names:
            raise ValueError(f"BaseFull feature columns changed on day {d}")
        by_day[d] = matrix(features)
        meta[d] = {
            "active": active_mask(cur),
            "target": cur["target"].to_numpy(dtype=np.int32),
            "day": cur["day"].to_numpy(dtype=np.int16),
        }
        if d in (3, 4):
            raw_days[d] = cur
        print(f"  BaseFull day {d}: {features.shape}, {time.time()-t0:.1f}s", flush=True)
        del cur, past, features
        gc.collect()
    assert feature_names is not None
    history_past = train[[
        "item_id", "day", "target", "pctr", "price", "item_age_days",
        "query", "category", "location_id",
    ]].copy()
    return by_day, meta, raw_days, history_past, feature_names


def matrix(features: pd.DataFrame) -> np.ndarray:
    if isinstance(features, np.ndarray):
        return np.ascontiguousarray(features, dtype=np.float32)
    return np.ascontiguousarray(features.to_numpy(dtype=np.float32, copy=False))


def fit_basefull(x: np.ndarray, y_raw: np.ndarray, weights: np.ndarray, seed: int = 42):
    y_bin = (y_raw > 0).astype(np.int32)
    y_mc = np.where(y_raw == 3, 2, y_bin).astype(np.int32)
    y_c3 = (y_raw == 3).astype(np.int32)
    cb_weights = weights * np.where(y_raw == 3, 2.5, 1.0).astype(np.float32)

    cb = CatBoostClassifier(
        loss_function="MultiClass", iterations=750, learning_rate=0.055, depth=6,
        border_count=96, l2_leaf_reg=18.0, rsm=0.65, random_seed=seed,
        thread_count=N_THREADS, verbose=False,
    )
    cb.fit(Pool(x, y_mc, weight=cb_weights))

    click = lgb.train(
        {"objective": "binary", "learning_rate": 0.04, "num_leaves": 63,
         "max_bin": 255, "min_child_samples": 120, "subsample": 0.8,
         "subsample_freq": 1, "colsample_bytree": 0.7, "reg_alpha": 4.0,
         "reg_lambda": 20.0, "n_jobs": N_THREADS, "seed": seed, "verbose": -1},
        lgb.Dataset(x, label=y_bin, weight=weights), num_boost_round=700,
    )
    contact = lgb.train(
        {"objective": "binary", "learning_rate": 0.03, "num_leaves": 31,
         "min_child_samples": 150, "subsample": 0.8, "subsample_freq": 1,
         "colsample_bytree": 0.6, "reg_alpha": 5.0, "reg_lambda": 30.0,
         "n_jobs": N_THREADS, "seed": seed + 100, "verbose": -1},
        lgb.Dataset(x, label=y_c3), num_boost_round=500,
    )
    return cb, click, contact


def predict_basefull(models, x: np.ndarray, sids: pd.Series) -> np.ndarray:
    cb, click, contact = models
    pm = cb.predict_proba(x)
    s_mc = qz(pm[:, 1] + 3.0 * pm[:, 2], sids)
    s_click = qz(click.predict(x, raw_score=True), sids)
    s_contact = qz(contact.predict(x, raw_score=True), sids)
    return qz(0.60 * s_mc + 0.25 * s_click + 0.15 * s_contact, sids)


def build_xy(features: dict[int, np.ndarray], meta: dict[int, dict[str, np.ndarray]], days: list[int],
             active_only: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, ds = [], [], []
    for day in days:
        mask = meta[day]["active"] if active_only else np.ones(len(meta[day]["target"]), dtype=bool)
        xs.append(features[day][mask])
        ys.append(meta[day]["target"][mask])
        ds.append(meta[day]["day"][mask])
    return np.ascontiguousarray(np.vstack(xs)), np.concatenate(ys), np.concatenate(ds)


def q_nn(tf: pd.DataFrame, raw: pd.DataFrame) -> np.ndarray:
    return ~q_has_next(tf, raw["search_id"])


def per_query_ndcg(frame: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    d = frame[["search_id", "item_id", "target"]].copy()
    d["score"] = np.asarray(scores, dtype=np.float64)
    d["item_id_lex"] = d["item_id"].astype(str)
    ranked = d.sort_values(["search_id", "score", "item_id_lex"], ascending=[True, False, True], kind="mergesort")
    ranked["rank"] = ranked.groupby("search_id", sort=False).cumcount() + 1
    top = ranked[ranked["rank"] <= 10]
    dcg = (top["target"] / np.log2(top["rank"] + 1)).groupby(top["search_id"], sort=False).sum()
    ideal = d.sort_values(["search_id", "target"], ascending=[True, False], kind="mergesort")
    ideal["rank"] = ideal.groupby("search_id", sort=False).cumcount() + 1
    topi = ideal[ideal["rank"] <= 10]
    idcg = (topi["target"] / np.log2(topi["rank"] + 1)).groupby(topi["search_id"], sort=False).sum()
    return dcg.reindex(idcg[idcg > 0].index, fill_value=0.0) / idcg[idcg > 0]


def paired_bootstrap_ci(q_new: pd.Series, q_ref: pd.Series, seed: int = 42, n_boot: int = 10000) -> dict:
    ix = q_new.index.intersection(q_ref.index)
    delta = (q_new.loc[ix] - q_ref.loc[ix]).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float32)
    block = 250
    for start in range(0, n_boot, block):
        n = min(block, n_boot - start)
        draw = rng.integers(0, len(delta), size=(n, len(delta)))
        means[start:start+n] = delta[draw].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "delta": float(delta.mean()), "ci95": [float(lo), float(hi)],
        "wins": int((delta > 1e-12).sum()), "losses": int((delta < -1e-12).sum()),
    }


def save_final_models(base_models, t100, t33) -> None:
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    base_models[0].save_model(str(FINAL_MODEL_DIR / "basefull_catboost_mc.cbm"))
    base_models[1].save_model(str(FINAL_MODEL_DIR / "basefull_lgb_click.txt"))
    base_models[2].save_model(str(FINAL_MODEL_DIR / "basefull_lgb_contact.txt"))
    for name, models in [("t100", t100), ("t33", t33)]:
        models[0].save_model(str(FINAL_MODEL_DIR / f"{name}_catboost_mc.cbm"))
        models[1].save_model(str(FINAL_MODEL_DIR / f"{name}_lgb_click.txt"))


def main() -> None:
    start = time.time()
    print("[1/7] Load labeled train", flush=True)
    train = pd.read_csv(ROOT / "train.csv", usecols=DATA_COLS + ["target"]).reset_index(drop=True)
    print("[2/7] Build BaseFull per day: lexical + E5/ColBERT + ranks + causal history", flush=True)
    x_by_day, meta_by_day, raw_days, history_past, feature_names = build_day_features(train)
    # Compute day-3 rollout hour from training days 0-3; no /tmp cache is needed.
    gh3_by_search = align_day_hours_with_past(
        train.loc[train["day"] <= 3].reset_index(drop=True), target_day=3
    )
    del train
    gc.collect()
    print(f"BaseFull feature count={len(feature_names)}", flush=True)

    print("[3/7] Temporal BaseFull holdout: days 0–3 -> day 4", flush=True)
    x_val_tr, y_val_tr, d_val_tr = build_xy(x_by_day, meta_by_day, [0, 1, 2, 3], active_only=True)
    # Keep weights aligned to the active rows, not to the full day.
    val_weights = np.where(d_val_tr == 3, 1.5, np.where(d_val_tr == 2, 1.2, 1.0)).astype(np.float32)
    val_base_models = fit_basefull(x_val_tr, y_val_tr, val_weights, 42)
    x4_base = x_by_day[4]
    base4 = predict_basefull(val_base_models, x4_base, raw_days[4]["search_id"])
    del x_val_tr, y_val_tr, d_val_tr, val_weights, val_base_models
    gc.collect()

    print("[4/7] Validate T100/T33 at test density", flush=True)
    d3 = raw_days[3]
    d4 = raw_days[4]
    tf3_100 = build_day_session_trajectory_features(d3, include_e5=False)
    tf3_33a = build_tf_33(d3, 101)
    tf3_33b = build_tf_33(d3, 202)
    tf4_33 = build_tf_33(d4, 42)
    gh3 = d3["search_id"].map(gh3_by_search).to_numpy(dtype=np.float32)
    if len(gh3) != len(d3):
        raise ValueError("Computed day-3 rollout hours are not aligned with train.csv")
    post3 = (gh3 >= 11.33) | np.isnan(gh3)
    pmax3 = d3.groupby("search_id", sort=False)["pctr"].transform("max").to_numpy()
    pos3 = active_mask(d3)
    nn3_100 = q_nn(tf3_100, d3)
    nn3_33a = q_nn(tf3_33a, d3)
    nn3_33b = q_nn(tf3_33b, d3)
    m100_v = pos3 & (pmax3 <= 0.55) & (post3 | nn3_100)
    m33a_v = pos3 & (pmax3 <= 0.55) & (post3 | nn3_33a)
    m33b_v = pos3 & (pmax3 <= 0.55) & (post3 | nn3_33b)

    def stack(base: np.ndarray, tf: pd.DataFrame, mask: np.ndarray | None = None) -> np.ndarray:
        x = np.hstack([base, tf.to_numpy(dtype=np.float32, copy=False)])
        return np.ascontiguousarray(x if mask is None else x[mask])

    xtr_t100_v = stack(x_by_day[3], tf3_100, m100_v)
    ytr_t100_v = d3.loc[m100_v, "target"].to_numpy(dtype=np.int32)
    xtr_t33_v = np.vstack([stack(x_by_day[3], tf3_33a, m33a_v), stack(x_by_day[3], tf3_33b, m33b_v)])
    ytr_t33_v = np.concatenate([d3.loc[m33a_v, "target"].to_numpy(), d3.loc[m33b_v, "target"].to_numpy()]).astype(np.int32)
    xval_t = stack(x_by_day[4], tf4_33)
    no_next4 = q_nn(tf4_33, d4)
    t100_v = trajectory_models(xtr_t100_v, ytr_t100_v, 42)
    t33_v = trajectory_models(xtr_t33_v, ytr_t33_v, 42)
    p100_val = predict_trajectory(t100_v, xval_t, d4["search_id"])
    p33_val = predict_trajectory(t33_v, xval_t, d4["search_id"])
    tmix_val = qz(0.5 * p100_val + 0.5 * p33_val, d4["search_id"])
    val_scores: dict[str, np.ndarray] = {"tmix": tmix_val}
    validation: dict[str, object] = {
        "split": "train days 0-3 -> holdout day 4; day 4 density simulated with three disjoint search-id shards",
        "train_base_rows": int(sum(meta_by_day[d]["active"].sum() for d in [0, 1, 2, 3])),
        "t100_rows": int(len(xtr_t100_v)), "t33_rows": int(len(xtr_t33_v)),
        "base_features": int(len(feature_names)), "trajectory_features": int(tf4_33.shape[1]),
    }
    for w in [0.0, 0.25, 0.40, 0.50]:
        scores = tmix_val.copy()
        if w:
            scores[no_next4] = (1.0 - w) * scores[no_next4] + w * base4[no_next4]
        key = f"mix_basefull_{w:.2f}"
        validation[key] = float(evaluate_frame(d4.assign(score=scores)).ndcg_at_10)
        val_scores[key] = scores
        print(f"  day4 {key}: NDCG@10={validation[key]:.6f}", flush=True)
    candidate_weights = [0.25, 0.40, 0.50]
    selected_weight = max(candidate_weights, key=lambda w: float(validation[f"mix_basefull_{w:.2f}"]))
    validation["selected_base_weight"] = selected_weight
    per_query = {k: per_query_ndcg(d4, v) for k, v in val_scores.items()}
    validation["bootstrap_vs_tmix"] = {
        f"w{w:.2f}": paired_bootstrap_ci(per_query[f"mix_basefull_{w:.2f}"], per_query["tmix"])
        for w in candidate_weights
    }
    (RUN_DIR / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Selected BaseFull gate={selected_weight:.2f}; validation report saved", flush=True)

    del t100_v, t33_v, xtr_t100_v, xtr_t33_v, xval_t, val_scores, per_query
    gc.collect()

    print("[5/7] Fit final five-day BaseFull and T100/T33 models", flush=True)
    x_base_final, y_base_final, d_base_final = build_xy(x_by_day, meta_by_day, sorted(meta_by_day), active_only=True)
    w_base_final = np.where(d_base_final == 4, 1.5, np.where(d_base_final == 3, 1.2, np.where(d_base_final == 2, 1.1, 1.0))).astype(np.float32)
    base_final_models = fit_basefull(x_base_final, y_base_final, w_base_final, 142)
    del x_base_final, y_base_final, d_base_final, w_base_final

    d3, d4 = raw_days[3], raw_days[4]
    tf3_100 = build_day_session_trajectory_features(d3, include_e5=False)
    tf4_100 = build_day_session_trajectory_features(d4, include_e5=False)
    tf3_33a, tf3_33b = build_tf_33(d3, 101), build_tf_33(d3, 202)
    tf4_33a, tf4_33b = build_tf_33(d4, 303), build_tf_33(d4, 404)
    pmax4 = d4.groupby("search_id", sort=False)["pctr"].transform("max").to_numpy()
    pos4 = active_mask(d4)
    pmax3 = d3.groupby("search_id", sort=False)["pctr"].transform("max").to_numpy()
    pos3 = active_mask(d3)
    m100_3 = pos3 & (pmax3 <= 0.55) & post3
    m100_4 = pos4 & (pmax4 <= 0.55)
    nn3a, nn3b = q_nn(tf3_33a, d3), q_nn(tf3_33b, d3)
    m33_3a = pos3 & (pmax3 <= 0.55) & (post3 | nn3a)
    m33_3b = pos3 & (pmax3 <= 0.55) & (post3 | nn3b)
    m33_4 = pos4 & (pmax4 <= 0.55)
    x_t100 = np.vstack([stack(x_by_day[3], tf3_100, m100_3), stack(x_by_day[4], tf4_100, m100_4)]).astype(np.float32, copy=False)
    y_t100 = np.concatenate([d3.loc[m100_3, "target"].to_numpy(), d4.loc[m100_4, "target"].to_numpy()]).astype(np.int32)
    x_t33 = np.vstack([
        stack(x_by_day[3], tf3_33a, m33_3a), stack(x_by_day[3], tf3_33b, m33_3b),
        stack(x_by_day[4], tf4_33a, m33_4), stack(x_by_day[4], tf4_33b, m33_4),
    ]).astype(np.float32, copy=False)
    y_t33 = np.concatenate([
        d3.loc[m33_3a, "target"].to_numpy(), d3.loc[m33_3b, "target"].to_numpy(),
        d4.loc[m33_4, "target"].to_numpy(), d4.loc[m33_4, "target"].to_numpy(),
    ]).astype(np.int32)
    t100_final = trajectory_models(x_t100, y_t100, 42)
    t33_final = trajectory_models(x_t33, y_t33, 42)
    del x_t100, x_t33, y_t100, y_t33
    gc.collect()
    save_final_models(base_final_models, t100_final, t33_final)
    (FINAL_MODEL_DIR / "feature_names.json").write_text(json.dumps(feature_names, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[6/7] Build test predictions day by day", flush=True)
    test = de_shift_test_day(pd.read_csv(ROOT / "test.csv.gz", usecols=DATA_COLS).reset_index(drop=True))
    base_test = np.zeros(len(test), dtype=np.float32)
    t100_test = np.zeros(len(test), dtype=np.float32)
    t33_test = np.zeros(len(test), dtype=np.float32)
    no_next_test = np.zeros(len(test), dtype=bool)
    test_day_meta = {}
    for day, part in test.groupby("day", sort=True):
        idx = part.index.to_numpy()
        xdf = build_basefull_features(part, history_past)
        if list(xdf.columns) != feature_names:
            raise ValueError(f"BaseFull test feature columns differ on day {day}")
        xpart = matrix(xdf)
        base_test[idx] = predict_basefull(base_final_models, xpart, part["search_id"])
        tf100 = build_day_session_trajectory_features(part, include_e5=False)
        # test is already sampled at approximately 31% traffic; don't shard it
        # again. T33 receives the complete within-day test graph at that density.
        tf33 = build_day_session_trajectory_features(part, include_e5=False)
        xt100 = np.ascontiguousarray(np.hstack([xpart, tf100.to_numpy(dtype=np.float32, copy=False)]))
        xt33 = np.ascontiguousarray(np.hstack([xpart, tf33.to_numpy(dtype=np.float32, copy=False)]))
        t100_test[idx] = predict_trajectory(t100_final, xt100, part["search_id"])
        t33_test[idx] = predict_trajectory(t33_final, xt33, part["search_id"])
        no_next_test[idx] = q_nn(tf33, part)
        test_day_meta[str(int(day))] = {"rows": int(len(part)), "searches": int(part["search_id"].nunique())}
        print(f"  day {int(day)}: {len(part):,} rows, {part['search_id'].nunique():,} searches", flush=True)
        del xdf, xpart, tf100, tf33, xt100, xt33
        gc.collect()

    tmix_test = qz(0.5 * t100_test + 0.5 * t33_test, test["search_id"])
    scores = tmix_test.copy()
    scores[no_next_test] = (1.0 - selected_weight) * tmix_test[no_next_test] + selected_weight * base_test[no_next_test]
    scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if not np.isfinite(scores).all() or len(scores) != len(test):
        raise ValueError("Non-finite or misaligned test scores")

    print("[7/7] Write and validate the submission", flush=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RUN_DIR / "submission.csv"
    txt_path = RUN_DIR / "submission.txt"
    n_written = write_submission(test[["search_id", "item_id"]].itertuples(index=False, name=None), scores, csv_path)
    n_pack, test_id = pack_submission(csv_path, ROOT / "test.csv.gz", ROOT / "DS Bootcamp Classic ML + LLM 27w1.zip", txt_path)
    manifest = {
        "pipeline": "BaseFull(E5+ColBERT+cross-day history) + 50/50 T100/T33; BaseFull gated on no-next rows",
        "train_days": sorted(raw_days), "test_rows": int(len(test)), "prediction_rows": n_written,
        "packed_rows": int(n_pack), "test_id": test_id,
        "test_sha256": hashlib.sha256((ROOT / "test.csv.gz").read_bytes()).hexdigest(),
        "test_days": test_day_meta,
        "basefull_features": feature_names,
        "trajectory_features": int(tf4_33.shape[1]),
        "trajectory_train": "day 3 post-rollout + day 4; T33 uses two independently seeded 33% search-id views per day",
        "trajectory_inference": "within-day only; test days never stitched across midnight",
        "history_deshift": {"hours": "subtract 24*(day-8) from item/logcat view ages", "count_factors": DECAY_BY_SHIFT},
        "validation_day4": validation,
        "base_weight_on_no_next": selected_weight,
        "score_summary": {"mean": float(scores.mean()), "std": float(scores.std()), "no_next_share": float(no_next_test.mean())},
        "models_dir": str(FINAL_MODEL_DIR.relative_to(ROOT)),
        "elapsed_seconds": round(time.time()-start, 1),
    }
    (RUN_DIR / "submission.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV: {csv_path}", flush=True)
    print(f"Official payload: {txt_path}; rows={n_pack:,}; test_id={test_id}", flush=True)
    print(f"Validation NDCG@10={validation[f'mix_basefull_{selected_weight:.2f}']:.6f}; total={time.time()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
