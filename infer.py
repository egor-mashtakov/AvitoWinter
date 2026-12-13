"""Run inference with saved ranking models on the observed test-day graphs."""

from __future__ import annotations

import gc
import hashlib
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from avito_winter.ranking_core import DATA_COLS, de_shift_test_day, q_has_next, qz
from avito_winter.base_features import build_basefull_features
from avito_winter.session_trajectory_features import build_day_session_trajectory_features
from avito_winter.submission import pack_submission, write_submission
from train import (
    FINAL_MODEL_DIR,
    ROOT,
    RUN_DIR,
    predict_basefull,
    predict_trajectory,
)


def load_cb(filename: str) -> CatBoostClassifier:
    model = CatBoostClassifier()
    model.load_model(str(FINAL_MODEL_DIR / filename))
    return model


def main() -> None:
    t0 = time.time()
    model_dir = FINAL_MODEL_DIR
    validation = json.loads((RUN_DIR / "validation.json").read_text(encoding="utf-8"))
    weight = float(validation["selected_base_weight"])
    feature_names = json.loads((model_dir / "feature_names.json").read_text(encoding="utf-8"))
    history_cols = [
        "item_id", "day", "target", "pctr", "price", "item_age_days",
        "query", "category", "location_id",
    ]
    history = pd.read_csv(ROOT / "train.csv", usecols=history_cols)
    test = de_shift_test_day(pd.read_csv(ROOT / "test.csv.gz", usecols=DATA_COLS).reset_index(drop=True))

    base_models = (
        load_cb("basefull_catboost_mc.cbm"),
        lgb.Booster(model_file=str(model_dir / "basefull_lgb_click.txt")),
        lgb.Booster(model_file=str(model_dir / "basefull_lgb_contact.txt")),
    )
    t100_models = (
        load_cb("t100_catboost_mc.cbm"),
        lgb.Booster(model_file=str(model_dir / "t100_lgb_click.txt")),
    )
    t33_models = (
        load_cb("t33_catboost_mc.cbm"),
        lgb.Booster(model_file=str(model_dir / "t33_lgb_click.txt")),
    )

    n = len(test)
    base = np.zeros(n, dtype=np.float32)
    t100 = np.zeros(n, dtype=np.float32)
    t33 = np.zeros(n, dtype=np.float32)
    no_next = np.zeros(n, dtype=bool)
    test_days: dict[str, dict[str, int]] = {}
    for day, part in test.groupby("day", sort=True):
        idx = part.index.to_numpy()
        xf = build_basefull_features(part, history)
        if list(xf.columns) != feature_names:
            raise ValueError(f"BaseFull feature columns changed on test day {day}")
        x = np.ascontiguousarray(xf.to_numpy(dtype=np.float32, copy=False))
        base[idx] = predict_basefull(base_models, x, part["search_id"])

        tf = build_day_session_trajectory_features(part, include_e5=False)
        tx = np.ascontiguousarray(np.hstack([x, tf.to_numpy(dtype=np.float32, copy=False)]))
        t100[idx] = predict_trajectory(t100_models, tx, part["search_id"])
        # Test already contains a 31%-traffic sample. Feed the entire day's graph
        # to T33; applying another 33% shard would create an unrealistic ~10% graph.
        t33[idx] = predict_trajectory(t33_models, tx, part["search_id"])
        no_next[idx] = ~q_has_next(tf, part["search_id"])
        test_days[str(int(day))] = {"rows": int(len(part)), "searches": int(part["search_id"].nunique())}
        print(f"day {int(day)}: {len(part):,} rows, no-next searches={float(no_next[idx].mean()):.1%}", flush=True)
        del xf, x, tf, tx
        gc.collect()

    tmix = qz(0.5 * t100 + 0.5 * t33, test["search_id"])
    score = tmix.copy()
    score[no_next] = (1.0 - weight) * tmix[no_next] + weight * base[no_next]
    score = np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    csv_path = RUN_DIR / "submission.csv"
    txt_path = RUN_DIR / "submission.txt"
    rows = write_submission(test[["search_id", "item_id"]].itertuples(index=False, name=None), score, csv_path)
    packed, test_id = pack_submission(csv_path, ROOT / "test.csv.gz", ROOT / "DS Bootcamp Classic ML + LLM 27w1.zip", txt_path)
    manifest_path = RUN_DIR / "submission.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update({
        "test_rows": int(n), "prediction_rows": int(rows), "packed_rows": int(packed),
        "test_id": test_id,
        "test_sha256": hashlib.sha256((ROOT / "test.csv.gz").read_bytes()).hexdigest(),
        "test_days": test_days,
        "test_trajectory_density": "complete observed day graph; no second 33% subsampling",
        "score_summary": {
            "mean": float(score.mean()), "std": float(score.std()),
            "no_next_query_share": float(no_next.mean()),
            "has_next_query_share": float((~no_next).mean()),
        },
        "elapsed_inference_seconds": round(time.time() - t0, 1),
    })
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV: {csv_path}", flush=True)
    print(f"Official payload: {txt_path}; rows={packed:,}; test_id={test_id}", flush=True)
    print(f"no-next query share={no_next.mean():.1%}; gate={weight:.2f}", flush=True)


if __name__ == "__main__":
    main()
