"""ColBERT-style token matching and rollout-hour alignment."""

from __future__ import annotations

import re
import time
from collections import deque

import numpy as np
import pandas as pd

from .semantic_features import encode_unique, load_encoder
from .session_trajectory_features import _fast_z_arr, _token_overlap

NUM_RE = re.compile(r"\d+")

ACCESSORY_WORDS = {
    "чехол", "стекло", "пленка", "плёнка", "зарядка", "кабель", "провод",
    "коробка", "ремонт", "запчасти", "запчасть", "разбор", "донор", "сломан",
    "разбит", "дефект", "копия", "реплика", "аналог", "скупка", "выкуп",
    "аренда", "прокат", "услуги", "доставка", "настройка", "установка",
}

def compute_colbert_and_lexical_cross(df: pd.DataFrame) -> pd.DataFrame:
    """Compute token-level ColBERT MaxSim, head-noun alignment, number & accessory mismatch."""
    t0 = time.time()
    tokenizer, table = load_encoder()
    # Pre-normalize embedding table for fast dot-product cosine
    norms = np.linalg.norm(table, axis=1, keepdims=True)
    emb_norm = (table / np.maximum(norms, 1e-12)).astype(np.float32)

    q_raw = df["query"].fillna("").astype(str).str.lower().str.replace("ё", "е", regex=False)
    t_raw = (
        df["title"].fillna("").astype(str)
        .str.replace("[скрыто]", "", regex=False)
        .str.lower().str.replace("ё", "е", regex=False)
    )

    q_codes, q_vocab = pd.factorize(q_raw, sort=False)
    t_codes, t_vocab = pd.factorize(t_raw, sort=False)

    # Tokenize unique queries & titles (cap at 10 query tokens, 18 title tokens for speed)
    q_toks = [enc.ids[:10] for enc in tokenizer.encode_batch(q_vocab.tolist(), add_special_tokens=False)]
    t_toks = [enc.ids[:18] for enc in tokenizer.encode_batch(t_vocab.tolist(), add_special_tokens=False)]

    # Pre-extract numbers & first word & accessory flags on vocab
    q_nums = [set(NUM_RE.findall(s)) for s in q_vocab.tolist()]
    t_nums = [set(NUM_RE.findall(s)) for s in t_vocab.tolist()]
    q_acc = np.array([1 if any(w in s for w in ACCESSORY_WORDS) else 0 for s in q_vocab.tolist()], dtype=np.int8)
    t_acc = np.array([1 if any(w in s for w in ACCESSORY_WORDS) else 0 for s in t_vocab.tolist()], dtype=np.int8)

    # First-word embeddings of title (head noun!) and query
    t_first_words = [s.split()[0] if s.split() else "" for s in t_vocab.tolist()]
    q_first_words = [s.split()[0] if s.split() else "" for s in q_vocab.tolist()]
    tfw_codes, tfw_vecs = encode_unique(pd.Series(t_first_words))
    qfw_codes, qfw_vecs = encode_unique(pd.Series(q_first_words))
    # Full query/title pooled vectors for head-noun vs full-query cosine
    _, q_full_vecs = encode_unique(pd.Series(q_vocab))
    _, t_full_vecs = encode_unique(pd.Series(t_vocab))

    n = len(df)
    q2t_mean = np.full(n, np.nan, dtype=np.float32)
    q2t_min = np.full(n, np.nan, dtype=np.float32)
    t2q_mean = np.full(n, np.nan, dtype=np.float32)
    t_head_q_cos = np.full(n, np.nan, dtype=np.float32)
    q_head_t_cos = np.full(n, np.nan, dtype=np.float32)
    head_head_cos = np.full(n, np.nan, dtype=np.float32)
    num_match_ratio = np.full(n, np.nan, dtype=np.float32)
    num_mismatch_cnt = np.zeros(n, dtype=np.float32)
    acc_mismatch = np.zeros(n, dtype=np.float32)

    # Deduplicate (q_code, t_code) pairs so repeated pairs across searches compute once!
    pair_key = q_codes.astype(np.int64) * (len(t_vocab) + 1) + t_codes.astype(np.int64)
    p_codes, p_uniques = pd.factorize(pair_key, sort=False)
    n_pairs = len(p_uniques)
    u_qc = (p_uniques // (len(t_vocab) + 1)).astype(np.int32)
    u_tc = (p_uniques % (len(t_vocab) + 1)).astype(np.int32)

    p_q2t_mean = np.full(n_pairs, np.nan, dtype=np.float32)
    p_q2t_min = np.full(n_pairs, np.nan, dtype=np.float32)
    p_t2q_mean = np.full(n_pairs, np.nan, dtype=np.float32)
    p_num_rat = np.full(n_pairs, np.nan, dtype=np.float32)
    p_num_mis = np.zeros(n_pairs, dtype=np.float32)

    for idx in range(n_pairs):
        qc = u_qc[idx]
        tc = u_tc[idx]
        qt = q_toks[qc]
        tt = t_toks[tc]
        if qt and tt:
            # Matrix multiply: (len_q, d) @ (d, len_t) -> (len_q, len_t)
            sim = emb_norm[qt] @ emb_norm[tt].T
            qmax = sim.max(axis=1)
            tmax = sim.max(axis=0)
            p_q2t_mean[idx] = float(qmax.mean())
            p_q2t_min[idx] = float(qmax.min())
            p_t2q_mean[idx] = float(tmax.mean())
        qn = q_nums[qc]
        if qn:
            tn = t_nums[tc]
            hit = len(qn & tn)
            p_num_rat[idx] = hit / len(qn)
            p_num_mis[idx] = float(len(qn - tn))

    q2t_mean = p_q2t_mean[p_codes]
    q2t_min = p_q2t_min[p_codes]
    t2q_mean = p_t2q_mean[p_codes]
    num_match_ratio = p_num_rat[p_codes]
    num_mismatch_cnt = p_num_mis[p_codes]

    # Vectorized head-noun cosines
    chunk = 65536
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        qc = q_codes[sl]
        tc = t_codes[sl]
        t_head_q_cos[sl] = np.einsum("ij,ij->i", tfw_vecs[tfw_codes[tc]], q_full_vecs[qc])
        q_head_t_cos[sl] = np.einsum("ij,ij->i", qfw_vecs[qfw_codes[qc]], t_full_vecs[tc])
        head_head_cos[sl] = np.einsum("ij,ij->i", tfw_vecs[tfw_codes[tc]], qfw_vecs[qfw_codes[qc]])

    # Accessory mismatch: title mentions accessory/defect/rent while query does NOT
    acc_mismatch = ((t_acc[t_codes] == 1) & (q_acc[q_codes] == 0)).astype(np.float32)

    sid_codes, sid_uniques = pd.factorize(df["search_id"], sort=False)
    n_sids = len(sid_uniques)
    sids = df["search_id"]

    out = {
        "colbert_q2t_mean": q2t_mean,
        "colbert_q2t_min": q2t_min,
        "colbert_t2q_mean": t2q_mean,
        "colbert_f1": (2.0 * q2t_mean * t2q_mean) / np.maximum(q2t_mean + t2q_mean, 1e-5),
        "colbert_prec_minus_rec": t2q_mean - q2t_mean,
        "t_head_q_cos": t_head_q_cos,
        "q_head_t_cos": q_head_t_cos,
        "head_head_cos": head_head_cos,
        "num_match_ratio": num_match_ratio,
        "num_mismatch_cnt": num_mismatch_cnt,
        "acc_mismatch": acc_mismatch,
    }
    for c in ["colbert_q2t_mean", "colbert_q2t_min", "colbert_t2q_mean", "colbert_f1", "t_head_q_cos"]:
        arr = np.nan_to_num(out[c], nan=0.0)
        out[f"{c}_q_z"] = _fast_z_arr(arr, sid_codes, n_sids)
        out[f"{c}_q_rank"] = pd.Series(arr).groupby(sids, sort=False).rank(pct=True).to_numpy(dtype=np.float32)

    print(f"  ColBERT + Lexical Cross ({n} rows, {n_pairs} unique pairs) in {time.time()-t0:.1f}s")
    return pd.DataFrame(out, index=df.index).replace([np.inf, -np.inf], np.nan).astype("float32")

def align_day_hours_with_past(df_past_and_cur: pd.DataFrame, target_day: int) -> pd.Series:
    """Strictly leak-free timeline for target_day using only day <= target_day item_age_days + user_logcat_hours_since_view."""
    sids = df_past_and_cur["search_id"].to_numpy()
    u_sids, sid_inv = np.unique(sids, return_inverse=True)
    m_cnt = len(u_sids)

    order = np.argsort(df_past_and_cur["item_id"].to_numpy(), kind="mergesort")
    it_s = df_past_and_cur["item_id"].to_numpy()[order]
    si_s = sid_inv[order]
    ag_s = df_past_and_cur["item_age_days"].to_numpy(dtype=np.float64)[order]
    chg = np.flatnonzero(np.concatenate(([True], it_s[1:] != it_s[:-1], [True])))
    adj: list[list[tuple[int, float]]] = [[] for _ in range(m_cnt)]
    for i in range(len(chg) - 1):
        a, b = chg[i], chg[i + 1]
        if b - a < 2:
            continue
        s0, t0 = si_s[a], ag_s[a]
        if np.isnan(t0):
            continue
        for k in range(a + 1, b):
            if si_s[k] != s0 and not np.isnan(ag_s[k]):
                dt = ag_s[k] - t0
                adj[s0].append((si_s[k], dt))
                adj[si_s[k]].append((s0, -dt))

    s_tbl = df_past_and_cur.groupby("search_id", sort=False).agg(
        day=("day", "first"),
        uhp=("user_history_present", "first"),
        loc=("location_id", "first"),
        uv=("user_views_7d", "first"),
        ulv=("user_logcat_views_7d", "first"),
        ulvs=("user_logcat_view_share_7d", "first"),
        ulmp=("user_logcat_median_view_price_7d", "first"),
        ulh=("user_logcat_hours_since_view", "first"),
    ).reindex(u_sids)
    s_tbl["sid_i"] = np.arange(m_cnt)
    m_ulh = (s_tbl["uhp"] == 1) & s_tbl["ulh"].notna()
    su = s_tbl.loc[m_ulh].copy()
    su["ukey"] = pd.util.hash_pandas_object(
        su[["day", "loc", "uv", "ulv", "ulvs", "ulmp"]].fillna(-999), index=False
    )
    su = su.sort_values(["ukey", "ulh"])
    uk_arr = su["ukey"].to_numpy()
    si_u = su["sid_i"].to_numpy()
    ulh_u = su["ulh"].to_numpy(dtype=np.float64) / 24.0
    chg_u = np.flatnonzero(np.concatenate(([True], uk_arr[1:] != uk_arr[:-1], [True])))
    for i in range(len(chg_u) - 1):
        a, b = chg_u[i], chg_u[i + 1]
        if b - a < 2:
            continue
        s0, t0 = si_u[a], ulh_u[a]
        for k in range(a + 1, b):
            dt = ulh_u[k] - t0
            if si_u[k] != s0 and abs(dt) < 1.0:
                adj[s0].append((si_u[k], dt))
                adj[si_u[k]].append((s0, -dt))

    t_arr = np.full(m_cnt, np.nan)
    comp = np.full(m_cnt, -1, dtype=np.int32)
    cid = 0
    for st in range(m_cnt):
        if comp[st] != -1:
            continue
        q = deque([st])
        comp[st] = cid
        t_arr[st] = 0.0
        while q:
            u = q.popleft()
            for v, dt in adj[u]:
                if comp[v] == -1:
                    comp[v] = cid
                    t_arr[v] = t_arr[u] + dt
                    q.append(v)
        cid += 1

    s_day = s_tbl["day"].to_numpy()
    t_aligned = np.full(m_cnt, np.nan)
    for c in range(cid):
        mc = comp == c
        if mc.sum() < 20:
            continue
        m_prev = mc & (s_day == target_day - 1)
        m_cur = mc & (s_day == target_day)
        if m_prev.sum() >= 5 and m_cur.sum() >= 5:
            t_mid = 0.5 * (np.nanpercentile(t_arr[m_prev], 99) + np.nanpercentile(t_arr[m_cur], 1))
            t_aligned[mc] = (t_arr[mc] - t_mid) * 24.0

    m_t = s_day == target_day
    res = pd.Series(t_aligned[m_t], index=u_sids[m_t], name="global_hour")
    print(f"  Aligned day={target_day}: {res.notna().sum()}/{len(res)} searches ({100*res.notna().mean():.1f}%)")
    return res
