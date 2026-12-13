"""Frozen multilingual E5 static embeddings used by this pipeline."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "multilingual-e5-small-distilled-16m"

def load_encoder():
    from safetensors.numpy import load_file
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    table = load_file(str(MODEL_DIR / "model.safetensors"))["embeddings"]
    return tokenizer, table

def encode_unique(texts):
    tokenizer, table = load_encoder()
    codes, vocabulary = pd.factorize(texts.fillna(""), sort=False)
    vectors = np.zeros((len(vocabulary), table.shape[1]), dtype=np.float32)
    for start in range(0, len(vocabulary), 4096):
        stop = min(start + 4096, len(vocabulary))
        token_ids = [encoding.ids for encoding in tokenizer.encode_batch(
            vocabulary[start:stop].tolist(), add_special_tokens=False
        )]
        lengths = np.asarray(list(map(len, token_ids)))
        nonempty = lengths > 0
        if nonempty.any():
            flat_tokens = np.fromiter((token for row in token_ids for token in row), dtype=np.int32)
            offsets = lengths.cumsum()[nonempty] - lengths[nonempty]
            pooled = np.add.reduceat(table[flat_tokens], offsets, axis=0)
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            block = vectors[start:stop]
            block[nonempty] = pooled / np.maximum(norm, 1e-12)
    return codes, vectors

def similarities(frame, title_codes, titles, query_codes, queries, prefix):
    group_codes, group_keys = pd.factorize(frame["search_id"], sort=False)
    weight = frame["pctr"].fillna(0).to_numpy(dtype=np.float32)
    weight = np.maximum(weight, 0)
    shape = (len(group_keys), titles.shape[1])
    title_sum = np.zeros(shape, dtype=np.float32)
    weighted_title_sum = np.zeros(shape, dtype=np.float32)
    chunk_size = 32768
    for start in range(0, len(frame), chunk_size):
        rows = slice(start, start + chunk_size)
        vectors = titles[title_codes[rows]]
        np.add.at(title_sum, group_codes[rows], vectors)
        np.add.at(weighted_title_sum, group_codes[rows], vectors * weight[rows, None])

    similarity = np.full((len(frame), 3), np.nan, dtype=np.float32)
    for start in range(0, len(frame), chunk_size):
        rows = slice(start, start + chunk_size)
        vectors = titles[title_codes[rows]]
        valid_title = np.any(vectors != 0, axis=1)
        query_vectors = queries[query_codes[rows]]
        valid_match = valid_title & np.any(query_vectors != 0, axis=1)
        match = np.einsum("ij,ij->i", vectors, query_vectors)
        similarity[rows, 0] = np.where(valid_match, match, np.nan)
        peer_sums = (
            title_sum[group_codes[rows]] - vectors,
            weighted_title_sum[group_codes[rows]] - vectors * weight[rows, None],
        )
        for column, peers in enumerate(peer_sums, start=1):
            peer_norm = np.linalg.norm(peers, axis=1)
            np.divide(np.einsum("ij,ij->i", vectors, peers), peer_norm,
                      out=similarity[rows, column], where=valid_title & (peer_norm > 1e-6))

    cosine = f"{prefix}_query_cosine"
    features = pd.DataFrame(similarity, index=frame.index, columns=[
        cosine, f"{prefix}_peer_cosine", f"{prefix}_pctr_weighted_peer_cosine",
    ])
    grouped = features.groupby(frame["search_id"], sort=False, observed=True)[cosine]
    features[f"{prefix}_query_rank"] = grouped.rank(pct=True).astype("float32")
    features[f"{prefix}_query_gap_to_best"] = features[cosine] - grouped.transform("max")
    return features

def semantic_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Score each title against its query and peer titles with frozen E5 vectors."""
    title = frame["title"].astype("string").str.replace("[скрыто]", "", regex=False)
    title_codes, titles = encode_unique(title)
    query = frame["query"].replace("__MISSING__", "")
    query_codes, queries = encode_unique(query)
    return similarities(frame, title_codes, titles, query_codes, queries, "semantic")
