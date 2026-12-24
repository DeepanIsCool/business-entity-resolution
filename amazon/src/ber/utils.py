"""Logging, timing, parquet IO and vectorised group helpers."""
import json
import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

try:
    import psutil
except ImportError:
    psutil = None

LOG = logging.getLogger("ber")


def setup_logging(log_dir=None):
    if LOG.handlers:
        return LOG
    LOG.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    LOG.addHandler(h)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / "run.log", encoding="utf-8")
        fh.setFormatter(fmt)
        LOG.addHandler(fh)
    LOG.propagate = False
    return LOG


def mem_gb():
    if psutil is None:
        return float("nan")
    return psutil.Process(os.getpid()).memory_info().rss / 1e9


@contextmanager
def timer(name):
    t0 = time.time()
    LOG.info(f"[start] {name}")
    yield
    LOG.info(f"[done ] {name}  ({time.time() - t0:,.1f}s, rss={mem_gb():.2f} GB)")


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_parquet(df, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    table = pa.Table.from_pandas(df, preserve_index=False) if isinstance(df, pd.DataFrame) else df
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def read_parquet(path, columns=None):
    return pq.read_table(path, columns=columns).to_pandas()


def pair_key(a, b):
    return (np.asarray(a, dtype=np.int64) << 32) | np.asarray(b, dtype=np.int64)


def split_key(k):
    return (k >> 32).astype(np.int32), (k & 0xFFFFFFFF).astype(np.int32)


def group_starts(g_sorted):
    """Start offsets of each run in an already-sorted group array (+ final length)."""
    if len(g_sorted) == 0:
        return np.array([0], dtype=np.int64)
    s = np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1
    return np.r_[0, s, len(g_sorted)].astype(np.int64)


def rank_within(group, score):
    """0-based rank of ``score`` (descending) inside each ``group`` value. Any order input."""
    order = np.lexsort((-np.asarray(score, dtype=np.float64), group))
    g = np.asarray(group)[order]
    st = group_starts(g)
    pos = np.arange(len(g)) - np.repeat(st[:-1], np.diff(st))
    r = np.empty(len(g), dtype=np.int32)
    r[order] = pos
    return r


def group_context(group, score):
    """Per row: rank in group, group size, best score of *other* members of the group."""
    group = np.asarray(group)
    score = np.asarray(score, dtype=np.float32)
    order = np.lexsort((-score.astype(np.float64), group))
    g, s = group[order], score[order]
    st = group_starts(g)
    sizes = np.diff(st)
    pos = np.arange(len(g)) - np.repeat(st[:-1], sizes)
    top1 = np.repeat(s[st[:-1]], sizes) if len(g) else s
    second_idx = np.minimum(st[:-1] + 1, st[1:] - 1)
    top2 = np.where(sizes > 1, s[second_idx], 0.0) if len(g) else s
    top2 = np.repeat(top2, sizes)
    best_other = np.where(pos == 0, top2, top1).astype(np.float32)
    rank = np.empty(len(g), np.int32)
    size = np.empty(len(g), np.int32)
    bo = np.empty(len(g), np.float32)
    rank[order], size[order], bo[order] = pos, np.repeat(sizes, sizes), best_other
    return rank, size, bo


def sample_ids(ids, n, seed):
    ids = np.asarray(ids)
    if n is None or n >= len(ids):
        return ids.copy()
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(ids, size=int(n), replace=False))
