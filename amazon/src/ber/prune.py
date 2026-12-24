"""Stage 2 - union of blockers, first-stage scorer, top-K pruning, context features."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz import fuzz
from rapidfuzz.process import cpdist

from . import data
from .blocking import block_path, blocker_names
from .config import work
from .utils import (LOG, group_context, pair_key, rank_within, read_parquet, save_json, split_key,
                    timer, write_parquet)

REC_COLS_CHEAP = ["name_core", "addr_core", "name_norm", "addr_hnum"]


def pairs_dir(cfg, split):
    return work(cfg, split, "pairs")


def load_blocks(cfg, split, meta, country):
    out = {}
    for name in blocker_names(cfg):
        p = block_path(cfg, split, meta, country, name)
        if not p.exists():
            if name == "emb":
                raise FileNotFoundError(f"{p} missing: run the `embed` stage or disable embeddings")
            continue
        b = read_parquet(p)
        order = np.argsort(b["s1"].values, kind="stable")
        out[name] = {k: b[k].values[order] for k in ("s1", "s23", "score", "rank")}
    return out


def union(blocks, cfg, lo=None, hi=None, s1_subset=None):
    """Wide candidate table for S1 rids in [lo, hi) or in ``s1_subset`` (sorted array)."""
    key_fields = cfg["blocking"]["keys"]["fields"]
    sel, keys = {}, []
    for name, b in blocks.items():
        if s1_subset is not None:
            idx = np.flatnonzero(np.isin(b["s1"], s1_subset))
        else:
            a, z = np.searchsorted(b["s1"], lo), np.searchsorted(b["s1"], hi)
            idx = np.arange(a, z)
        sel[name] = idx
        keys.append(pair_key(b["s1"][idx], b["s23"][idx]))
    allk = np.concatenate(keys) if keys else np.array([], np.int64)
    uk, inv = np.unique(allk, return_inverse=True)
    s1, s23 = split_key(uk)
    u = {"s1": s1, "s23": s23}
    n = len(uk)
    n_blockers = np.zeros(n, np.int8)
    off = 0
    for name, b in blocks.items():
        idx = sel[name]
        pos = inv[off:off + len(idx)]
        off += len(idx)
        if name == "keys":
            bits = np.zeros(n, np.int32)
            bits[pos] = b["score"][idx].astype(np.int32)
            for i, f in enumerate(key_fields):
                u[f"key_{f}"] = ((bits >> i) & 1).astype(np.int8)
            u["n_keys"] = sum(u[f"key_{f}"] for f in key_fields).astype(np.int8)
            n_blockers += (bits > 0)
        else:
            sc = np.zeros(n, np.float32)
            rk = np.full(n, 999, np.int16)
            sc[pos] = b["score"][idx]
            rk[pos] = b["rank"][idx]
            u[f"sc_{name}"], u[f"rk_{name}"] = sc, rk
            n_blockers += (sc > 0)
    u["n_blockers"] = n_blockers
    return pd.DataFrame(u)


def load_recs_cheap(cfg, split, meta, country):
    """Compact Arrow string columns (+ numpy house numbers) for one country."""
    t = pq.read_table(data.country_path(cfg, split, meta, country), columns=REC_COLS_CHEAP)
    return {c: (t.column(c).combine_chunks() if c != "addr_hnum" else t.column(c).to_numpy())
            for c in REC_COLS_CHEAP}


def _take(arr, idx):
    return arr.take(pa.array(np.asarray(idx, dtype=np.int64))).to_pylist()


def _cp(a, b, scorer, n_jobs):
    return (cpdist(a, b, scorer=scorer, workers=n_jobs, dtype=np.float32) / 100.0).astype(np.float32)


def cheap_features(u, recs, lo, n_jobs):
    i, j = u["s1"].values - lo, u["s23"].values - lo
    for col, feats in (("name_core", [("c_name_tset", fuzz.token_set_ratio)]),
                       ("name_norm", [("c_name_ratio", fuzz.ratio)]),
                       ("addr_core", [("c_addr_tset", fuzz.token_set_ratio), ("c_addr_ratio", fuzz.ratio)])):
        a, b = _take(recs[col], i), _take(recs[col], j)
        for name, scorer in feats:
            u[name] = _cp(a, b, scorer, n_jobs)
        del a, b
    hn = recs["addr_hnum"]
    u["c_hnum_eq"] = np.where((hn[i] >= 0) & (hn[j] >= 0), (hn[i] == hn[j]).astype(np.float32), np.nan
                              ).astype(np.float32)
    return u


def prune_features(cfg):
    names = [n for n in blocker_names(cfg) if n != "keys"]
    f = [f"sc_{n}" for n in names] + [f"rk_{n}" for n in names]
    f += [f"key_{k}" for k in cfg["blocking"]["keys"]["fields"]] + ["n_keys", "n_blockers"]
    f += ["c_name_tset", "c_name_ratio", "c_addr_tset", "c_addr_ratio", "c_hnum_eq"]
    return f


def label_pairs(u, gt_keys_sorted):
    k = pair_key(u["s1"].values, u["s23"].values)
    pos = np.searchsorted(gt_keys_sorted, k)
    pos = np.minimum(pos, len(gt_keys_sorted) - 1)
    return (gt_keys_sorted[pos] == k).astype(np.int8) if len(gt_keys_sorted) else np.zeros(len(k), np.int8)


def gt_sorted_keys(gt):
    return np.sort(pair_key(gt["s1"].values, gt["s23"].values)) if gt is not None else None


def run_prune_fit(cfg, force=False):
    model_path = work(cfg, "models", "prune.txt")
    if model_path.exists() and not force:
        LOG.info("prune_fit: model exists (use --force to refit)")
        return
    split = "train"
    meta = data.load_meta(cfg, split)
    gt = data.load_gt_pairs(cfg, split)
    gtk = gt_sorted_keys(gt)
    roles = read_parquet(work(cfg, split, "roles.parquet"))
    fit_ids = np.sort(roles.loc[roles["role"] == 1, "s1"].values)
    n_jobs = cfg["runtime"]["n_jobs"]
    frames = []
    for country, cm in meta["countries"].items():
        ids = fit_ids[(fit_ids >= cm["lo"]) & (fit_ids < cm["s1_hi"])]
        if len(ids) == 0 or cm["n_s23"] == 0:
            continue
        with timer(f"prune_fit union {country} ({len(ids):,} S1)"):
            blocks = load_blocks(cfg, split, meta, country)
            u = union(blocks, cfg, s1_subset=ids)
            recs = load_recs_cheap(cfg, split, meta, country)
            u = cheap_features(u, recs, cm["lo"], n_jobs)
            u["label"] = label_pairs(u, gtk)
            frames.append(u)
            del blocks, recs
    u = pd.concat(frames, ignore_index=True)
    feats = prune_features(cfg)
    n_true = len(gt[np.isin(gt["s1"].values, fit_ids)])
    LOG.info(f"  prune_fit: {len(u):,} union pairs, {len(u) / max(len(fit_ids), 1):.1f}/S1, "
             f"union recall={u['label'].sum() / max(n_true, 1):.4f}")
    p = cfg["prune"]["lgb"]
    params = {"objective": "binary", "learning_rate": p.get("learning_rate", 0.1),
              "num_leaves": p.get("num_leaves", 63), "min_data_in_leaf": 100,
              "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1,
              "num_threads": n_jobs, "verbose": -1, "seed": cfg["runtime"]["seed"]}
    dtr = lgb.Dataset(u[feats].astype(np.float32), label=u["label"].values, free_raw_data=True)
    model = lgb.train(params, dtr, num_boost_round=int(p.get("num_rounds", 300)))
    model.save_model(str(model_path))
    LOG.info(f"  prune model saved -> {model_path}")


def run_prune(cfg, split, force=False):
    meta = data.load_meta(cfg, split)
    model = lgb.Booster(model_file=str(work(cfg, "models", "prune.txt")))
    feats = prune_features(cfg)
    K = int(cfg["prune"]["top_k"])
    recall_ks = sorted(set(cfg["prune"].get("recall_ks", [5, 10, 20, 25, 30, 50]) + [K]))
    gt = data.load_gt_pairs(cfg, split)
    gtk = gt_sorted_keys(gt)
    truth_cnt = np.bincount(gt["s1"].values, minlength=meta["n"]) if gt is not None else None
    scope = None
    if split == "train":
        roles = read_parquet(work(cfg, split, "roles.parquet"))
        scope = np.zeros(meta["n"], bool)
        scope[roles.loc[roles["role"] == 2, "s1"].values] = True
    g1 = None
    if split == "train":
        g1 = np.zeros(meta["n"], bool)
        g1[roles.loc[roles["role"] == 0, "s1"].values] = True
    n_jobs = cfg["runtime"]["n_jobs"]
    chunk = int(cfg["runtime"]["chunk_s1"])
    report_path = work(cfg, split, "reports", "blocking_recall.json")
    report = json.load(open(report_path)) if report_path.exists() else {}
    pdir = pairs_dir(cfg, split)

    for country, cm in meta["countries"].items():
        cfile = cm["file"]
        done_flag = pdir / f"{cfile}.done"
        if done_flag.exists() and not force:
            LOG.info(f"prune[{split}/{country}] already done")
            continue
        for old in pdir.glob(f"{cfile}__*.parquet"):
            old.unlink()
        if cm["n_s1"] == 0:
            done_flag.touch()
            continue
        stats = {"n_s1": 0, "n_true": 0, "union_pairs": 0, "union_found": 0,
                 **{f"found@{k}": 0 for k in recall_ks}}
        mins, fulls = [], []
        if cm["n_s23"] > 0:
            blocks = load_blocks(cfg, split, meta, country)
            recs = load_recs_cheap(cfg, split, meta, country)
        for st in range(cm["lo"], cm["s1_hi"], chunk):
            en = min(st + chunk, cm["s1_hi"])
            stats["n_s1"] += en - st
            if truth_cnt is not None:
                stats["n_true"] += int(truth_cnt[st:en].sum())
            if cm["n_s23"] == 0:
                continue
            with timer(f"prune[{split}/{country}] S1 {st - cm['lo']:,}-{en - cm['lo']:,}"):
                u = union(blocks, cfg, lo=st, hi=en)
                if u.empty:
                    continue
                u = cheap_features(u, recs, cm["lo"], n_jobs)
                u["prune_score"] = model.predict(u[feats].astype(np.float32), num_threads=n_jobs
                                                 ).astype(np.float32)
                r = rank_within(u["s1"].values, u["prune_score"].values)
                if gtk is not None:
                    u["label"] = label_pairs(u, gtk)
                    lab = u["label"].values.astype(bool)
                    stats["union_found"] += int(lab.sum())
                    for k in recall_ks:
                        stats[f"found@{k}"] += int((lab & (r < k)).sum())
                stats["union_pairs"] += len(u)
                u = u[r < K].reset_index(drop=True)
                mins.append(u[["s1", "s23", "prune_score"] + (["label"] if gtk is not None else [])])
                keep = scope[u["s1"].values] if scope is not None else np.ones(len(u), bool)
                fulls.append(u[keep].reset_index(drop=True))
        if cm["n_s23"] > 0:
            del blocks, recs
        if mins:
            with timer(f"context features [{split}/{country}]"):
                m = pd.concat(mins, ignore_index=True)
                if g1 is not None:
                    write_parquet(m[g1[m["s1"].values]].reset_index(drop=True),
                                  work(cfg, split, "g1_cands", f"{cfile}.parquet"))
                ctx = context_features(m)
                in_scope = scope[m["s1"].values] if scope is not None else np.ones(len(m), bool)
                ctx = ctx[in_scope].reset_index(drop=True)
                off = 0
                for ci, f in enumerate(fulls):
                    part = ctx.iloc[off:off + len(f)].reset_index(drop=True)
                    off += len(f)
                    assert (part["s23"].values == f["s23"].values).all(), "context misaligned"
                    if len(f):
                        f = pd.concat([f, part.drop(columns=["s1", "s23"])], axis=1)
                        write_parquet(f, pdir / f"{cfile}__{ci:03d}.parquet")
        done_flag.touch()
        stats["kept_pairs"] = int(sum(len(x) for x in mins))
        if stats["n_true"]:
            stats["union_recall"] = stats["union_found"] / stats["n_true"]
            for k in recall_ks:
                stats[f"recall@{k}"] = stats[f"found@{k}"] / stats["n_true"]
        stats["avg_union_per_s1"] = stats["union_pairs"] / max(stats["n_s1"], 1)
        stats["avg_kept_per_s1"] = stats["kept_pairs"] / max(stats["n_s1"], 1)
        report[country] = stats
        save_json(report, report_path)
        LOG.info(f"  prune[{split}/{country}] " + ", ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v:,}" for k, v in stats.items()
            if k.startswith(("recall", "union_recall", "avg", "kept"))))


def context_features(m):
    s1, s23, sc = m["s1"].values, m["s23"].values, m["prune_score"].values
    rank, n, best_other = group_context(s1, sc)
    rrank, rn, rbest_other = group_context(s23, sc)
    inv = np.unique(s1, return_inverse=True)[1]
    n_hi = np.bincount(inv, weights=(sc >= 0.5))[inv].astype(np.int16)
    return pd.DataFrame({
        "s1": s1, "s23": s23,
        "ctx_rank": rank.astype(np.int16), "ctx_n": n.astype(np.int16),
        "ctx_margin": (sc - best_other).astype(np.float32), "ctx_n_hi": n_hi,
        "ctx_rev_rank": rrank.astype(np.int16), "ctx_rev_n": rn.astype(np.int16),
        "ctx_rev_margin": (sc - rbest_other).astype(np.float32),
        "ctx_recip": ((rank == 0) & (rrank == 0)).astype(np.int8),
    })


def load_pairs(cfg, split, columns=None):
    files = sorted(pairs_dir(cfg, split).glob("*__*.parquet"))
    return pd.concat([read_parquet(f, columns) for f in files], ignore_index=True) if files else None
