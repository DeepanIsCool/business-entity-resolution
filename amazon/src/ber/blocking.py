"""Stage 1 - candidate generation (recall first)."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sparse_dot_topn import sp_matmul_topn

from . import data
from .config import work
from .utils import LOG, group_starts, pair_key, split_key, timer, write_parquet
from .vectorize import TfidfSpace


def block_path(cfg, split, meta, country, name):
    return work(cfg, split, "blocks", f"{meta['countries'][country]['file']}__{name}.parquet")


def space_path(cfg, split, meta, country, name):
    return work(cfg, split, "spaces", f"{meta['countries'][country]['file']}__{name}.npz")


def space_from_cfg(b):
    return TfidfSpace(analyzer=b.get("analyzer", "char_wb"), ngram=b.get("ngram", (3, 3)),
                      max_df_frac=b.get("max_df_frac", 0.02), max_df_abs=b.get("max_df_abs"),
                      min_df=b.get("min_df", 1), binary=b.get("binary", False),
                      n_features=b.get("n_features", 2 ** 20))


def topk_sparse(Q, BT, top_n, threshold, n_jobs, chunk=20_000):
    """Top-n cosine neighbours of every row of Q among the columns of BT (= index.T, CSR)."""
    rows, cols, vals, ranks = [], [], [], []
    for st in range(0, Q.shape[0], chunk):
        C = sp_matmul_topn(Q[st:st + chunk], BT, top_n=top_n, threshold=threshold, sort=True,
                           n_threads=n_jobs)
        C = C.tocsr()
        cnt = np.diff(C.indptr)
        r = np.repeat(np.arange(C.shape[0]), cnt) + st
        rk = np.arange(C.nnz) - np.repeat(C.indptr[:-1], cnt)
        rows.append(r.astype(np.int32)); cols.append(C.indices.astype(np.int32))
        vals.append(C.data.astype(np.float32)); ranks.append(rk.astype(np.int16))
    if not rows:
        return (np.array([], np.int32),) * 2 + (np.array([], np.float32), np.array([], np.int16))
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(vals), np.concatenate(ranks)


def search(Q, kq, X, kx, top_n, threshold, n_jobs, chunk):
    """Top-n neighbours of every row of Q among the rows of X."""
    if kq is None:
        return topk_sparse(Q, X.T.tocsr(), top_n, threshold, n_jobs, chunk)
    x_empty = np.flatnonzero(kx == "")
    out = []
    for v in pd.unique(kq):
        qi = np.flatnonzero(kq == v)
        xi = np.arange(len(kx)) if v == "" else np.union1d(np.flatnonzero(kx == v), x_empty)
        if len(qi) == 0 or len(xi) == 0:
            continue
        r, c, s_, rk = topk_sparse(Q[qi], X[xi].T.tocsr(), top_n, threshold, n_jobs, chunk)
        out.append((qi[r].astype(np.int32), xi[c].astype(np.int32), s_, rk))
    if not out:
        return (np.array([], np.int32),) * 2 + (np.array([], np.float32), np.array([], np.int16))
    r, c, s_, rk = (np.concatenate(z) for z in zip(*out))
    order = np.argsort(r, kind="stable")
    return r[order], c[order], s_[order], rk[order]


def key_blocker(col, n1, lo, fields, cap):
    """Exact-key joins between S1 rows [0, n1) and S2/S3 rows [n1, N) of one country."""
    parts = []
    for bit, f in enumerate(fields):
        if f == "acr_hnum":
            acr, hn = col("name_acr"), col("addr_hnum")
            k = np.where((acr != "") & (hn >= 0), acr.astype(object) + "_" + hn.astype(str).astype(object), "")
        else:
            k = col(f)
        N = len(k)
        q = pd.DataFrame({"k": k[:n1], "s1": np.arange(n1, dtype=np.int32) + lo})
        x = pd.DataFrame({"k": k[n1:], "s23": np.arange(N - n1, dtype=np.int32) + lo + n1})
        del k
        q, x = q[q["k"] != ""], x[x["k"] != ""]
        xc, qc = x["k"].value_counts(), q["k"].value_counts()
        good = xc.index[xc.values <= cap].intersection(qc.index[qc.values <= cap])
        m = q[q["k"].isin(good)].merge(x[x["k"].isin(good)], on="k")[["s1", "s23"]]
        m["bit"] = np.int16(1 << bit)
        parts.append(m)
        LOG.info(f"    key[{f}]: {len(m):,} pairs")
    m = pd.concat(parts, ignore_index=True)
    if m.empty:
        return pd.DataFrame({"s1": np.array([], np.int32), "s23": np.array([], np.int32),
                             "score": np.array([], np.float32), "rank": np.array([], np.int16)})
    k = pair_key(m["s1"].values, m["s23"].values)
    order = np.argsort(k, kind="stable")
    k, bits = k[order], m["bit"].values[order]
    st = group_starts(k)[:-1]
    s1, s23 = split_key(k[st])
    return pd.DataFrame({"s1": s1, "s23": s23,
                         "score": np.bitwise_or.reduceat(bits, st).astype(np.float32),
                         "rank": np.zeros(len(st), np.int16)})


def run_block(cfg, split, force=False):
    meta = data.load_meta(cfg, split)
    bc = cfg["blocking"]
    n_jobs = cfg["runtime"]["n_jobs"]
    tfidf_blockers = bc["tfidf"]
    feature_spaces = bc.get("feature_spaces", [])
    for country, cm in meta["countries"].items():
        n1, n23 = cm["n_s1"], cm["n_s23"]
        if n1 == 0 or n23 == 0:
            LOG.info(f"block[{split}/{country}] skipped (s1={n1}, s23={n23})")
            continue
        def done(b):
            if b["name"] == "keys":
                return block_path(cfg, split, meta, country, "keys").exists()
            ok = space_path(cfg, split, meta, country, b["name"]).exists()
            if b in tfidf_blockers:
                ok &= block_path(cfg, split, meta, country, b["name"]).exists()
                if b.get("rev_top_n"):
                    ok &= block_path(cfg, split, meta, country, b["name"] + "_rev").exists()
            return ok

        todo = [b for b in tfidf_blockers + feature_spaces + [{"name": "keys"}] if force or not done(b)]
        if not todo:
            LOG.info(f"block[{split}/{country}] already done")
            continue
        path = data.country_path(cfg, split, meta, country)
        lo = cm["lo"]

        def col(name):
            a = pq.read_table(path, columns=[name]).column(0)
            return a.to_numpy() if pa.types.is_integer(a.type) else np.asarray(a.to_pylist(), dtype=object)

        for b in todo:
            name = b["name"]
            if name == "keys":
                with timer(f"block[{split}/{country}] keys"):
                    out = key_blocker(col, n1, lo, bc["keys"]["fields"], bc["keys"]["max_block"])
                    write_parquet(out, block_path(cfg, split, meta, country, "keys"))
                continue
            with timer(f"block[{split}/{country}] {name} ({b['analyzer']} on {b['field']})"):
                space = space_from_cfg(b)
                texts = pq.read_table(path, columns=[b["field"]]).column(0).to_pylist()
                space.fit(texts, n_jobs)
                space.save(space_path(cfg, split, meta, country, name))
                if b in feature_spaces:
                    continue
                top_n, thr = int(b["top_n"]), float(b.get("threshold", 0.0))
                qchunk = int(bc.get("query_chunk", 20_000))
                Q = space.transform(texts[:n1], n_jobs)
                X = space.transform(texts[n1:], n_jobs)
                del texts
                kq = kx = None
                if b.get("partition"):
                    k = col(b["partition"])
                    kq, kx = np.asarray(k[:n1], dtype=object), np.asarray(k[n1:], dtype=object)
                r, c, v, rk = search(Q, kq, X, kx, top_n, thr, n_jobs, qchunk)
                out = pd.DataFrame({"s1": r + lo, "s23": c + lo + n1, "score": v, "rank": rk})
                write_parquet(out, block_path(cfg, split, meta, country, name))
                LOG.info(f"    {name}: {len(out):,} pairs ({len(out) / max(n1, 1):.1f} per S1)")
                rev_n = int(b.get("rev_top_n", 0))
                if rev_n:
                    r, c, v, rk = search(X, kx, Q, kq, rev_n, thr, n_jobs, qchunk)
                    out = pd.DataFrame({"s1": c + lo, "s23": r + lo + n1, "score": v, "rank": rk})
                    write_parquet(out, block_path(cfg, split, meta, country, name + "_rev"))
                    LOG.info(f"    {name}_rev: {len(out):,} pairs ({len(out) / max(n1, 1):.1f} per S1)")
                del Q, X


def blocker_names(cfg):
    names = [n for b in cfg["blocking"]["tfidf"] for n in ([b["name"]] + ([b["name"] + "_rev"] if b.get("rev_top_n") else []))]
    names += ["keys"]
    if cfg.get("embeddings", {}).get("enabled", False):
        names.append("emb")
    return names
