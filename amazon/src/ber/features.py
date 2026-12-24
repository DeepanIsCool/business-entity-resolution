"""Stage 3 - pair features, computed chunk by chunk."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.process import cpdist

from . import data
from .blocking import blocker_names, space_path
from .config import emb_enabled, work
from .prune import prune_features
from .utils import LOG, read_parquet, timer, write_parquet
from .vectorize import TfidfSpace, rowwise_dot, word_pair_features

REC_COLS = ["src", "name_norm", "name_core", "name_nolegal", "name_legal", "name_acr", "name_skel",
            "name_nums", "name_nonlatin", "name_domain", "name_url", "name_nospace", "name_alias",
            "addr_core", "addr_state", "addr_geo", "addr_postal",
            "addr_nums", "addr_hnum", "addr_empty", "nameaddr",
            "freq_core", "freq_core_s1", "freq_addrkey"]

CHAR_SPACES = {"name": "name_norm", "skel": "name_skel", "addr": "addr_core", "nameaddr": "nameaddr"}
WORD_SPACES = {"w_name": "name_norm", "w_addr": "addr_core"}

NEW_FEATURES = [
    "n_ratio", "n_partial", "n_tsort", "n_tset", "nl_ratio", "nc_jw", "nc_lev", "nsk_ratio",
    "n_cos_char", "n_cos_skel", "n_cos_word", "n_max_idf", "n_wjacc", "n_acr_match",
    "n_legal_both", "n_legal_eq", "n_nums_eq", "n_len_ratio", "n_domain_any", "n_nonlatin_any",
    "f_core_q", "f_core_x", "f_core_s1_x", "f_addrkey_x",
    "a_ratio", "a_partial", "a_tsort", "a_tset", "a_cos_char", "a_cos_word", "a_max_idf", "a_wjacc",
    "n_url_jw", "n_url_contain", "n_nospace_jw", "n_alias_best", "n_add_cnt", "n_rem_cnt", "h_logdiff", "h_rel",
    "a_postal_eq", "a_postal_pre", "a_nums_jacc", "a_nums_sub", "a_state_eq", "a_geo_jacc",
    "a_empty_q", "a_empty_x", "na_cos",
    "cons_name_top", "cons_addr_top", "cons_same_hnum", "is_s3",
]
CTX_FEATURES = ["prune_score", "ctx_rank", "ctx_n", "ctx_margin", "ctx_n_hi", "ctx_rev_rank",
                "ctx_rev_n", "ctx_rev_margin", "ctx_recip"]

MONOTONE_UP = {
    "n_ratio", "n_partial", "n_tsort", "n_tset", "nl_ratio", "nc_jw", "nc_lev", "nsk_ratio",
    "n_cos_char", "n_cos_skel", "n_cos_word", "n_wjacc", "a_ratio", "a_tsort", "a_tset",
    "a_cos_char", "a_cos_word", "a_wjacc", "na_cos", "emb_cos", "prune_score", "n_url_jw", "n_nospace_jw",
    "c_name_tset", "c_name_ratio", "c_addr_tset", "c_addr_ratio",
}


def feature_columns(cfg):
    cols = prune_features(cfg) + CTX_FEATURES + NEW_FEATURES
    if emb_enabled(cfg):
        cols.append("emb_cos")
    return cols


def monotone_vector(cols):
    return [1 if c in MONOTONE_UP or c.startswith("sc_") else 0 for c in cols]


class CountryData:
    """Records of one country held as compact Arrow columns; strings are materialised as Python objects only for the rows of the chunk being processed, one column at a time."""

    def __init__(self, cfg, split, meta, country):
        cm = meta["countries"][country]
        self.lo = cm["lo"]
        rec_cols = [c for c in REC_COLS if c not in data.FREQ_COLS]
        t = pq.read_table(data.country_path(cfg, split, meta, country), columns=rec_cols)
        self.r = {}
        for c in rec_cols:
            a = t.column(c).combine_chunks()
            self.r[c] = a if pa.types.is_string(a.type) or pa.types.is_large_string(a.type) \
                else a.to_numpy(zero_copy_only=False)
        del t
        fq = data.load_country(cfg, split, meta, country, columns=list(data.FREQ_COLS))
        for c in data.FREQ_COLS:
            self.r[c] = fq[c].to_numpy()
        self.space_files = {n: space_path(cfg, split, meta, country, n)
                            for n in list(CHAR_SPACES) + list(WORD_SPACES)}
        self.emb = None
        if emb_enabled(cfg):
            self.emb = np.load(work(cfg, split, "emb", f"{cm['file']}.npy"), mmap_mode="r")

    def get(self, col, idx):
        a = self.r[col]
        if isinstance(a, np.ndarray):
            return a[idx]
        return a.take(pa.array(np.asarray(idx, dtype=np.int64))).to_numpy(zero_copy_only=False)


def space_features(cd, i, j, n_jobs):
    """TF-IDF / embedding similarities for many pairs at once (local row indices i, j)."""
    uniq = np.unique(np.concatenate([i, j]))
    ia, ib = np.searchsorted(uniq, i), np.searchsorted(uniq, j)
    out = {}
    names = {"name": "n_cos_char", "skel": "n_cos_skel", "addr": "a_cos_char", "nameaddr": "na_cos"}
    for sp_name, col in CHAR_SPACES.items():
        space = TfidfSpace.load(cd.space_files[sp_name])
        M = space.transform(cd.get(col, uniq).tolist(), n_jobs)
        out[names[sp_name]] = rowwise_dot(M, ia, M, ib)
        del M
    for sp_name, col in WORD_SPACES.items():
        space = TfidfSpace.load(cd.space_files[sp_name])
        W = space.transform(cd.get(col, uniq).tolist(), n_jobs, l2=False)
        pre = "n" if sp_name == "w_name" else "a"
        out[f"{pre}_cos_word"], out[f"{pre}_max_idf"], out[f"{pre}_wjacc"] = word_pair_features(W, ia, ib)
        del W
    if cd.emb is not None:
        e = np.empty(len(i), np.float32)
        for s in range(0, len(i), 1_000_000):
            e[s:s + 1_000_000] = np.einsum("ij,ij->i", cd.emb[i[s:s + 1_000_000]].astype(np.float32),
                                           cd.emb[j[s:s + 1_000_000]].astype(np.float32))
        out["emb_cos"] = e
    return out


def iter_country_features(cfg, split, meta, country, files, n_jobs):
    """Yield (file, features DataFrame) for the given prune-stage pair files of one country."""
    if not files:
        return
    cd = CountryData(cfg, split, meta, country)
    ids = [read_parquet(f, ["s1", "s23"]) for f in files]
    s1 = np.concatenate([d["s1"].values for d in ids]) - cd.lo
    s23 = np.concatenate([d["s23"].values for d in ids]) - cd.lo
    sizes = [len(d) for d in ids]
    del ids
    with timer(f"space similarities [{split}/{country}] {len(s1):,} pairs"):
        sims = space_features(cd, s1, s23, n_jobs)
    del s1, s23
    off = 0
    for f, n in zip(files, sizes):
        part = {k: v[off:off + n] for k, v in sims.items()}
        off += n
        with timer(f"features[{split}] {f.name}"):
            yield f, compute_features(read_parquet(f), cd, n_jobs, part)
    del cd, sims


def _cp(a, b, scorer, n_jobs):
    return (cpdist(a, b, scorer=scorer, workers=n_jobs, dtype=np.float32) / 100.0).astype(np.float32)


def _cp_norm(a, b, scorer, n_jobs):
    return cpdist(a, b, scorer=scorer, workers=n_jobs, dtype=np.float32).astype(np.float32)


def _nan_if_empty(v, a, b):
    empty = np.array([not x or not y for x, y in zip(a, b)])
    v = v.astype(np.float32)
    v[empty] = np.nan
    return v


def _set_feats(a_list, b_list):
    jac = np.full(len(a_list), np.nan, np.float32)
    sub = np.full(len(a_list), np.nan, np.float32)
    for k, (a, b) in enumerate(zip(a_list, b_list)):
        if a and b:
            sa, sb = set(a.split()), set(b.split())
            jac[k] = len(sa & sb) / len(sa | sb)
            sub[k] = float(sa <= sb or sb <= sa)
    return jac, sub


def _eq_or_nan(a, b):
    out = np.full(len(a), np.nan, np.float32)
    ok = np.array([bool(x) and bool(y) for x, y in zip(a, b)], bool)
    out[ok] = (a[ok] == b[ok]).astype(np.float32)
    return out


def compute_features(pairs, cd, n_jobs, sims):
    """Prune-stage pairs + precomputed similarities -> pairs with NEW_FEATURES."""
    P = pairs.reset_index(drop=True)
    i = P["s1"].values - cd.lo
    j = P["s23"].values - cd.lo
    g = cd.get
    f = dict(sims)

    nql, nxl = g("name_norm", i).tolist(), g("name_norm", j).tolist()
    f["n_ratio"] = _cp(nql, nxl, fuzz.ratio, n_jobs)
    f["n_partial"] = _cp(nql, nxl, fuzz.partial_ratio, n_jobs)
    f["n_tsort"] = _cp(nql, nxl, fuzz.token_sort_ratio, n_jobs)
    f["n_tset"] = _cp(nql, nxl, fuzz.token_set_ratio, n_jobs)
    del nql
    lq, lx = g("name_nolegal", i), g("name_nolegal", j)
    f["nl_ratio"] = _cp(lq.tolist(), lx.tolist(), fuzz.ratio, n_jobs)
    aq, ax = g("name_acr", i), g("name_acr", j)
    f["n_acr_match"] = np.array([(a != "" and a == y.replace(" ", "")) or (b != "" and b == x.replace(" ", ""))
                                 for a, b, x, y in zip(aq, ax, lq, lx)], np.float32)
    del aq, ax, lq, lx
    cql, cxl = g("name_core", i).tolist(), g("name_core", j).tolist()
    f["nc_jw"] = _cp_norm(cql, cxl, JaroWinkler.normalized_similarity, n_jobs)
    f["nc_lev"] = _cp_norm(cql, cxl, Levenshtein.normalized_similarity, n_jobs)
    lenq = np.fromiter((len(s) for s in cql), np.float32, len(cql))
    lenx = np.fromiter((len(s) for s in cxl), np.float32, len(cxl))
    f["n_len_ratio"] = (np.minimum(lenq, lenx) / np.maximum(np.maximum(lenq, lenx), 1.0)).astype(np.float32)
    del cql, cxl
    f["nsk_ratio"] = _cp(g("name_skel", i).tolist(), g("name_skel", j).tolist(), fuzz.ratio, n_jobs)
    gq, gx = g("name_legal", i), g("name_legal", j)
    f["n_legal_both"] = np.array([bool(a) and bool(b) for a, b in zip(gq, gx)], np.float32)
    f["n_legal_eq"] = _eq_or_nan(gq, gx)
    f["n_nums_eq"] = _eq_or_nan(g("name_nums", i), g("name_nums", j))
    f["n_domain_any"] = (g("name_domain", i).astype(bool) | g("name_domain", j).astype(bool)).astype(np.float32)
    f["n_nonlatin_any"] = (g("name_nonlatin", i).astype(bool) | g("name_nonlatin", j).astype(bool)).astype(np.float32)
    uq, ux = g("name_url", i), g("name_url", j)
    sq, sx = g("name_nospace", i), g("name_nospace", j)
    has_u = np.array([bool(a) or bool(b) for a, b in zip(uq, ux)])
    ua = np.array([a or b for a, b in zip(uq, sq)], dtype=object)
    ub = np.array([a or b for a, b in zip(ux, sx)], dtype=object)
    f["n_url_jw"] = np.where(has_u, _cp_norm(ua.tolist(), ub.tolist(), JaroWinkler.normalized_similarity, n_jobs),
                             np.nan).astype(np.float32)
    f["n_url_contain"] = np.array([float(bool(a) and bool(b) and (a in b or b in a)) if h else np.nan
                                   for a, b, h in zip(ua, ub, has_u)], np.float32)
    f["n_nospace_jw"] = _nan_if_empty(_cp_norm(sq.tolist(), sx.tolist(), JaroWinkler.normalized_similarity, n_jobs),
                                      sq, sx)
    del uq, ux, sq, sx, ua, ub
    aq_, ax_ = g("name_alias", i), g("name_alias", j)
    cq_, cx_ = g("name_core", i), g("name_core", j)
    has_a = np.array([bool(a) or bool(b) for a, b in zip(aq_, ax_)])
    if has_a.any():
        k = np.flatnonzero(has_a)
        v1 = _cp(cq_[k].tolist(), ax_[k].tolist(), fuzz.token_set_ratio, n_jobs)
        v2 = _cp(aq_[k].tolist(), cx_[k].tolist(), fuzz.token_set_ratio, n_jobs)
        e1 = np.array([not b for b in ax_[k]]); e2 = np.array([not a for a in aq_[k]])
        v1[e1], v2[e2] = 0.0, 0.0
        ab = np.full(len(i), np.nan, np.float32)
        ab[k] = np.maximum(v1, v2)
        f["n_alias_best"] = ab
    else:
        f["n_alias_best"] = np.full(len(i), np.nan, np.float32)
    del aq_, ax_, cq_, cx_
    f["f_core_q"] = np.log1p(g("freq_core", i).astype(np.float32))
    f["f_core_x"] = np.log1p(g("freq_core", j).astype(np.float32))
    f["f_core_s1_x"] = np.log1p(g("freq_core_s1", j).astype(np.float32))
    f["f_addrkey_x"] = np.log1p(g("freq_addrkey", j).astype(np.float32))

    adql, adxl = g("addr_core", i).tolist(), g("addr_core", j).tolist()
    f["a_ratio"] = _nan_if_empty(_cp(adql, adxl, fuzz.ratio, n_jobs), adql, adxl)
    f["a_partial"] = _nan_if_empty(_cp(adql, adxl, fuzz.partial_ratio, n_jobs), adql, adxl)
    f["a_tsort"] = _nan_if_empty(_cp(adql, adxl, fuzz.token_sort_ratio, n_jobs), adql, adxl)
    f["a_tset"] = _nan_if_empty(_cp(adql, adxl, fuzz.token_set_ratio, n_jobs), adql, adxl)
    del adql
    pq_, px_ = g("addr_postal", i), g("addr_postal", j)
    f["a_postal_eq"] = _eq_or_nan(pq_, px_)
    f["a_postal_pre"] = _eq_or_nan(np.array([s[:3] for s in pq_], object), np.array([s[:3] for s in px_], object))
    del pq_, px_
    f["a_nums_jacc"], f["a_nums_sub"] = _set_feats(g("addr_nums", i), g("addr_nums", j))
    f["a_state_eq"] = _eq_or_nan(g("addr_state", i), g("addr_state", j))
    gq_, gx_ = g("addr_geo", i), g("addr_geo", j)
    f["a_geo_jacc"] = np.array([len(set(a.split("|")) & set(b.split("|"))) / len(set(a.split("|")) | set(b.split("|")))
                                if a and b else np.nan for a, b in zip(gq_, gx_)], np.float32)
    del gq_, gx_
    f["a_empty_q"] = g("addr_empty", i).astype(np.float32)
    f["a_empty_x"] = g("addr_empty", j).astype(np.float32)

    s1 = P["s1"].values
    rk = P["ctx_rank"].values
    top = pd.Series(P["s23"].values[rk == 0], index=s1[rk == 0])
    sec = pd.Series(P["s23"].values[rk == 1], index=s1[rk == 1])
    top = top[~top.index.duplicated()]
    sec = sec[~sec.index.duplicated()]
    other = np.where(rk == 0, sec.reindex(s1).values, top.reindex(s1).values)
    has = ~pd.isna(other)
    oth = np.where(has, other, P["s23"].values).astype(np.int64) - cd.lo
    cn = _cp(nxl, g("name_norm", oth).tolist(), fuzz.token_set_ratio, n_jobs)
    ca = _cp(adxl, g("addr_core", oth).tolist(), fuzz.token_set_ratio, n_jobs)
    cn[~has], ca[~has] = np.nan, np.nan
    f["cons_name_top"], f["cons_addr_top"] = cn, ca
    del nxl, adxl
    hx = g("addr_hnum", j)
    grp = pd.DataFrame({"s1": s1, "h": hx})
    cnt = grp.groupby(["s1", "h"])["h"].transform("size").values - 1
    f["cons_same_hnum"] = np.where(hx >= 0, cnt, np.nan).astype(np.float32)
    f["is_s3"] = (g("src", j) == 3).astype(np.float32)

    hq, hx = g("addr_hnum", i).astype(np.int64), g("addr_hnum", j).astype(np.int64)
    miss = (hq < 0) | (hx < 0)
    d = np.abs(hq - hx)
    sub = np.fromiter((a in b or b in a for a, b in zip(hq.astype(str), hx.astype(str))), bool, len(hq))
    rel = np.select([d == 0, sub, d <= 2, d <= 30], [0, 1, 2, 3], 4).astype(np.float32)
    rel[miss] = np.nan
    f["h_rel"] = rel
    f["h_logdiff"] = np.where(miss, np.nan, np.log1p(d)).astype(np.float32)
    nq, nx = g("name_norm", i), g("name_norm", j)
    add = np.empty(len(i), np.float32); rem = np.empty(len(i), np.float32)
    for k, (a, b) in enumerate(zip(nq, nx)):
        A, B = set(a.split()), set(b.split())
        add[k], rem[k] = len(B - A), len(A - B)
    f["n_add_cnt"], f["n_rem_cnt"] = add, rem
    return pd.concat([P, pd.DataFrame(f)], axis=1)


def feats_dir(cfg, split):
    return work(cfg, split, "feats")


def run_features(cfg, force=False):
    """Pair features for the training sample (role = model)."""
    split = "train"
    meta = data.load_meta(cfg, split)
    pdir, fdir = work(cfg, split, "pairs"), feats_dir(cfg, split)
    n_jobs = cfg["runtime"]["n_jobs"]
    for country, cm in meta["countries"].items():
        files = sorted(pdir.glob(f"{cm['file']}__*.parquet"))
        todo = [p for p in files if force or not (fdir / p.name).exists()]
        for p, out in iter_country_features(cfg, split, meta, country, todo, n_jobs):
            write_parquet(out, fdir / p.name)
    LOG.info("features finished")


def load_features(cfg, split="train"):
    files = sorted(feats_dir(cfg, split).glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no feature files - run the `features` stage first")
    return pd.concat([read_parquet(f) for f in files], ignore_index=True)
