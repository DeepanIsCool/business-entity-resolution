"""Stage 2 (GPU) - multilingual cross-encoder and stacker."""
import math
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from . import data
from . import lexicons as L
from .config import work
from .utils import LOG, group_context, read_parquet, save_json, load_json, timer, write_parquet

STACK_FEATURES = ["s_logit", "ce", "ce_scored", "ce_rank", "ce_rev_margin", "prune_score", "ctx_rank",
                  "ctx_rev_margin", "cons_name_top", "cons_addr_top", "f_core_q", "a_empty_q",
                  "sib_n", "sib_name", "sib_addr"]
STACK_MONOTONE = {"s_logit": 1, "ce": 1}


def load_texts(cfg, split):
    """rid -> 'name ; address' raw text (placeholder addresses become empty)."""
    meta = data.load_meta(cfg, split)
    out = np.empty(meta["n"], dtype=object)
    for country in meta["countries"]:
        df = data.load_country(cfg, split, meta, country, columns=["rid", "name_raw", "addr_raw", "addr_empty"])
        addr = np.where(df["addr_empty"].values, "", df["addr_raw"].values)
        out[df["rid"].values] = [f"{n} ; {a}" for n, a in zip(df["name_raw"].values, addr)]
    return out


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def _batches(tok, a, b, max_len, bs, sort=True):
    """Tokenise once, then yield (index, padded batch) in length-sorted order (much faster)."""
    enc = tok(list(a), list(b), truncation="longest_first", max_length=max_len)
    ids = enc["input_ids"]
    order = np.argsort([len(x) for x in ids], kind="stable") if sort else np.arange(len(ids))
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        feats = [{k: enc[k][i] for k in enc.keys()} for i in idx]
        yield idx, tok.pad(feats, return_tensors="pt")


def attach_sibling(pairs, full, score="prune_score"):
    """ComEM-style record interaction (its 'select' strategy)."""
    f = full[["s1", "s23", score]].sort_values(["s1", score], ascending=[True, False], kind="stable")
    r = f.groupby("s1", sort=False).cumcount().values
    top1 = pd.Series(f["s23"].values[r == 0], index=f["s1"].values[r == 0])
    top2 = pd.Series(f["s23"].values[r == 1], index=f["s1"].values[r == 1])
    t1 = top1.reindex(pairs["s1"].values).values
    t2 = top2.reindex(pairs["s1"].values).values
    sib = np.where(t1 == pairs["s23"].values, t2, t1)
    return np.where(pd.isna(sib), -1, sib).astype(np.int64)


def with_sibling(texts, s23, sib):
    b = texts[s23]
    return np.array([x if j < 0 else f"{x} || {texts[j]}" for x, j in zip(b, sib)], dtype=object)


def build_train_set(cfg):
    xc = cfg["xenc"]
    files = sorted(work(cfg, "train", "g1_cands").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no G1 candidates - rerun `prune --split train`")
    c = pd.concat([read_parquet(f) for f in files], ignore_index=True)
    rng = np.random.default_rng(cfg["runtime"]["seed"] + 7)
    s1 = np.unique(c["s1"].values)
    s1 = rng.choice(s1, min(int(xc["train_s1"]), len(s1)), replace=False)
    c = c[np.isin(c["s1"].values, s1)]
    if xc.get("sibling"):
        c = c.assign(sib=attach_sibling(c, c))
    ps = c["prune_score"].values
    hard = (ps >= xc["band"][0]) & (ps <= xc["band"][1])
    easy = rng.random(len(c)) < float(xc["easy_frac"])
    c = c[hard | easy].reset_index(drop=True)
    if len(c) > int(xc["max_train_pairs"]):
        c = c.iloc[rng.choice(len(c), int(xc["max_train_pairs"]), replace=False)].reset_index(drop=True)
    LOG.info(f"  cross-encoder train set: {len(c):,} pairs from {len(s1):,} G1 S1, positives {c['label'].mean():.3f}")
    return c.sample(frac=1.0, random_state=cfg["runtime"]["seed"]).reset_index(drop=True)


def _noisy(name, addr, lx, rng):
    """One noisy variant of a clean S1 record using the noise operators of the data description, driven by lexicons mined for that country (legal forms, street abbreviations, region spellings)."""
    toks = name.split()
    gen = [t for t in toks if L.clean(t) in lx["generic"]]
    r = rng.random
    if gen and r() < 0.3:
        g = gen[0]
        toks = [t for t in toks if t != g]
        if r() < 0.6:
            toks = [g] + toks if r() < 0.5 else toks + [g]
    if len(toks) > 1 and r() < 0.15:
        i = rng.integers(len(toks))
        toks[i] = ("[%s]" if r() < 0.5 else "(%s)") % toks[i]
    if len(toks) > 1 and r() < 0.1:
        i = rng.integers(len(toks))
        toks.insert(i, toks[i])
    if r() < 0.35:
        i = rng.integers(len(toks))
        w = list(toks[i])
        if len(w) > 3:
            j = rng.integers(1, len(w) - 1)
            op = rng.integers(4)
            if op == 0:
                del w[j]
            elif op == 1:
                w[j], w[j + 1] = w[j + 1], w[j]
            elif op == 2:
                w[j] = "0" if w[j].lower() == "o" else ("5" if w[j].lower() == "s" else w[j - 1])
            else:
                w.insert(j, w[j])
            toks[i] = "".join(w)
    name = " ".join(toks)
    if r() < 0.3:
        name = L.anyascii(name) if r() < 0.5 else name
    if r() < 0.35:
        name = name.upper()
    if r() < 0.04:
        core = "".join(L.clean(t) for t in name.split() if L.clean(t) not in lx["generic"])
        name = (core or L.clean(name).replace(" ", "")) + ".com"
    comps = [c.strip() for c in addr.split(",") if c.strip()]
    out = []
    for c in comps:
        cl = L.clean(c)
        if cl in lx["region_variants"] and r() < 0.6:
            if r() < 0.3:
                continue
            c = str(rng.choice(lx["region_variants"][cl]))
        words = c.split()
        for k, w in enumerate(words):
            v = lx["abbr"].get(L.clean(w))
            if v and r() < 0.5:
                words[k] = str(rng.choice(v))
        if words and words[0].isdigit() and r() < 0.15:
            words[0] = words[0].zfill(4) if r() < 0.5 else "NO " + words[0]
        out.append(" ".join(words))
    if len(out) > 1 and r() < 0.4:
        k = rng.integers(1, len(out))
        out = out[k:] + out[:k]
    if len(out) > 2 and r() < 0.15:
        del out[rng.integers(len(out))]
    addr = ", ".join(out)
    if r() < 0.5:
        addr = addr.upper()
    if r() < 0.03:
        addr = ""
    return name, addr


def synthetic_unlabeled(cfg, n_pairs, sibling=False):
    """Self-supervised pairs for countries that have no labels (France)."""
    lex = L.load_lexicon(cfg)
    tr = set(data.load_meta(cfg, "train")["countries"])
    meta = data.load_meta(cfg, "test")
    new = [c for c in meta["countries"] if c not in tr]
    rng = np.random.default_rng(cfg["runtime"]["seed"] + 11)
    A, B, Y = [], [], []
    for c in new:
        cl = lex["countries"].get(c, {})
        abbr, regv = {}, {}
        for v, k in cl.get("addr_alias", {}).items():
            if len(v) < len(k):
                abbr.setdefault(k, []).extend([v, v.upper(), v.upper() + "."])
        for d, rg in cl.get("canon", {}).items():
            regv.setdefault(rg, []).append(d.title())
        lx = {"generic": set(cl.get("generic", [])), "abbr": abbr, "region_variants": regv}
        df = data.load_country(cfg, "test", meta, c, columns=["src", "name_raw", "addr_raw", "addr_geo"])
        df = df[df["src"] == 1].reset_index(drop=True)
        n = min(len(df), n_pairs // (2 * len(new)))
        idx = rng.choice(len(df), n, replace=False)
        grp = df.groupby("addr_geo").indices
        for i in idx:
            nm, ad, g = df.at[i, "name_raw"], df.at[i, "addr_raw"], df.at[i, "addr_geo"]
            a = f"{nm} ; {ad}"
            pn, pa = _noisy(nm, ad, lx, rng)
            sib = ""
            if sibling:
                sn, sa_ = _noisy(nm, ad, lx, rng)
                sib = f" || {sn} ; {sa_}"
            A.append(a), B.append(f"{pn} ; {pa}{sib}"), Y.append(1.0)
            same = grp.get(g, [])
            j = int(rng.choice(same)) if len(same) > 1 else int(rng.integers(len(df)))
            if j == i:
                j = (i + 1) % len(df)
            nn, na = _noisy(df.at[j, "name_raw"], df.at[j, "addr_raw"], lx, rng)
            A.append(a), B.append(f"{nn} ; {na}{sib}"), Y.append(0.0)
        LOG.info(f"  synthetic {c}: {2 * n:,} pairs (e.g. {A[-2]!r} -> {B[-2]!r})")
    return np.array(A, dtype=object), np.array(B, dtype=object), np.array(Y, np.float32)


def run_xenc_train(cfg, force=False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    xc = cfg["xenc"]
    out_dir = work(cfg, "models", "xenc")
    done, lock = out_dir / "DONE", out_dir / "TRAINING"
    if done.exists() and not force:
        LOG.info("xenc_train: model exists (use --force to retrain)")
        return
    if lock.exists() and not force:
        LOG.info("xenc_train: training in progress elsewhere - waiting for it to finish")
        while not done.exists():
            time.sleep(60)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    lock.touch()
    dev = _device()
    tr = build_train_set(cfg)
    texts = load_texts(cfg, "train")
    a, y = texts[tr["s1"].values], tr["label"].values.astype(np.float32)
    b = with_sibling(texts, tr["s23"].values, tr["sib"].values) if xc.get("sibling") else texts[tr["s23"].values]
    del texts
    n_syn = int(float(xc.get("synthetic_frac", 0.1)) * len(y))
    if n_syn:
        sa, sb, sy = synthetic_unlabeled(cfg, n_syn, bool(xc.get("sibling")))
        a, b, y = np.concatenate([a, sa]), np.concatenate([b, sb]), np.concatenate([y, sy])
    tok = AutoTokenizer.from_pretrained(xc["model"], revision=xc.get("revision"))
    model = AutoModelForSequenceClassification.from_pretrained(xc["model"], revision=xc.get("revision"),
                                                               num_labels=1).to(dev)
    model.train()
    bs, L = int(xc["batch_size"]), int(xc["max_len"])
    steps = math.ceil(len(y) / bs)
    opt = torch.optim.AdamW(model.parameters(), lr=float(xc["lr"]), weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    lossf = torch.nn.BCEWithLogitsLoss()
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if dev == "cuda" else None
    t0, run = time.time(), 0.0
    batches = list(_batches(tok, a, b, L, bs))
    rng = np.random.default_rng(cfg["runtime"]["seed"])
    for step, bi in enumerate(rng.permutation(len(batches))):
        idx, enc = batches[bi]
        enc = {k: v.to(dev) for k, v in enc.items()}
        yt = torch.from_numpy(y[idx]).to(dev)
        if amp:
            with torch.autocast(**amp):
                logit = model(**enc).logits.squeeze(-1)
        else:
            logit = model(**enc).logits.squeeze(-1)
        loss = lossf(logit.float(), yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(), sch.step(), opt.zero_grad(set_to_none=True)
        run = 0.98 * run + 0.02 * loss.item() if step else loss.item()
        if step % 500 == 0:
            LOG.info(f"    step {step:,}/{steps:,} loss {run:.4f}  {(time.time() - t0) / 60:.1f} min")
        if step and step % 5000 == 0:
            model.save_pretrained(out_dir), tok.save_pretrained(out_dir)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    done.touch()
    lock.unlink(missing_ok=True)
    LOG.info(f"  cross-encoder saved -> {out_dir} ({(time.time() - t0) / 60:.1f} min)")


def pairs_to_score(cfg, split):
    xc = cfg["xenc"]
    cols = ["s1", "s23", "p", "ctx_rank", "prune_score"]
    if split == "train":
        df = read_parquet(work(cfg, "train", "oof.parquet"), cols)
    else:
        files = sorted(work(cfg, split, "preds").glob("*.parquet"))
        df = pd.concat([read_parquet(f, cols) for f in files], ignore_index=True)
    lo, hi = xc["score_band"]
    m = (df["p"].values >= lo) & (df["p"].values <= hi) & (df["ctx_rank"].values < int(xc["max_rank"]))
    out = df.loc[m, ["s1", "s23"]].reset_index(drop=True)
    if xc.get("sibling"):
        out["sib"] = attach_sibling(out, df)
    return out, len(df)


def run_xenc_score(cfg, split, force=False):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out = work(cfg, split, "xenc_scores.parquet")
    if out.exists() and not force:
        LOG.info(f"xenc_score[{split}] exists")
        return
    xc = cfg["xenc"]
    pairs, n_all = pairs_to_score(cfg, split)
    LOG.info(f"  xenc_score[{split}]: {len(pairs):,} of {n_all:,} pairs in the uncertain band")
    dev = _device()
    mdir = work(cfg, "models", "xenc")
    if not (mdir / "DONE").exists():
        raise FileNotFoundError(f"{mdir} has no finished cross-encoder - run xenc_train first")
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir, torch_dtype=torch.bfloat16 if dev == "cuda"
                                                               else torch.float32).to(dev).eval()
    texts = load_texts(cfg, split)
    ce = np.empty(len(pairs), np.float32)
    bs, L, chunk = int(xc["infer_batch_size"]), int(xc["max_len"]), 500_000
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, len(pairs), chunk):
            p = pairs.iloc[s:s + chunk]
            a = texts[p["s1"].values]
            b = with_sibling(texts, p["s23"].values, p["sib"].values) if "sib" in p else texts[p["s23"].values]
            for idx, enc in _batches(tok, a, b, L, bs):
                enc = {k: v.to(dev) for k, v in enc.items()}
                ce[s + idx] = model(**enc).logits.squeeze(-1).float().cpu().numpy()
            LOG.info(f"    scored {min(s + chunk, len(pairs)):,}/{len(pairs):,}  {(time.time() - t0) / 60:.1f} min")
    pairs["ce"] = ce
    pairs = pairs[["s1", "s23", "ce"]]
    write_parquet(pairs, out)


def stack_frame(df, raw_col):
    """df: stage-1 rows (+ ce where scored). Adds STACK_FEATURES."""
    p = np.clip(df[raw_col].values.astype(np.float64), 1e-6, 1 - 1e-6)
    df["s_logit"] = np.log(p / (1 - p)).astype(np.float32)
    df["ce_scored"] = df["ce"].notna().astype(np.float32)
    ce = df["ce"].values.astype(np.float32)
    has = ~np.isnan(ce)
    df["ce_rank"] = np.nan
    df["ce_rev_margin"] = np.nan
    if has.any():
        sub = df.loc[has]
        r, _, _ = group_context(sub["s1"].values, ce[has])
        rr, rn, rbo = group_context(sub["s23"].values, ce[has])
        df.loc[has, "ce_rank"] = r.astype(np.float32)
        df.loc[has, "ce_rev_margin"] = np.where(rn > 1, ce[has] - rbo, np.nan).astype(np.float32)
    return df


def collective(df, cfg, split, pcol="p", conf_p=0.9):
    """Similarity of each uncertain candidate to the entity's confident candidates."""
    from rapidfuzz import fuzz
    from rapidfuzz.process import cpdist

    lo, hi = cfg["xenc"]["score_band"]
    p, s1, s23 = df[pcol].values, df["s1"].values, df["s23"].values
    conf = p >= conf_p
    df["sib_n"] = (pd.Series(conf.astype(np.int32)).groupby(s1).transform("sum").values - conf).astype(np.float32)
    df["sib_name"], df["sib_addr"] = np.float32(np.nan), np.float32(np.nan)
    band = (p >= lo) & (p <= hi)
    q = pd.DataFrame({"i": np.flatnonzero(band), "s1": s1[band], "c": s23[band]})
    m = q.merge(pd.DataFrame({"s1": s1[conf], "d": s23[conf]}), on="s1")
    m = m[m["c"].values != m["d"].values]
    if m.empty:
        return df
    meta = data.load_meta(cfg, split)
    need = np.unique(np.concatenate([m["c"].values, m["d"].values]))
    nm, ad = np.empty(meta["n"], object), np.empty(meta["n"], object)
    for country in meta["countries"]:
        r = data.load_country(cfg, split, meta, country, columns=["rid", "name_norm", "addr_core"])
        k = np.isin(r["rid"].values, need)
        nm[r["rid"].values[k]], ad[r["rid"].values[k]] = r["name_norm"].values[k], r["addr_core"].values[k]
    nj = cfg["runtime"]["n_jobs"]
    for col, arr in (("sib_name", nm), ("sib_addr", ad)):
        v = cpdist(arr[m["c"].values].tolist(), arr[m["d"].values].tolist(), scorer=fuzz.token_set_ratio,
                   workers=nj, dtype=np.float32) / 100.0
        best = pd.Series(v).groupby(m["i"].values).max()
        df.loc[df.index[best.index.values], col] = best.values.astype(np.float32)
    LOG.info(f"  collective features: {len(q):,} uncertain pairs, {len(m):,} sibling comparisons")
    return df


TOKEN_FEATURES = ["tn_add_min", "tn_add_mean", "tn_add_n", "tn_add_unk", "tn_rem_min", "tn_rem_mean", "tn_rem_n",
                  "ta_add_min", "ta_add_n", "ta_rem_min", "ta_rem_n"]


def _texts_col(cfg, split, rids, col):
    meta = data.load_meta(cfg, split)
    out = {}
    for c in meta["countries"]:
        r = data.load_country(cfg, split, meta, c, columns=["rid", col])
        r = r[np.isin(r["rid"].values, rids)]
        out.update(zip(r["rid"].values, r[col].values))
    return out


def _alpha(s):
    return {t for t in s.split() if not any(ch.isdigit() for ch in t)}


def run_token_rates(cfg, force=False):
    """Word-level evidence mined from train labels (G1 entities only - never used by stage 1, the stacker or validation)."""
    from collections import Counter
    out = work(cfg, "models", "token_rates.json")
    if out.exists() and not force:
        LOG.info("token_rates: exists")
        return
    files = sorted(work(cfg, "train", "g1_cands").glob("*.parquet"))
    g1 = pd.concat([read_parquet(f) for f in files], ignore_index=True)
    g1 = g1[g1["prune_score"] > 0.01]
    g1 = g1.sample(min(8_000_000, len(g1)), random_state=cfg["runtime"]["seed"])
    rids = np.unique(np.concatenate([g1["s1"].values, g1["s23"].values]))
    nm, ad = _texts_col(cfg, "train", rids, "name_norm"), _texts_col(cfg, "train", rids, "addr_core")
    stats = {k: (Counter(), Counter()) for k in ("n_add", "n_rem", "a_add", "a_rem")}
    for a, b, y in zip(g1["s1"].values.tolist(), g1["s23"].values.tolist(), g1["label"].values.astype(int).tolist()):
        for key, A, B in (("n", set(nm[a].split()), set(nm[b].split())), ("a", _alpha(ad[a]), _alpha(ad[b]))):
            for t in B - A:
                stats[key + "_add"][0][t] += 1
                stats[key + "_add"][1][t] += y
            for t in A - B:
                stats[key + "_rem"][0][t] += 1
                stats[key + "_rem"][1][t] += y
    res = {k: {t: round((pos[t] + 1) / (n + 2), 5) for t, n in seen.items() if n >= 30}
           for k, (seen, pos) in stats.items()}
    save_json(res, out)
    LOG.info("  token_rates: " + ", ".join(f"{k}={len(v):,}" for k, v in res.items()))


def token_features(df, cfg, split, pcol="p", lo=0.001):
    """Min / mean true-rate of added and removed words (names, addresses) for plausible pairs."""
    rates = load_json(work(cfg, "models", "token_rates.json"))
    for c in TOKEN_FEATURES:
        df[c] = np.float32(np.nan)
    idx = np.flatnonzero(df[pcol].values >= lo)
    s1, s23 = df["s1"].values[idx], df["s23"].values[idx]
    rids = np.unique(np.concatenate([s1, s23]))
    nm, ad = _texts_col(cfg, split, rids, "name_norm"), _texts_col(cfg, split, rids, "addr_core")
    F = np.full((len(idx), len(TOKEN_FEATURES)), np.nan, np.float32)
    rn_add, rn_rem, ra_add, ra_rem = rates["n_add"], rates["n_rem"], rates["a_add"], rates["a_rem"]
    for k, (a, b) in enumerate(zip(s1.tolist(), s23.tolist())):
        A, B = set(nm[a].split()), set(nm[b].split())
        add, rem = B - A, A - B
        ra = [rn_add[t] for t in add if t in rn_add]
        rr = [rn_rem[t] for t in rem if t in rn_rem]
        AA, BB = _alpha(ad[a]), _alpha(ad[b])
        aa = [ra_add[t] for t in BB - AA if t in ra_add]
        ar = [ra_rem[t] for t in AA - BB if t in ra_rem]
        F[k] = (min(ra) if ra else np.nan, sum(ra) / len(ra) if ra else np.nan, len(add), len(add) - len(ra),
                min(rr) if rr else np.nan, sum(rr) / len(rr) if rr else np.nan, len(rem),
                min(aa) if aa else np.nan, len(BB - AA), min(ar) if ar else np.nan, len(AA - BB))
    for j, c in enumerate(TOKEN_FEATURES):
        v = df[c].values.copy()
        v[idx] = F[:, j]
        df[c] = v
    LOG.info(f"  token features on {len(idx):,} plausible pairs")
    return df


def stack_cols(cfg):
    """Stacker inputs: summary features, extra cross-encoder scores, optionally every stage-1 feature."""
    from .features import feature_columns
    cols = list(STACK_FEATURES) + list((cfg["xenc"].get("extra_ce") or {}).keys())
    if cfg["xenc"].get("token_feats"):
        cols += TOKEN_FEATURES
    if cfg["xenc"].get("stack_full"):
        cols += [c for c in feature_columns(cfg) if c not in cols]
    return cols


def add_extra_ce(df, cfg, split):
    for name, tmpl in (cfg["xenc"].get("extra_ce") or {}).items():
        e = read_parquet(tmpl.format(split=split)).rename(columns={"ce": name})
        df = df.merge(e[["s1", "s23", name]], on=["s1", "s23"], how="left")
    return df


def add_full_features(df, cfg, split):
    """Merge every stage-1 pair feature (train: feats/, test: feats_full/) for xenc.stack_full."""
    if not cfg["xenc"].get("stack_full"):
        return df
    d = work(cfg, split, "feats" if split == "train" else "feats_full")
    files = sorted(d.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no stage-1 feature files in {d}")
    cols = [c for c in stack_cols(cfg) if c not in df.columns and c not in STACK_FEATURES]
    f = pd.concat([read_parquet(x, ["s1", "s23"] + cols) for x in files], ignore_index=True)
    return df.merge(f, on=["s1", "s23"], how="left")


def _stack_params(cfg, cols=None):
    cols = cols or STACK_FEATURES
    return {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200,
            "feature_fraction": 0.9, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1,
            "num_threads": cfg["runtime"]["n_jobs"], "seed": cfg["runtime"]["seed"],
            "monotone_constraints": [STACK_MONOTONE.get(f, 0) for f in cols],
            "monotone_constraints_method": "advanced"}


def run_stack(cfg):
    from .train import fold_of, g2_g3_split, run_hasmatch_and_tune

    val = read_parquet(work(cfg, "train", "oof.parquet"))
    ce = read_parquet(work(cfg, "train", "xenc_scores.parquet"))
    val = val.merge(ce, on=["s1", "s23"], how="left")
    val = stack_frame(val, "oof")
    val = collective(val, cfg, "train")
    val = add_extra_ce(val, cfg, "train")
    val = add_full_features(val, cfg, "train")
    if cfg["xenc"].get("token_feats"):
        val = token_features(val, cfg, "train", pcol="p")
    cols = stack_cols(cfg)
    LOG.info(f"  stacker features: {len(cols)}")
    roles = read_parquet(work(cfg, "train", "roles.parquet"))
    g2, g3 = g2_g3_split(cfg, np.sort(roles.loc[roles["role"] == 2, "s1"].values))
    in2 = np.isin(val["s1"].values, g2)
    X, y = val[cols].astype(np.float32), val["label"].values
    params, rounds = _stack_params(cfg, cols), int(cfg["xenc"].get("stack_rounds", 600))
    folds = fold_of(val["s1"].values[in2], 5, cfg["runtime"]["seed"] + 3)
    raw = np.zeros(len(val), np.float32)
    X2, y2 = X[in2], y[in2]
    oof2 = np.zeros(in2.sum(), np.float32)
    with timer("stacker 5-fold on G2"):
        for k in range(5):
            m = lgb.train(params, lgb.Dataset(X2[folds != k], label=y2[folds != k]), num_boost_round=rounds)
            oof2[folds == k] = m.predict(X2[folds == k])
        full = lgb.train(params, lgb.Dataset(X2, label=y2), num_boost_round=rounds)
    raw[in2] = oof2
    raw[~in2] = full.predict(X[~in2])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof2, y2)
    full.save_model(str(work(cfg, "models", "stacker.txt")))
    with open(work(cfg, "models", "stacker_iso.pkl"), "wb") as f:
        pickle.dump(iso, f)
    for name in ("decoder.json", "hasmatch.txt"):
        src = work(cfg, "models", name)
        if src.exists() and not work(cfg, "models", "stage1_" + name).exists():
            src.rename(work(cfg, "models", "stage1_" + name))
    rep = work(cfg, "reports", "validation.json")
    if rep.exists() and not work(cfg, "reports", "validation_stage1.json").exists():
        rep.rename(work(cfg, "reports", "validation_stage1.json"))
    val["oof"], val["p"] = raw, iso.predict(raw).astype(np.float32)
    write_parquet(val[["s1", "s23", "label", "oof", "p"]], work(cfg, "train", "stack_oof.parquet"))
    run_hasmatch_and_tune(cfg, val)
    s1_rep = load_json(work(cfg, "reports", "validation_stage1.json"))["G3_holdout"]["macro_f05"]
    st_rep = load_json(work(cfg, "reports", "validation.json"))["G3_holdout"]["macro_f05"]
    use = st_rep >= s1_rep + float(cfg["xenc"].get("min_gain", 0.0005))
    save_json({"use_stacker": bool(use), "g3_stage1": s1_rep, "g3_stacked": st_rep, "cols": cols},
              work(cfg, "models", "stack.json"))
    LOG.info(f"  G3 stage-1 {s1_rep:.5f} -> stacked {st_rep:.5f}  => use_stacker={use}")
    if not use:
        for name in ("decoder.json", "hasmatch.txt"):
            if work(cfg, "models", "stage1_" + name).exists():
                work(cfg, "models", "stage1_" + name).replace(work(cfg, "models", name))


def apply_stacker(cfg, preds, split):
    """Test-time: stacked + calibrated probability in column p (when the stacker won on G3)."""
    flag = work(cfg, "models", "stack.json")
    if not flag.exists() or not load_json(flag)["use_stacker"]:
        return preds
    cols = load_json(flag).get("cols", STACK_FEATURES)
    ce = read_parquet(work(cfg, split, "xenc_scores.parquet"))
    preds = preds.merge(ce, on=["s1", "s23"], how="left")
    preds = stack_frame(preds, "p_raw")
    preds = collective(preds.reset_index(drop=True), cfg, split)
    preds = add_extra_ce(preds, cfg, split)
    preds = add_full_features(preds, cfg, split)
    if cfg["xenc"].get("token_feats"):
        preds = token_features(preds, cfg, split, pcol="p")
    model = lgb.Booster(model_file=str(work(cfg, "models", "stacker.txt")))
    with open(work(cfg, "models", "stacker_iso.pkl"), "rb") as f:
        iso = pickle.load(f)
    raw = model.predict(preds[cols].astype(np.float32), num_threads=cfg["runtime"]["n_jobs"])
    preds["p"] = iso.predict(raw).astype(np.float32)
    LOG.info(f"  stacker applied to {len(preds):,} pairs ({int(preds['ce_scored'].sum()):,} cross-encoder scored)")
    return preds
