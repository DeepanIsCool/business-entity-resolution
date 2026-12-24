"""Stage 0 - normalisation of names and addresses into parallel views."""
import os
import re
from collections import defaultdict

import jellyfish
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import Parallel, delayed

from . import lexicons as L
from .config import work
from .utils import LOG

_DIGITS = re.compile(r"\d+")
_VOWELS = re.compile(r"[aeiou]")
_ANUSVARA = re.compile(r"(?<=.)m(?=[^aeioubpm\d])")
_DOUBLE = re.compile(r"(.)\1+")
_SKEL_MULTI = [("ph", "f"), ("sh", "s"), ("kh", "k"), ("gh", "g"), ("bh", "b"), ("dh", "d"),
               ("th", "t"), ("ch", "c"), ("ck", "k")]
_SKEL_TRANS = str.maketrans("wzqcxy", "vjkksi")

FIELDS_STR = ["name_norm", "name_legal", "name_nolegal", "name_core", "name_sorted", "name_acr",
              "name_skel", "name_skel_sorted", "name_phon", "name_nums", "name_url", "name_nospace",
              "name_urlkey", "name_alias", "addr_core", "addr_state", "addr_geo", "addr_hcity", "addr_postal",
              "addr_nums", "addr_key"]
FIELDS_BOOL = ["name_nonlatin", "name_domain", "addr_nonlatin", "addr_empty"]


def skeleton(tok):
    """Consonant skeleton robust to transliteration vowel loss: bakery/bekri -> bkr."""
    if not tok or tok.isdigit():
        return tok
    for a, b in _SKEL_MULTI:
        tok = tok.replace(a, b)
    tok = tok.translate(_SKEL_TRANS)
    tok = tok[0] + _VOWELS.sub("", tok[1:])
    tok = _ANUSVARA.sub("n", tok)
    return _DOUBLE.sub(r"\1", tok)


def norm_name(raw, cl):
    raw = raw or ""
    toks, other, url = L.name_tokens(raw, cl["tok"], cl["name_alias"])
    gen = cl["generic"]
    legal = sorted({t for t in toks if t in gen})
    core = [t for t in toks if t not in gen] or toks
    acr_src = [t for t in core if not t.isdigit()]
    if len(acr_src) >= 2:
        acr = "".join(t[0] for t in acr_src)
    elif len(acr_src) == 1 and 2 <= len(acr_src[0]) <= 5:
        acr = acr_src[0]
    else:
        acr = ""
    skel = [skeleton(t) for t in core]
    phon = sorted(p for p in (jellyfish.metaphone(t) for t in core if not t.isdigit()) if p)
    nospace = "".join(core)
    return {
        "name_norm": " ".join(toks), "name_legal": "|".join(legal),
        "name_nolegal": " ".join(core), "name_core": " ".join(core),
        "name_sorted": " ".join(sorted(set(core))), "name_acr": acr if len(acr) >= 2 else "",
        "name_skel": " ".join(skel), "name_skel_sorted": " ".join(sorted(set(skel))),
        "name_phon": " ".join(phon), "name_nums": " ".join(_DIGITS.findall(" ".join(toks))),
        "name_url": url, "name_nospace": nospace, "name_urlkey": url or (nospace if len(nospace) >= 6 else ""),
        "name_alias": " ".join(t for t in other if t not in gen),
        "name_nonlatin": L.has_nonlatin(raw), "name_domain": bool(url),
    }


def norm_addr(raw, cl):
    comps, nonlatin = L.addr_components(raw, cl["tok"], cl["phrase"], cl["placeholders"], cl["addr_alias"])
    vocab, canon, top, admin = cl["vocab"], cl["canon"], cl["top"], cl["admin"]
    geo, toks, postal = [], [], ""
    for c in comps:
        g = canon.get(c) or (c if c in vocab else None)
        if g is not None and L.is_geo_like(c):
            geo.append(g)
            if g not in admin:
                toks.extend(g.split())
            continue
        if c.isdigit() and len(c) in (5, 6) and not postal and toks:
            postal = c
            continue
        toks.extend(c.split())
    closure = set(geo) | {top.get(g, g) for g in geo}
    tops = {top.get(g, g) for g in geo} & admin
    region = max(sorted(tops), key=lambda g: vocab.get(g, 0)) if tops else ""
    city = next((g for g in geo if g not in admin), "")
    nums = []
    for t in _DIGITS.findall(" ".join(toks)):
        v = t.lstrip("0") or "0"
        if v not in nums:
            nums.append(v)
    hnum, key = -1, ""
    skip = cl["addr_generic"]
    for i, t in enumerate(toks):
        d = _DIGITS.search(t)
        if d:
            hnum = min(int(d.group()), 2_000_000_000)
            for u in toks[i + 1:]:
                if u.isalpha() and len(u) >= 3 and u not in skip:
                    key = f"{hnum} {u}"
                    break
            break
    return {
        "addr_core": " ".join(toks), "addr_state": region, "addr_geo": "|".join(sorted(closure)),
        "addr_hcity": f"{hnum} {city}" if hnum >= 0 and city else "",
        "addr_postal": postal, "addr_nums": " ".join(nums), "addr_hnum": hnum, "addr_key": key,
        "addr_nonlatin": nonlatin, "addr_empty": not comps,
    }


def _normalize_block(names, addrs, cl):
    out = defaultdict(list)
    for n, a in zip(names, addrs):
        for k, v in norm_name(n, cl).items():
            out[k].append(v)
        for k, v in norm_addr(a, cl).items():
            out[k].append(v)
    return dict(out)


def _block_table(df_part, res):
    """Raw columns + normalised fields of one block -> compact Arrow table."""
    cols = {c: pa.array(df_part[c].to_numpy(dtype=object) if c in ("entity_id", "name_raw", "addr_raw", "country")
                        else df_part[c].to_numpy()) for c in ("rid", "entity_id", "src", "country",
                                                               "name_raw", "addr_raw")}
    for k in FIELDS_STR:
        cols[k] = pa.array(res[k], type=pa.string())
    for k in FIELDS_BOOL:
        cols[k] = pa.array(res[k], type=pa.bool_())
    cols["addr_hnum"] = pa.array(np.asarray(res["addr_hnum"], dtype=np.int32))
    cols["nameaddr"] = pa.array([f"{a} {b}".strip() for a, b in zip(res["name_core"], res["addr_core"])],
                                type=pa.string())
    return pa.table(cols)


def normalize_country(df, cl, n_jobs, out_path, block=50_000):
    """Normalise one country's records in parallel super-blocks, streaming to parquet so peak memory stays bounded (python string objects never exist for a whole country)."""
    tmp = str(out_path) + ".tmp"
    writer = None
    step = block * max(n_jobs, 1)
    with Parallel(n_jobs=n_jobs, backend="loky") as par:
        for sb in range(0, len(df), step):
            sub = df.iloc[sb:sb + step]
            names, addrs = sub["name_raw"].tolist(), sub["addr_raw"].tolist()
            parts = par(delayed(_normalize_block)(names[i:i + block], addrs[i:i + block], cl)
                        for i in range(0, len(sub), block))
            for bi, res in enumerate(parts):
                t = _block_table(sub.iloc[bi * block:(bi + 1) * block], res)
                if writer is None:
                    writer = pq.ParquetWriter(tmp, t.schema, compression="zstd")
                writer.write_table(t)
            del parts
    writer.close()
    os.replace(tmp, out_path)


FREQ_COLS = ["freq_core", "freq_core_s1", "freq_addrkey"]


def compute_frequencies(rec_path, freq_path):
    """Chain / multi-tenant indicators computed inside one country (side file, same row order)."""
    df = pq.read_table(rec_path, columns=["src", "name_core", "addr_key"]).to_pandas()
    s1 = df["src"].values == 1
    core = df["name_core"]
    out = pd.DataFrame({
        "freq_core": core.map(core.value_counts()).astype(np.int32).values,
        "freq_core_s1": core.map(core[s1].value_counts()).fillna(0).astype(np.int32).values,
    })
    key = df["addr_key"]
    kc = key[key != ""].value_counts()
    out["freq_addrkey"] = key.map(kc).fillna(0).astype(np.int32).values
    pq.write_table(pa.Table.from_pandas(out, preserve_index=False), freq_path, compression="zstd")


def run_prep(cfg, split):
    from . import data
    from .utils import timer

    lex = L.load_lexicon(cfg)
    with timer(f"prep[{split}] load raw"):
        raw = data.load_raw(cfg, split, augment=True)
        meta = data.build_meta(raw)
        gt = data.build_gt_pairs(cfg, raw, split)
    n_jobs = cfg["runtime"]["n_jobs"]
    for country, cm in meta["countries"].items():
        out_path = data.country_path(cfg, split, meta, country)
        with timer(f"normalise {split}/{country} ({cm['hi'] - cm['lo']:,} records)"):
            normalize_country(raw.iloc[cm["lo"]:cm["hi"]], L.country_lex(lex, country), n_jobs, out_path)
            compute_frequencies(out_path, data.freq_path(cfg, split, meta, country))
    data.save_meta(cfg, split, meta)
    if split == "train" and gt is not None:
        make_roles(cfg, meta)
    LOG.info(f"prep[{split}] finished: {meta['n']:,} records, countries={list(meta['countries'])}")


def make_roles(cfg, meta):
    """Disjoint random S1 samples: 1 = fits the prune model, 2 = main model (OOF/validation)."""
    from .data import all_s1_rids
    from .utils import write_parquet

    s1 = all_s1_rids(meta)
    rng = np.random.default_rng(cfg["runtime"]["seed"])
    perm = rng.permutation(s1)
    n_p = min(int(cfg["prune"]["fit_s1_sample"]), len(s1) // 4)
    n_m = min(int(cfg["model"]["train_s1_sample"]), len(s1) - n_p)
    role = np.zeros(len(perm), np.int8)
    role[:n_p] = 1
    role[n_p:n_p + n_m] = 2
    df = pd.DataFrame({"s1": perm.astype(np.int32), "role": role}).sort_values("s1")
    write_parquet(df, work(cfg, "train", "roles.parquet"))
    LOG.info(f"  roles: prune_fit={n_p:,}  model={n_m:,}  other={len(s1) - n_p - n_m:,}")
