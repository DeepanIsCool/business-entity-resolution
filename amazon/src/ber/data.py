"""Raw TSV loading, record ids (rid) and ground truth."""
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import work
from .utils import LOG, load_json, read_parquet, save_json, write_parquet

UNKNOWN_COUNTRY = "UNKNOWN"


def read_tsv(path, usecols=None):
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, na_filter=False,
                       quoting=csv.QUOTE_NONE, encoding="utf-8", usecols=usecols)


def source_path(cfg, split, src):
    return Path(cfg["paths"]["data_dir"]) / split / f"{split}_source{src}.tsv"


def safe_name(country):
    return re.sub(r"[^A-Za-z0-9]+", "_", country).strip("_") or UNKNOWN_COUNTRY


_NUM = re.compile(r"\d+")


def distractor_vocab(cfg, pools, min_count=200, min_ratio=5.0):
    """Words over-represented in the names of UNMATCHED train pool records (distractors) compared with matched ones, per country - mined from the train ground truth only."""
    from collections import Counter
    gt = read_tsv(gt_path(cfg, "train"))
    matched = {x for v in gt["matched_entity_ids"].values if v for x in v.split(",")}
    out = {}
    for c, g in pools.groupby("country"):
        is_m = g["entity_id"].isin(matched).values
        cu, cm = Counter(), Counter()
        for name, m in zip(g["name_raw"].values, is_m):
            toks = {t for t in re.sub(r"[^a-z ]", " ", name.lower()).split() if len(t) >= 3}
            (cm if m else cu).update(toks)
        U, M = max(1, int((~is_m).sum())), max(1, int(is_m.sum()))
        words = [t for t, u in cu.items() if u >= min_count and (u / U) / ((cm.get(t, 0) + 1) / M) >= min_ratio]
        w = np.array([cu[t] for t in words], np.float64)
        out[c] = (np.array(words, dtype=object), w / w.sum()) if words else None
        LOG.info(f"  distractor vocabulary {c}: {len(words)} words, e.g. "
                 f"{[x for x, _ in sorted(zip(words, w), key=lambda z: -z[1])[:25]]}")
    return out


def synth_branches(s1, cfg, pools=None):
    """Synthetic nearby-branch distractors for the TRAIN pools (data-centric augmentation)."""
    ac = cfg.get("augment") or {}
    frac = float(ac.get("branch_frac", 0.0))
    if frac <= 0:
        return None
    rng = np.random.default_rng(int(cfg["runtime"]["seed"]) + 99)
    s1 = s1[s1["addr_raw"].str.contains(r"\d", regex=True)]
    pick = s1.sample(frac=frac, random_state=int(cfg["runtime"]["seed"]) + 99)
    vocab = {c: np.array(sorted({t for n in g["name_raw"].values[:200_000] for t in n.split()
                                 if t.isalpha() and len(t) >= 4}), dtype=object)
             for c, g in s1.groupby("country")}
    dvocab = distractor_vocab(cfg, pools) if (ac.get("vocab") and pools is not None) else {}
    rows, k_id = [], 0
    for name, addr, country in zip(pick["name_raw"].values, pick["addr_raw"].values, pick["country"].values):
        toks = name.split()
        dv = dvocab.get(country)
        if dv is not None and rng.random() < 0.8:
            q = str(rng.choice(dv[0], p=dv[1])).title()
        else:
            q = str(rng.choice(vocab[country]))
        if q.lower() in name.lower().split():
            continue
        m = _NUM.search(addr)
        if dv is not None and len(toks) > 1 and rng.random() < 0.3:
            j = int(rng.integers(0, len(toks)))
            bname = " ".join(toks[:j] + [q] + toks[j + 1:])
            baddr = addr
        else:
            if dv is not None and rng.random() < 0.2:
                bname = name + " & " + q
            else:
                pos = len(toks) - 1 if len(toks) > 1 and rng.random() < 0.5 else len(toks)
                bname = " ".join(toks[:pos] + [q] + toks[pos:])
            delta = int(rng.integers(1, 31)) * (1 if rng.random() < 0.7 else -1)
            num = max(1, int(m.group()) + delta)
            baddr = addr[:m.start()] + str(num) + addr[m.end():]
        for _ in range(int(rng.integers(1, 4))):
            n, a = bname, baddr
            if rng.random() < 0.2 and len(n) > 5:
                i = int(rng.integers(1, len(n) - 1))
                n = n[:i] + n[i + 1:]
            if rng.random() < 0.35:
                n = n.upper()
            if rng.random() < 0.4:
                a = a.upper()
            if rng.random() < 0.15:
                a = "##" + a
            if rng.random() < 0.2:
                a = a + f", PMB {int(rng.integers(1000, 9999))}"
            src = int(rng.integers(2, 4))
            k_id += 1
            rows.append((f"S{src}-7{k_id:09d}", n, a, country, np.int8(src)))
    df = pd.DataFrame(rows, columns=["entity_id", "name_raw", "addr_raw", "country", "src"])
    LOG.info(f"  synthetic branch distractors: {len(df):,} records for {len(pick):,} train S1")
    return df


def load_raw(cfg, split, augment=False):
    frames = []
    for src in (1, 2, 3):
        p = source_path(cfg, split, src)
        df = read_tsv(p)
        df.columns = ["entity_id", "name_raw", "addr_raw", "country"][: len(df.columns)]
        df["src"] = np.int8(src)
        df["country"] = df["country"].str.strip().replace("", UNKNOWN_COUNTRY)
        LOG.info(f"  {p.name}: {len(df):,} rows")
        frames.append(df)
    if augment and split == "train":
        syn = synth_branches(frames[0], cfg, pd.concat(frames[1:], ignore_index=True))
        if syn is not None:
            frames.append(syn)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values(["country", "src"], kind="stable").reset_index(drop=True)
    raw["rid"] = np.arange(len(raw), dtype=np.int32)
    return raw


def build_meta(raw):
    meta = {"n": int(len(raw)), "countries": {}}
    for c, g in raw.groupby("country", sort=True):
        lo, hi = int(g["rid"].min()), int(g["rid"].max()) + 1
        n1 = int((g["src"] == 1).sum())
        meta["countries"][c] = {"lo": lo, "s1_hi": lo + n1, "hi": hi, "file": safe_name(c),
                                "n_s1": n1, "n_s23": hi - lo - n1}
    return meta


def save_meta(cfg, split, meta):
    save_json(meta, work(cfg, split, "meta.json"))


def load_meta(cfg, split):
    return load_json(work(cfg, split, "meta.json"))


def country_path(cfg, split, meta, country):
    return work(cfg, split, "records", meta["countries"][country]["file"] + ".parquet")


def freq_path(cfg, split, meta, country):
    return work(cfg, split, "records", meta["countries"][country]["file"] + "__freq.parquet")


FREQ_COLS = ("freq_core", "freq_core_s1", "freq_addrkey")


def load_country(cfg, split, meta, country, columns=None):
    """Record table of one country (rows in rid order)."""
    want_freq = [c for c in (columns or FREQ_COLS) if c in FREQ_COLS]
    base_cols = None if columns is None else [c for c in columns if c not in FREQ_COLS]
    df = read_parquet(country_path(cfg, split, meta, country), columns=base_cols)
    if want_freq:
        fq = read_parquet(freq_path(cfg, split, meta, country), columns=want_freq)
        for c in want_freq:
            df[c] = fq[c].values
    return df


def gt_path(cfg, split):
    return Path(cfg["paths"]["data_dir"]) / split / f"{split}_ground_truth.tsv"


def build_gt_pairs(cfg, raw, split="train"):
    """Map a ground-truth file to (s1 rid, s23 rid) integer pairs."""
    if not gt_path(cfg, split).exists():
        return None
    gt = read_tsv(gt_path(cfg, split))
    id2rid = pd.Series(raw["rid"].values, index=raw["entity_id"].values)
    gt = gt[gt["matched_entity_ids"] != ""]
    ex = gt.assign(m=gt["matched_entity_ids"].str.split(",")).explode("m")
    s1 = id2rid.reindex(ex["source1_entity_id"].values).values
    s23 = id2rid.reindex(ex["m"].str.strip().values).values
    ok = ~(np.isnan(s1) | np.isnan(s23))
    if (~ok).sum():
        LOG.warning(f"  {(~ok).sum()} ground-truth ids not found in sources (ignored)")
    pairs = pd.DataFrame({"s1": s1[ok].astype(np.int32), "s23": s23[ok].astype(np.int32)})
    write_parquet(pairs, work(cfg, split, "gt_pairs.parquet"))
    scope = id2rid.reindex(read_tsv(gt_path(cfg, split), usecols=[0]).iloc[:, 0].values).dropna()
    np.save(work(cfg, split, "gt_scope.npy"), np.sort(scope.values.astype(np.int32)))
    return pairs


def load_gt_scope(cfg, split):
    p = work(cfg, split, "gt_scope.npy")
    return np.load(p) if p.exists() else None


def load_gt_pairs(cfg, split="train"):
    p = work(cfg, split, "gt_pairs.parquet")
    return read_parquet(p) if p.exists() else None


def truth_sizes(gt_pairs, s1_ids):
    """|T| for each id in s1_ids (0 for singletons)."""
    cnt = np.bincount(gt_pairs["s1"].values, minlength=int(np.max(s1_ids)) + 1 if len(s1_ids) else 1)
    s1_ids = np.asarray(s1_ids)
    out = np.zeros(len(s1_ids), np.int32)
    inb = s1_ids < len(cnt)
    out[inb] = cnt[s1_ids[inb]]
    return out


def all_s1_rids(meta):
    return np.concatenate([np.arange(v["lo"], v["s1_hi"], dtype=np.int32)
                           for v in meta["countries"].values()]) if meta["countries"] else np.array([], np.int32)
