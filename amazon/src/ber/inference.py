"""Test-time: chunked features + fold-averaged calibrated probabilities, then decoding."""
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import data
from .config import work
from .decode import apply_decoder, entity_features
from .features import feature_columns, iter_country_features
from .metrics import dashboard, per_entity_f05
from .output import run_validator, write_outputs
from .train import country_of_s1
from .utils import LOG, load_json, read_parquet, save_json, timer, write_parquet

PRED_COLS = ["s1", "s23", "p_raw", "p", "prune_score", "ctx_rank", "ctx_rev_margin", "cons_name_top",
             "cons_addr_top", "f_core_q", "a_empty_q"]


def load_models(cfg):
    n = int(cfg["model"]["n_folds"])
    models = [lgb.Booster(model_file=str(work(cfg, "models", f"main_fold{k}.txt"))) for k in range(n)]
    with open(work(cfg, "models", "isotonic.pkl"), "rb") as f:
        iso = pickle.load(f)
    return models, iso


def run_predict(cfg, split="test", force=False):
    meta = data.load_meta(cfg, split)
    models, iso = load_models(cfg)
    cols = feature_columns(cfg)
    n_jobs = cfg["runtime"]["n_jobs"]
    pdir, odir = work(cfg, split, "pairs"), work(cfg, split, "preds")
    for country, cm in meta["countries"].items():
        files = sorted(pdir.glob(f"{cm['file']}__*.parquet"))
        todo = [f for f in files if force or not (odir / f.name).exists()]
        for f, feats in iter_country_features(cfg, split, meta, country, todo, n_jobs):
            X = feats[cols].astype(np.float32)
            p_raw = np.mean([m.predict(X, num_threads=n_jobs) for m in models], axis=0)
            feats["p_raw"] = p_raw.astype(np.float32)
            feats["p"] = iso.predict(p_raw).astype(np.float32)
            write_parquet(feats[PRED_COLS], odir / f.name)
            del X, feats
    LOG.info("predict finished")


def _names(cfg, split, rids):
    meta = data.load_meta(cfg, split)
    out = {}
    for c in meta["countries"]:
        r = data.load_country(cfg, split, meta, c, columns=["rid", "name_norm"])
        r = r[np.isin(r["rid"].values, rids)]
        out.update(zip(r["rid"].values, r["name_norm"].values))
    return out


def run_veto(cfg, force=False):
    """Mine 'distractor words' from train labels (G1 entities only, never used by any model or by validation)."""
    out = work(cfg, "models", "veto_tokens.json")
    if out.exists() and not force:
        LOG.info("veto: tokens exist")
        return
    vc = cfg["decode"].get("veto") or {}
    files = sorted(work(cfg, "train", "g1_cands").glob("*.parquet"))
    g1 = pd.concat([read_parquet(f) for f in files], ignore_index=True)
    g1 = g1[g1["prune_score"] > 0.01]
    g1 = g1.sample(min(int(vc.get("sample", 8_000_000)), len(g1)), random_state=cfg["runtime"]["seed"])
    nm = _names(cfg, "train", np.unique(np.concatenate([g1["s1"].values, g1["s23"].values])))
    from collections import Counter
    seen, pos = Counter(), Counter()
    for a, b, y in zip(g1["s1"].values.tolist(), g1["s23"].values.tolist(), g1["label"].values.astype(int).tolist()):
        for t in set(nm[b].split()) - set(nm[a].split()):
            seen[t] += 1
            pos[t] += y
    ms, mr = int(vc.get("min_seen", 300)), float(vc.get("max_rate", 0.01))
    bad = sorted(t for t, n in seen.items() if n >= ms and (pos[t] + 1) / (n + 2) <= mr)
    save_json({"veto_tokens": bad, "min_seen": ms, "max_rate": mr, "pairs": int(len(g1))}, out)
    LOG.info(f"  veto: {len(bad)} distractor words mined from {len(g1):,} G1 pairs")


def apply_veto(cfg, meta, split, preds):
    bad = set(load_json(work(cfg, "models", "veto_tokens.json"))["veto_tokens"])
    s1, s23 = preds["s1"].values, preds["s23"].values
    live = preds["p"].values >= 0.05
    nm = _names(cfg, split, np.unique(np.concatenate([s1[live], s23[live]])))
    idx = np.flatnonzero(live)
    hit = np.fromiter((bool((set(nm[s23[i]].split()) - set(nm[s1[i]].split())) & bad) for i in idx), bool, len(idx))
    p = preds["p"].values.copy()
    p[idx[hit]] = 0.0
    preds["p"] = p
    c = country_of_s1(meta, s1[idx[hit]])
    LOG.info(f"  veto: {int(hit.sum()):,} pairs with an added distractor word removed; by country "
             f"{dict(zip(*np.unique(c, return_counts=True)))}")
    return preds


def branch_flags(cfg, meta, split, preds, lo=0.3, hi=0.95, hi_cluster=0.999):
    """Flag nearby-branch lookalikes: a different house number from the S1 and its confident matches."""
    hn = np.full(meta["n"], -1, np.int64)
    for c in meta["countries"]:
        r = data.load_country(cfg, split, meta, c, columns=["rid", "addr_hnum"])
        hn[r["rid"].values] = r["addr_hnum"].values
    from .decode import exclusivity
    pe = exclusivity(preds["s23"].values, preds["p"].values)
    s1, hq, hc = preds["s1"].values, hn[preds["s1"].values], hn[preds["s23"].values]
    sq, sc = hq.astype(str), hc.astype(str)
    sub = np.fromiter((a in b or b in a for a, b in zip(sq, sc)), bool, len(sq))
    diff = (hc >= 0) & (hq >= 0) & ~sub
    def same_as_conf(th):
        conf = pd.DataFrame({"s1": s1[pe >= th], "h": hc[pe >= th]}).drop_duplicates()
        return pd.MultiIndex.from_arrays([s1, hc]).isin(pd.MultiIndex.from_frame(conf))
    base = diff & ~same_as_conf(hi) & (pe >= lo) & (pe < hi)
    cl = diff & ~same_as_conf(hi_cluster) & (pe >= lo) & (pe < hi_cluster)
    grp = pd.Series(cl.astype(np.int32)).groupby([s1, hc]).transform("sum").values
    flag = base | (cl & (grp >= 2))
    return flag


def branch_penalty(cfg, meta, split, preds, factor):
    """Multiply flagged lookalike probabilities by ``factor`` (0 = drop)."""
    kw = cfg["decode"].get("branch_kw") or {}
    flag = branch_flags(cfg, meta, split, preds, **kw)
    p = preds["p"].values.copy()
    p[flag] *= factor
    preds["p"] = p
    s1 = preds["s1"].values
    c = country_of_s1(meta, s1)
    LOG.info("  branch penalty x%.2f %s on %s pairs; per S1: %s" % (
        factor, kw, f"{int(flag.sum()):,}", {k: round(float(flag[c == k].sum()) / max(1, len(np.unique(s1[c == k]))), 3)
                                              for k in np.unique(c)}))
    return preds


def run_decode(cfg, split="test"):
    meta = data.load_meta(cfg, split)
    files = sorted(work(cfg, split, "preds").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no prediction files - run `predict` first")
    preds = pd.concat([read_parquet(f) for f in files], ignore_index=True)
    from .xenc import apply_stacker
    preds = apply_stacker(cfg, preds, split)
    off = cfg["decode"].get("country_logit_offset") or {}
    if off:
        c_pair = country_of_s1(meta, preds["s1"].values)
        p = np.clip(preds["p"].values.astype(np.float64), 1e-6, 1 - 1e-6)
        lg = np.log(p / (1 - p))
        for country, d in off.items():
            m = c_pair == country
            lg[m] += float(d)
            LOG.info(f"  logit offset {d:+.2f} applied to {country} ({int(m.sum()):,} pairs)")
        preds["p"] = (1 / (1 + np.exp(-lg))).astype(np.float32)
    if (cfg["decode"].get("veto") or {}).get("enabled"):
        preds = apply_veto(cfg, meta, split, preds)
    bf = cfg["decode"].get("branch_factor")
    if bf is not None:
        preds = branch_penalty(cfg, meta, split, preds, float(bf))
    dec = load_json(work(cfg, "models", "decoder.json"))
    LOG.info(f"  decoder: {dec}")
    h = None
    hm_path = work(cfg, "models", "hasmatch.txt")
    if dec.get("alpha", 0) > 0 and hm_path.exists():
        ent = entity_features(preds)
        h = pd.Series(lgb.Booster(model_file=str(hm_path)).predict(ent), index=ent.index)
    with timer("decode"):
        mask = apply_decoder(preds, dec, h)

    eids = []
    for country in meta["countries"]:
        eids.append(data.load_country(cfg, split, meta, country, columns=["entity_id", "rid", "src"]))
    rec = pd.concat(eids, ignore_index=True).sort_values("rid")
    rid2eid = rec["entity_id"].to_numpy(dtype=object)
    s1_all = rec.loc[rec["src"] == 1, "entity_id"].to_numpy(dtype=object)
    order_key = -preds["p"].values
    write_outputs(cfg["paths"]["output_dir"], s1_all, rid2eid[preds["s1"].values],
                  rid2eid[preds["s23"].values], order_key, mask)

    s1_rids = rec.loc[rec["src"] == 1, "rid"].values
    c_all = country_of_s1(meta, s1_rids)
    top = preds.groupby("s1")["p"].max()
    n_pred = pd.Series(mask, index=preds["s1"].values).groupby(level=0).sum()
    mon = {}
    for c in np.unique(c_all):
        ids = s1_rids[c_all == c]
        tp = top.reindex(ids).fillna(0.0)
        mon[str(c)] = {"n_s1": int(len(ids)), "mean_top_p": round(float(tp.mean()), 4),
                       "pred_empty_rate": round(float((n_pred.reindex(ids).fillna(0) == 0).mean()), 4),
                       "avg_pred_matches": round(float(n_pred.reindex(ids).fillna(0).mean()), 3)}
    LOG.info(f"  test monitoring by country: {mon}")
    report = {"monitor": mon}

    gt = data.load_gt_pairs(cfg, split)
    if gt is not None:
        scope = data.load_gt_scope(cfg, split)
        F, S, T, _ = per_entity_f05(scope, preds["s1"].values[mask], preds["s23"].values[mask],
                                    gt["s1"].values, gt["s23"].values)
        report["score"] = dashboard(F, S, T, country_of_s1(meta, scope))
        LOG.info(f"  {split} macro F0.5 = {report['score']['macro_f05']:.5f}  {report['score'].get('by_country')}")
    save_json(report, work(cfg, "reports", f"{split}_decode.json"))
    run_validator(cfg["paths"].get("validator"), cfg["paths"]["output_dir"],
                  Path(cfg["paths"]["data_dir"]) / split)
