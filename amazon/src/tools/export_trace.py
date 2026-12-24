"""Write what one finished run on the MADE-UP data did, step by step, as the JSON files the web page in web/ reads.

It decides nothing itself. The chosen listings and the candidates are read from the run's two output files and the
probabilities from its prediction files. The features are computed once more only to split each score into its reasons.
It refuses data that make_synthetic_dataset.py did not write, so no challenge record can end up on the page, and it
refuses decoder rules that the page does not explain.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]

from ber import data  # noqa: E402
from ber.config import load_config, work  # noqa: E402
from ber.decode import exclusivity, expected_f_matrix  # noqa: E402
from ber.features import feature_columns, iter_country_features  # noqa: E402
from ber.inference import load_models  # noqa: E402
from ber.metrics import per_entity_f05  # noqa: E402
from ber.prune import load_blocks, union  # noqa: E402
from ber.utils import load_json, read_parquet  # noqa: E402
from make_synthetic_dataset import make  # noqa: E402

SPLIT = "test"
SEED = 0

# How a listing can be found: the page's label -> the blocking columns behind it, searches in both directions together.
FOUND_BY = {
    "words": ["sc_w_nameaddr", "sc_w_addrb", "sc_w_nameb"],
    "letters": ["sc_name", "sc_c_nameaddr"],
    "consonants": ["sc_skel"],
    "name_key": ["key_name_core", "key_name_sorted", "key_name_skel_sorted", "key_name_phon", "key_name_urlkey"],
    "address_key": ["key_addr_key", "key_addr_hcity"],
    "initials_key": ["key_acr_hnum"],
}

# Why a pair scored as it did: every model feature belongs to exactly one of these, by prefix or by name.
REASONS = {
    "name": ["n_", "nl_", "nc_", "nsk_", "c_name_", "f_core_"],
    "address": ["a_", "h_", "c_addr_", "c_hnum_eq", "f_addrkey_x"],
    "found": ["sc_", "rk_", "key_", "n_keys", "n_blockers", "na_cos", "is_s3"],
    "ranking": ["prune_score", "ctx_rank", "ctx_n", "ctx_margin", "ctx_n_hi"],
    "siblings": ["cons_"],
    "rivals": ["ctx_rev_", "ctx_recip"],
}


def belongs(column, reason):
    """Whole names win over prefixes: n_keys counts keys, so it is not a name feature."""
    named = [r for r, items in REASONS.items() if column in items]
    return reason in named if named else any(i.endswith("_") and column.startswith(i) for i in REASONS[reason])


def found_columns(cfg):
    have = [f"sc_{b['name']}" for b in cfg["blocking"]["tfidf"]]
    have += [f"sc_{b['name']}_rev" for b in cfg["blocking"]["tfidf"] if b.get("rev_top_n")]
    have += [f"key_{k}" for k in cfg["blocking"]["keys"]["fields"]]
    return {label: [c for c in have if c.removesuffix("_rev") in columns] for label, columns in FOUND_BY.items()}


def source_hash():
    """Changes when anything that can change the trace does: the pipeline, its settings, the data, this file."""
    files = sorted((ROOT / "src" / "ber").glob("*.py"))
    files += [ROOT / "src" / "run.py", ROOT / "config_mini.yaml", ROOT / "requirements-smoke.txt",
              HERE / "make_synthetic_dataset.py", HERE / "export_trace.py"]
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.relative_to(ROOT).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return digest.hexdigest()


def check_data(data_dir):
    """Only the generator's own files may reach a public page, so compare them byte for byte."""
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.devnull, "w") as quiet:
            stdout, sys.stdout = sys.stdout, quiet
            try:
                make(tmp, seed=SEED)
            finally:
                sys.stdout = stdout
        for made in sorted(Path(tmp).rglob("*.tsv")):
            given = Path(data_dir) / made.relative_to(tmp)
            if not given.exists() or given.read_bytes() != made.read_bytes():
                raise SystemExit(f"{given} is not the made-up file that make_synthetic_dataset.py writes with seed "
                                 f"{SEED}; nothing exported")


def check_rules(cfg, dec):
    d = cfg["decode"]
    extra = {"decoder type": dec["type"] != "expected_f", "exclusivity": dec.get("exclusivity") != "hard",
             "exclusivity margin": dec.get("excl_margin"), "alpha": dec.get("alpha"), "floor": dec.get("floor"),
             "add rule": dec.get("add_low"), "reassign": dec.get("reassign"),
             "country offset": d.get("country_logit_offset"), "veto": (d.get("veto") or {}).get("enabled"),
             "branch rule": d.get("branch_factor") is not None, "cross-encoder": cfg["xenc"]["enabled"],
             "embeddings": cfg["embeddings"]["enabled"],
             "added lookalikes in training": (cfg.get("augment") or {}).get("branch_frac")}
    used = [name for name, on in extra.items() if on]
    if used:
        raise SystemExit(f"this run uses {', '.join(used)}, which the page does not explain; nothing exported")


def read_output(cfg, name, column):
    t = pd.read_csv(Path(cfg["paths"]["output_dir"]) / name, sep="\t", dtype=str, keep_default_na=False)
    return {s1: ids.split(",") if ids else [] for s1, ids in zip(t["source1_entity_id"], t[column])}


def score_again(cfg):
    """The run's scored pairs, plus the model's log-odds split into a starting point and one push per reason."""
    meta, columns = data.load_meta(cfg, SPLIT), feature_columns(cfg)
    models, iso = load_models(cfg)
    n_jobs = cfg["runtime"]["n_jobs"]
    out = []
    for country, cm in meta["countries"].items():
        files = sorted(work(cfg, SPLIT, "pairs").glob(f"{cm['file']}__*.parquet"))
        for f, feats in iter_country_features(cfg, SPLIT, meta, country, files, n_jobs):
            pairs = read_parquet(work(cfg, SPLIT, "preds") / f.name, ["s1", "s23", "p", "ctx_rank"])
            assert (pairs[["s1", "s23"]].values == feats[["s1", "s23"]].values).all(), "pairs misaligned"
            x = feats[columns].astype(np.float32)
            split = np.mean([m.predict(x, pred_contrib=True, num_threads=n_jobs) for m in models], axis=0)
            pairs["p_again"] = iso.predict(np.mean([m.predict(x, num_threads=n_jobs) for m in models], axis=0))
            pairs["log_odds"] = np.mean([m.predict(x, raw_score=True, num_threads=n_jobs) for m in models], axis=0)
            pairs["start"] = split[:, -1]
            for reason in REASONS:
                pairs[reason] = split[:, [i for i, c in enumerate(columns) if belongs(c, reason)]].sum(axis=1)
            out.append(pairs)
    return pd.concat(out, ignore_index=True)


def country_trace(cfg, meta, country, pairs, chosen, kept, answers, f05, gamma):
    cm = meta["countries"][country]
    lo, n1 = cm["lo"], cm["n_s1"]
    rec = data.load_country(cfg, SPLIT, meta, country,
                            ["entity_id", "src", "name_raw", "addr_raw", "name_norm", "addr_core", "addr_state"])
    row_of = {e: i for i, e in enumerate(rec["entity_id"])}
    # The cleaner moves the region out of the address into its own field; put it back so the reader can see it.
    clean = [f"{a}, {s}".strip(", ") for a, s in zip(rec["addr_core"], rec["addr_state"])]
    records = [list(r) for r in zip(rec["entity_id"], rec["src"].tolist(), rec["name_raw"], rec["addr_raw"],
                                    rec["name_norm"], clean)]

    u = union(load_blocks(cfg, SPLIT, meta, country), cfg, lo=lo, hi=cm["s1_hi"])
    bits = sum((u[columns].max(axis=1) > 0).astype(int) * (1 << i)
               for i, columns in enumerate(found_columns(cfg).values()))
    if (bits == 0).any():
        raise SystemExit("a listing was found by a search that has no label")
    found = {s1: g for s1, g in pd.DataFrame({"s1": u["s1"], "row": u["s23"] - lo, "bits": bits}).groupby("s1")}

    businesses = []
    for s1 in range(lo, cm["s1_hi"]):
        entity = records[s1 - lo][0]
        g = pairs[pairs["s1"] == s1].sort_values("ctx_rank", kind="stable")
        rows = (g["s23"] - lo).tolist()
        if {records[r][0] for r in rows} != set(kept[entity]):
            raise SystemExit(f"{entity}: the pairs and candidate_pairs.tsv disagree")
        # The decoder's own sum over the probabilities that are still this business's, sorted as the decoder sorts them.
        live = np.sort(g.loc[g["reserved"], "p"].values.astype(np.float64))[::-1]
        live = live[live > 0]
        expected = expected_f_matrix(np.clip(live, 0, 1)[None, :] ** gamma)[0] if len(live) else np.ones(1)
        if int(expected.argmax()) != len(chosen[entity]):
            raise SystemExit(f"{entity}: the expected F0.5 does not explain matching_results.tsv")
        businesses.append({
            "found": [[int(r), int(b)] for r, b in zip(found[s1]["row"], found[s1]["bits"])] if s1 in found else [],
            "kept": [[int(q["s23"]) - lo, round(float(q["p"]), 4),
                      int(q["best_s1"]) - lo if not q["reserved"] and q["p"] > 0 else -1,
                      [round(float(q[k]), 2) for k in ["start", *REASONS]]] for q in g.to_dict("records")],
            "chosen": [row_of[e] for e in chosen[entity]],
            "answer": sorted(row_of[e] for e in answers.get(entity, [])),
            "expected": [round(float(v), 4) for v in expected[:10]],
            "f05": round(float(f05[s1]), 4),
        })
    return {"country": country, "made_up": True, "sources": n1, "records": records, "businesses": businesses}


def build(cfg):
    check_data(cfg["paths"]["data_dir"])
    dec = load_json(work(cfg, "models", "decoder.json"))
    check_rules(cfg, dec)
    meta = data.load_meta(cfg, SPLIT)
    chosen = read_output(cfg, "matching_results.tsv", "matched_entity_ids")
    kept = read_output(cfg, "candidate_pairs.tsv", "candidate_entity_ids")
    truth = data.read_tsv(data.gt_path(cfg, SPLIT))
    answers = {s1: ids.split(",") for s1, ids in zip(truth.iloc[:, 0], truth.iloc[:, 1]) if ids}

    pairs = score_again(cfg)
    pairs["reserved"] = exclusivity(pairs["s23"].values, pairs["p"].values, dec["exclusivity"]) == pairs["p"].values
    owner = pairs[pairs["reserved"]].sort_values("p").drop_duplicates("s23", keep="last").set_index("s23")["s1"]
    pairs["best_s1"] = owner.reindex(pairs["s23"]).values

    rid = {}
    for c in meta["countries"]:
        r = data.load_country(cfg, SPLIT, meta, c, ["entity_id", "rid"])
        rid.update(zip(r["entity_id"], r["rid"]))
    gt, scope = data.load_gt_pairs(cfg, SPLIT), data.load_gt_scope(cfg, SPLIT)
    pred = np.array([(rid[s1], rid[e]) for s1, ids in chosen.items() for e in ids]).reshape(-1, 2)
    f05 = dict(zip(np.sort(scope), per_entity_f05(scope, pred[:, 0], pred[:, 1], gt["s1"].values, gt["s23"].values)[0]))

    countries = {c: country_trace(cfg, meta, c, pairs, chosen, kept, answers, f05, dec["gamma"])
                 for c in meta["countries"]}
    listed = [[r[0], r[2], r[3], c, b["f05"]] for c, t in countries.items()
              for r, b in zip(t["records"], t["businesses"])]
    info = {
        "note": "MADE-UP DATA. Every business was invented by amazon/src/tools/make_synthetic_dataset.py. "
                "No record comes from the challenge, and a score on it says nothing about the real task.",
        "seed": SEED,
        "learned_from": sum(cm["n_s1"] for cm in data.load_meta(cfg, "train")["countries"].values()),
        "config": "amazon/config_mini.yaml",
        "power": dec["gamma"],
        "keep": cfg["prune"]["top_k"],
        "found_by": list(FOUND_BY),
        "reasons": ["start", *REASONS],
        "python": platform.python_version(),
        "libraries": {n: version(n) for n in ("lightgbm", "scikit-learn", "numpy", "pandas", "rapidfuzz",
                                              "sparse-dot-topn")},
        "source_hash": source_hash(),
        "countries": {c: {"file": meta["countries"][c]["file"].lower() + ".json", "businesses": t["sources"],
                          "listings": len(t["records"]) - t["sources"]} for c, t in countries.items()},
        "businesses": listed,
    }
    return {"countries": countries, "meta": info}


def write(trace, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {trace["meta"]["countries"][c]["file"]: t for c, t in trace["countries"].items()}
    for name, content in {**files, "meta.json": trace["meta"]}.items():
        text = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        (out / name).write_text(text + "\n", encoding="utf-8")
        print(f"{out / name}: {len(text.encode()) // 1024} KB")


def main():
    ap = argparse.ArgumentParser(description="Export a finished run on the made-up data for the web page")
    ap.add_argument("--config", default=str(ROOT / "config_mini.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="the same overrides as run.py")
    ap.add_argument("--out", default=str(ROOT.parent / "web" / "public" / "trace"))
    a = ap.parse_args()
    write(build(load_config(a.config, a.set)), a.out)


if __name__ == "__main__":
    main()
