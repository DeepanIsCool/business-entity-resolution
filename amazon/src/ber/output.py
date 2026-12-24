"""Write matching_results.tsv + candidate_pairs.tsv from one data structure, then validate."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import LOG


def _join_lists(s1_eids, s23_eids, order_key):
    d = pd.DataFrame({"s1": s1_eids, "x": s23_eids, "o": order_key})
    d = d.sort_values(["s1", "o"], kind="stable").drop_duplicates(["s1", "x"])
    return d.groupby("s1", sort=False)["x"].agg(",".join)


def write_outputs(out_dir, all_s1_eids, cand_s1, cand_s23, cand_order, match_mask):
    """Write both TSVs; matches are a subset of the candidate pairs by construction."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cands = _join_lists(cand_s1, cand_s23, cand_order)
    matches = _join_lists(cand_s1[match_mask], cand_s23[match_mask], cand_order[match_mask])
    idx = pd.Index(all_s1_eids)
    assert idx.is_unique, "duplicate S1 ids"
    cdf = pd.DataFrame({"source1_entity_id": idx, "candidate_entity_ids": cands.reindex(idx).fillna("").values})
    mdf = pd.DataFrame({"source1_entity_id": idx, "matched_entity_ids": matches.reindex(idx).fillna("").values})
    mdf.to_csv(out_dir / "matching_results.tsv", sep="\t", index=False, encoding="utf-8")
    cdf.to_csv(out_dir / "candidate_pairs.tsv", sep="\t", index=False, encoding="utf-8")
    n_m = (mdf["matched_entity_ids"] != "").sum()
    LOG.info(f"  wrote {out_dir / 'matching_results.tsv'}: {len(mdf):,} rows, {n_m:,} non-empty, "
             f"{int(match_mask.sum()):,} matched pairs")
    LOG.info(f"  wrote {out_dir / 'candidate_pairs.tsv'}: {len(cand_s1):,} candidate pairs")
    return mdf, cdf


def run_validator(validator, out_dir, test_dir):
    if not validator or not Path(validator).exists():
        LOG.warning(f"validator not found at {validator} - skipped")
        return None
    cmd = [sys.executable, str(validator), "--matching", str(Path(out_dir) / "matching_results.tsv"),
           "--candidate", str(Path(out_dir) / "candidate_pairs.tsv"), "--test-dir", str(test_dir)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    LOG.info("validator output:\n" + res.stdout + res.stderr)
    return res.returncode
