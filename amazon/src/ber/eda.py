"""Quick EDA on the raw training files (the numbers every decision is based on)."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import data
from .config import work
from .utils import LOG, save_json


def run_eda(cfg):
    d = Path(cfg["paths"]["data_dir"])
    rep = {}
    for split in ("train", "test"):
        for src in (1, 2, 3):
            p = data.source_path(cfg, split, src)
            if p.exists():
                df = data.read_tsv(p, usecols=[0, 2, 3])
                rep[f"{split}_s{src}"] = {"rows": len(df), "countries": df.iloc[:, 2].value_counts().to_dict(),
                                          "empty_address_frac": round(float((df.iloc[:, 1] == "").mean()), 4)}
    gt = data.read_tsv(d / "train" / "train_ground_truth.tsv")
    sizes = gt["matched_entity_ids"].map(lambda s: len(s.split(",")) if s else 0).values
    ids = Counter(x for s in gt["matched_entity_ids"] if s for x in s.split(","))
    rep["train_truth"] = {
        "n_s1": int(len(gt)), "singleton_frac": round(float((sizes == 0).mean()), 4),
        "mean_cluster_size": round(float(sizes.mean()), 3),
        "size_hist": {int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))},
        "max_s1_per_s23_id": max(ids.values()) if ids else 0,
        "exclusivity_holds": all(v == 1 for v in ids.values()),
        "matched_s2": sum(1 for k in ids if k.startswith("S2")),
        "matched_s3": sum(1 for k in ids if k.startswith("S3")),
    }
    for k, v in rep.items():
        LOG.info(f"  {k}: {v}")
    save_json(rep, work(cfg, "reports", "eda.json"))
    return rep
