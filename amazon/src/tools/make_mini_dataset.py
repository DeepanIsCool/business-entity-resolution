"""Build a small dataset with the same layout as the real one, for smoke tests."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


def read(p):
    return pd.read_csv(p, sep="\t", dtype=str, keep_default_na=False, na_filter=False,
                       quoting=csv.QUOTE_NONE, encoding="utf-8")


def write(df, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, sep="\t", index=False, quoting=csv.QUOTE_NONE, quotechar="\x07", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../dataset")
    ap.add_argument("--out", default="../dataset_mini")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-test", type=int, default=8000)
    ap.add_argument("--france-city", default="calais")
    ap.add_argument("--n-france", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d, out = Path(a.data_dir), Path(a.out)
    rng = np.random.default_rng(a.seed)

    s1 = read(d / "train/train_source1.tsv")
    s2 = read(d / "train/train_source2.tsv")
    s3 = read(d / "train/train_source3.tsv")
    gt = read(d / "train/train_ground_truth.tsv")
    perm = rng.permutation(len(gt))
    parts = {"train": gt.iloc[perm[:a.n_train]], "test": gt.iloc[perm[a.n_train:a.n_train + a.n_test]]}
    matched_all = set(x for s in gt["matched_entity_ids"] if s for x in s.split(","))
    unmatched = {k: v[~v["entity_id"].isin(matched_all)] for k, v in (("s2", s2), ("s3", s3))}
    frac = {k: len(v) / len(gt) for k, v in parts.items()}
    used_unmatched = set()
    for split, g in parts.items():
        ids = set(x for s in g["matched_entity_ids"] if s for x in s.split(","))
        o1 = s1[s1["entity_id"].isin(set(g["source1_entity_id"]))]
        o = {}
        for k, src in (("s2", s2), ("s3", s3)):
            pool = unmatched[k][~unmatched[k]["entity_id"].isin(used_unmatched)]
            extra = pool.sample(int(frac[split] * len(unmatched[k])), random_state=a.seed)
            used_unmatched |= set(extra["entity_id"])
            o[k] = pd.concat([src[src["entity_id"].isin(ids)], extra])
        if split == "test":
            write(g, out / "test/test_ground_truth.tsv")
            t1 = read(d / "test/test_source1.tsv")
            fr1 = t1[(t1["country"] == "France") & t1["business_address"].str.lower().str.contains(a.france_city)]
            o1 = pd.concat([o1, fr1.head(a.n_france)])
            for k in ("s2", "s3"):
                t = read(d / f"test/test_source{k[1]}.tsv")
                fr = t[(t["country"] == "France") & t["business_address"].str.lower().str.contains(a.france_city)]
                o[k] = pd.concat([o[k], fr]).drop_duplicates("entity_id")
        else:
            write(g, out / "train/train_ground_truth.tsv")
        write(o1.sample(frac=1, random_state=a.seed), out / f"{split}/{split}_source1.tsv")
        write(o["s2"].sample(frac=1, random_state=a.seed), out / f"{split}/{split}_source2.tsv")
        write(o["s3"].sample(frac=1, random_state=a.seed), out / f"{split}/{split}_source3.tsv")
        print(f"{split}: S1={len(o1):,} S2={len(o['s2']):,} S3={len(o['s3']):,}")


if __name__ == "__main__":
    main()
